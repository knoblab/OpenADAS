"""Ultra-Fast-Lane-Detection (ResNet-18, CULane) with zero-copy uint8 GPU preprocessing."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np

from lanevision.core.runtime_backend import InferenceEngine
from lanevision.core.types import LaneSlot

CULANE_ROW_ANCHORS = np.array(
    [121, 131, 141, 150, 160, 170, 180, 189, 199, 209, 219, 228, 238, 248, 258, 267, 277, 287],
    dtype=np.float32,
)
CULANE_V_NORM = CULANE_ROW_ANCHORS / 288.0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INV_255_STD = (1.0 / (255.0 * IMAGENET_STD)).astype(np.float32)
MEAN_DIV_STD = (IMAGENET_MEAN / IMAGENET_STD).astype(np.float32)

SLOT_ORDER = (
    LaneSlot.ADJ_LEFT,
    LaneSlot.EGO_LEFT,
    LaneSlot.EGO_RIGHT,
    LaneSlot.ADJ_RIGHT,
)


class UfldLaneDetector:
    """Runs UFLD [1, 3, 288, 800] -> [1, 201, 18, 4] via OpenVINO FP16 GPU or LiteRT."""

    WIDTH = 800
    HEIGHT = 288

    def __init__(self, model_path: str | pathlib.Path, prefer_gpu: bool = True) -> None:
        self.engine = InferenceEngine(
            model_path,
            prefer_gpu=prefer_gpu,
            u8_bgr_preprocess={
                "mean": [123.675, 116.28, 103.53],
                "scale": [58.395, 57.12, 57.375],
            },
        )
        self.backend_name = self.engine.backend_name
        self._cols_idx = np.arange(200, dtype=np.float32).reshape(200, 1, 1)

        if self.engine.accepts_u8_bgr:
            self._u8_buf = np.empty((1, self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)
            self._f32_buf = None
            self._is_nhwc = True
        else:
            self._u8_buf = None
            self._is_nhwc = len(self.engine.input_shape) == 4 and self.engine.input_shape[-1] == 3
            if self._is_nhwc:
                self._f32_buf = np.empty((1, self.HEIGHT, self.WIDTH, 3), dtype=np.float32)
            else:
                self._f32_buf = np.empty((1, 3, self.HEIGHT, self.WIDTH), dtype=np.float32)

    def detect_lanes(
        self, frame_bgr: np.ndarray, hood_cutoff_ratio: float = 0.98
    ) -> tuple[dict[LaneSlot, list[tuple[float, float]]], np.ndarray]:
        """Return ({LaneSlot: [(u_norm, v_norm), ...]}, resized_bgr_frame)."""
        resized = (
            frame_bgr
            if (frame_bgr.shape[1] == self.WIDTH and frame_bgr.shape[0] == self.HEIGHT)
            else cv2.resize(frame_bgr, (self.WIDTH, self.HEIGHT), interpolation=cv2.INTER_LINEAR)
        )

        if self._u8_buf is not None:
            np.copyto(self._u8_buf[0], resized)
            out = self.engine.infer(self._u8_buf)[0][0]  # [201, 18, 4]
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            norm = rgb.astype(np.float32) * INV_255_STD - MEAN_DIV_STD
            assert self._f32_buf is not None
            if self._is_nhwc:
                self._f32_buf[0] = norm
            else:
                self._f32_buf[0] = norm.transpose(2, 0, 1)
            out = self.engine.infer(self._f32_buf)[0][0]

        logits = out[:-1]  # [200, 18, 4]
        max_l = np.max(logits, axis=0, keepdims=True)
        exp_l = np.exp(logits - max_l)
        prob = exp_l / np.sum(exp_l, axis=0, keepdims=True)
        loc = np.sum(prob * self._cols_idx, axis=0)  # [18, 4]
        no_lane = np.argmax(out, axis=0) == 200  # [18, 4]

        # Recover faint/merging outer lanes (ADJ_LEFT=0, ADJ_RIGHT=3) when close to background logit
        max_col_logit = np.max(logits, axis=0)  # [18, 4]
        bg_logit = out[200]  # [18, 4]
        for outer_idx in (0, 3):
            recover = max_col_logit[:, outer_idx] > (bg_logit[:, outer_idx] - 0.55)
            no_lane[:, outer_idx] = no_lane[:, outer_idx] & (~recover)

        result: dict[LaneSlot, list[tuple[float, float]]] = {}
        max_v = hood_cutoff_ratio - 0.01
        for lane_idx, slot in enumerate(SLOT_ORDER):
            pts: list[tuple[float, float]] = []
            for row_idx in range(18):
                if no_lane[row_idx, lane_idx]:
                    continue
                v_n = float(CULANE_V_NORM[row_idx])
                if v_n >= max_v:
                    continue
                u_n = float(loc[row_idx, lane_idx] / 199.0)
                if 0.01 <= u_n <= 0.99:
                    pts.append((u_n, v_n))
            if len(pts) >= 3:
                result[slot] = pts
        return result, resized
