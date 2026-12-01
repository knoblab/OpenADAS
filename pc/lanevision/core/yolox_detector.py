"""YOLOX-Tiny LiteRT vehicle, pedestrian & traffic-light detector with class-agnostic NMS."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from lanevision.core.types import (
    Detection2D,
    TrafficLightColor,
    TrafficLightDetection,
    VehicleType,
)

# COCO class IDs relevant for road perception
ROAD_CLASS_MAP: dict[int, VehicleType] = {
    0: VehicleType.PEDESTRIAN,
    1: VehicleType.BICYCLE,
    2: VehicleType.SEDAN,  # refined to SUV by aspect ratio
    3: VehicleType.MOTORCYCLE,
    5: VehicleType.BUS,
    7: VehicleType.TRUCK,
}
VEHICLE_COCO_IDS = (1, 2, 3, 5, 7)
TRAFFIC_LIGHT_COCO_ID = 9


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Fast vectorized NMS on [N, 4] (x1, y1, x2, y2) boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 1e-6, inter / union, 0.0)
        order = rest[iou <= iou_thresh]
    return keep


def _classify_traffic_light_color(crop_bgr: np.ndarray) -> TrafficLightColor:
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
        return TrafficLightColor.NONE
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    bright = (s >= 90) & (v >= 140)
    if not np.any(bright):
        return TrafficLightColor.NONE
    red_cnt = int(np.sum(bright & ((h <= 12) | (h >= 165))))
    yel_cnt = int(np.sum(bright & (h >= 15) & (h <= 34)))
    grn_cnt = int(np.sum(bright & (h >= 42) & (h <= 92)))
    best = max(red_cnt, yel_cnt, grn_cnt)
    if best < 3:
        return TrafficLightColor.NONE
    if best == red_cnt:
        return TrafficLightColor.RED
    if best == yel_cnt:
        return TrafficLightColor.YELLOW
    return TrafficLightColor.GREEN


class YoloxVehicleDetector:
    """Runs YOLOX-Tiny [1, 416, 416, 3] BGR 0..255 -> [1, 3549, 85] via LiteRT."""

    INPUT_SIZE = 416

    def __init__(
        self,
        model_path: str | pathlib.Path,
        score_thresh: float = 0.35,
        iou_thresh: float = 0.48,
        num_threads: int | None = None,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        self.score_thresh = score_thresh
        self.iou_thresh = iou_thresh
        threads = num_threads if num_threads is not None else min(6, os.cpu_count() or 4)

        self._interpreter = Interpreter(model_path=str(self.model_path), num_threads=threads)
        self._interpreter.allocate_tensors()
        self._in_detail: dict[str, Any] = self._interpreter.get_input_details()[0]
        self._out_detail: dict[str, Any] = self._interpreter.get_output_details()[0]
        self.backend_name = f"LiteRT CPU (XNNPACK {threads}T)"

        self._input_buf = np.full(
            (1, self.INPUT_SIZE, self.INPUT_SIZE, 3), 114.0, dtype=np.float32
        )

        grids: list[np.ndarray] = []
        strides: list[np.ndarray] = []
        for s in (8, 16, 32):
            n = self.INPUT_SIZE // s
            gy, gx = np.mgrid[:n, :n]
            grids.append(np.stack([gx, gy], axis=-1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s, dtype=np.float32))
        self._grids = np.concatenate(grids, axis=0).astype(np.float32)
        self._strides = np.concatenate(strides, axis=0).astype(np.float32)

    def detect(self, frame_bgr: np.ndarray, hood_cutoff_ratio: float = 0.98) -> list[Detection2D]:
        vehicles, _ = self.detect_all(frame_bgr, hood_cutoff_ratio=hood_cutoff_ratio)
        return vehicles

    def detect_all(
        self, frame_bgr: np.ndarray, hood_cutoff_ratio: float = 0.98
    ) -> tuple[list[Detection2D], list[TrafficLightDetection]]:
        """Detect vehicles/pedestrians (class-agnostic vehicle NMS) and traffic lights."""
        h_src, w_src = frame_bgr.shape[:2]
        r = min(self.INPUT_SIZE / w_src, self.INPUT_SIZE / h_src)
        w_res = int(round(w_src * r))
        h_res = int(round(h_src * r))

        resized = cv2.resize(frame_bgr, (w_res, h_res), interpolation=cv2.INTER_LINEAR)
        if h_res < self.INPUT_SIZE:
            self._input_buf[0, h_res:, :, :] = 114.0
        if w_res < self.INPUT_SIZE:
            self._input_buf[0, :, w_res:, :] = 114.0
        self._input_buf[0, :h_res, :w_res, :] = resized.astype(np.float32)

        cut_y = max(0, min(h_res, int(round(h_res * hood_cutoff_ratio))))
        if cut_y < h_res:
            self._input_buf[0, cut_y:h_res, :w_res, :] = 114.0

        self._interpreter.set_tensor(self._in_detail["index"], self._input_buf)
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._out_detail["index"])[0]  # [3549, 85]

        obj = raw[:, 4:5]
        cls_probs = raw[:, 5:]
        cls_ids = cls_probs.argmax(axis=1)
        scores = obj[:, 0] * cls_probs[np.arange(len(cls_ids)), cls_ids]

        min_score = min(0.28, self.score_thresh)
        mask = scores >= min_score
        if not np.any(mask):
            return [], []

        idxs = np.where(mask)[0]
        kept_cls = cls_ids[idxs]
        allowed = set(ROAD_CLASS_MAP.keys()) | {TRAFFIC_LIGHT_COCO_ID}
        road_mask = np.isin(kept_cls, list(allowed))
        if not np.any(road_mask):
            return [], []

        idxs = idxs[road_mask]
        sel_raw = raw[idxs]
        sel_grids = self._grids[idxs]
        sel_strides = self._strides[idxs]
        sel_scores = scores[idxs]
        sel_cls = cls_ids[idxs]

        xy = (sel_raw[:, :2] + sel_grids) * sel_strides
        wh = np.exp(np.clip(sel_raw[:, 2:4], -10.0, 10.0)) * sel_strides
        x1 = (xy[:, 0] - wh[:, 0] * 0.5) / r
        y1 = (xy[:, 1] - wh[:, 1] * 0.5) / r
        x2 = (xy[:, 0] + wh[:, 0] * 0.5) / r
        y2 = (xy[:, 1] + wh[:, 1] * 0.5) / r

        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w_src))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h_src))

        detections: list[Detection2D] = []

        # 1. Class-agnostic NMS across ALL vehicle classes to prevent Sedan+Truck duplicates
        veh_idx = np.where(
            np.isin(sel_cls, VEHICLE_COCO_IDS) & (sel_scores >= self.score_thresh)
        )[0]
        if len(veh_idx) > 0:
            for k in _nms_boxes(boxes[veh_idx], sel_scores[veh_idx], self.iou_thresh):
                orig_i = int(veh_idx[k])
                b = boxes[orig_i]
                x1_n, y1_n = float(b[0] / w_src), float(b[1] / h_src)
                x2_n, y2_n = float(b[2] / w_src), float(b[3] / h_src)
                wn, hn = x2_n - x1_n, y2_n - y1_n
                if wn < 0.022 or hn < 0.024:
                    continue
                if 0.5 * (y1_n + y2_n) >= hood_cutoff_ratio:
                    continue
                if y2_n >= (hood_cutoff_ratio - 0.01) and wn >= 0.55:
                    continue
                base_type = ROAD_CLASS_MAP[int(sel_cls[orig_i])]
                if base_type == VehicleType.SEDAN and (hn / max(1e-4, wn)) > 0.82:
                    base_type = VehicleType.SUV
                detections.append(
                    Detection2D(
                        x1=x1_n,
                        y1=y1_n,
                        x2=x2_n,
                        y2=y2_n,
                        score=float(sel_scores[orig_i]),
                        vehicle_type=base_type,
                    )
                )

        # 2. Pedestrians (separate NMS)
        ped_idx = np.where((sel_cls == 0) & (sel_scores >= self.score_thresh))[0]
        if len(ped_idx) > 0:
            for k in _nms_boxes(boxes[ped_idx], sel_scores[ped_idx], self.iou_thresh):
                orig_i = int(ped_idx[k])
                b = boxes[orig_i]
                x1_n, y1_n = float(b[0] / w_src), float(b[1] / h_src)
                x2_n, y2_n = float(b[2] / w_src), float(b[3] / h_src)
                if 0.5 * (y1_n + y2_n) >= hood_cutoff_ratio:
                    continue
                detections.append(
                    Detection2D(
                        x1=x1_n,
                        y1=y1_n,
                        x2=x2_n,
                        y2=y2_n,
                        score=float(sel_scores[orig_i]),
                        vehicle_type=VehicleType.PEDESTRIAN,
                    )
                )

        # 3. Traffic lights (COCO class 9)
        traffic_lights: list[TrafficLightDetection] = []
        tl_idx = np.where((sel_cls == TRAFFIC_LIGHT_COCO_ID) & (sel_scores >= 0.30))[0]
        if len(tl_idx) > 0:
            for k in _nms_boxes(boxes[tl_idx], sel_scores[tl_idx], 0.45):
                orig_i = int(tl_idx[k])
                b = boxes[orig_i]
                ix1, iy1 = max(0, int(b[0])), max(0, int(b[1]))
                ix2, iy2 = min(w_src, int(b[2])), min(h_src, int(b[3]))
                color = _classify_traffic_light_color(frame_bgr[iy1:iy2, ix1:ix2])
                traffic_lights.append(
                    TrafficLightDetection(
                        x1=float(b[0] / w_src),
                        y1=float(b[1] / h_src),
                        x2=float(b[2] / w_src),
                        y2=float(b[3] / h_src),
                        score=float(sel_scores[orig_i]),
                        color=color,
                    )
                )

        return detections, traffic_lights
