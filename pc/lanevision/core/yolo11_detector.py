"""YOLO11 (640x384 rectangular) vehicle, pedestrian, traffic-light & stop-sign detector."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np

from lanevision.core.runtime_backend import InferenceEngine
from lanevision.core.types import (
    Detection2D,
    TrafficLightColor,
    TrafficLightDetection,
    VehicleType,
)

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
STOP_SIGN_COCO_ID = 11


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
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
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    bright = (s >= 70) & (v >= 115)
    if not np.any(bright):
        return TrafficLightColor.NONE
    weight = np.where(v >= 180, 2, 1)
    red_cnt = int(np.sum(weight * (bright & ((h <= 14) | (h >= 162)))))
    yel_cnt = int(np.sum(weight * (bright & (h >= 15) & (h <= 36))))
    grn_cnt = int(np.sum(weight * (bright & (h >= 40) & (h <= 96))))
    best = max(red_cnt, yel_cnt, grn_cnt)
    if best < 2:
        return TrafficLightColor.NONE
    if best == red_cnt:
        return TrafficLightColor.RED
    if best == yel_cnt:
        return TrafficLightColor.YELLOW
    return TrafficLightColor.GREEN


class Yolo11VehicleDetector:
    """Runs YOLO11n/s [1, 3, 384, 640] RGB 0..1 -> [1, 84, 5040] via OpenVINO GPU/CPU."""

    INPUT_W = 640
    INPUT_H = 384

    def __init__(
        self,
        model_path: str | pathlib.Path,
        low_score_thresh: float = 0.20,
        high_score_thresh: float = 0.40,
        iou_thresh: float = 0.48,
        prefer_gpu: bool = True,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        self.low_score_thresh = low_score_thresh
        self.high_score_thresh = high_score_thresh
        self.iou_thresh = iou_thresh
        self.engine = InferenceEngine(
            self.model_path,
            prefer_gpu=prefer_gpu,
            u8_bgr_preprocess={"scale": 255.0},
        )
        self.backend_name = self.engine.backend_name
        if self.engine.accepts_u8_bgr:
            self._u8_buf = np.empty((1, self.INPUT_H, self.INPUT_W, 3), dtype=np.uint8)
            self._f32_buf = None
        else:
            self._u8_buf = None
            self._f32_buf = np.empty((1, 3, self.INPUT_H, self.INPUT_W), dtype=np.float32)

    def detect(self, frame_bgr: np.ndarray, hood_cutoff_ratio: float = 0.98) -> list[Detection2D]:
        dets, _, _ = self.detect_all(frame_bgr, hood_cutoff_ratio=hood_cutoff_ratio)
        return dets

    def detect_all(
        self, frame_bgr: np.ndarray, hood_cutoff_ratio: float = 0.98
    ) -> tuple[list[Detection2D], list[TrafficLightDetection], bool]:
        """Detect vehicles (high+low conf for ByteTrack), traffic lights, and stop signs."""
        h_src, w_src = frame_bgr.shape[:2]
        resized = (
            frame_bgr
            if (w_src == self.INPUT_W and h_src == self.INPUT_H)
            else cv2.resize(frame_bgr, (self.INPUT_W, self.INPUT_H), interpolation=cv2.INTER_LINEAR)
        )
        cut_y = max(0, min(self.INPUT_H, int(round(self.INPUT_H * hood_cutoff_ratio))))

        if self._u8_buf is not None:
            np.copyto(self._u8_buf[0], resized)
            if cut_y < self.INPUT_H:
                self._u8_buf[0, cut_y:, :, :] = 114
            out = self.engine.infer(self._u8_buf)[0][0]  # [84, 5040]
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            if cut_y < self.INPUT_H:
                rgb[cut_y:, :, :] = 0.45
            assert self._f32_buf is not None
            self._f32_buf[0] = rgb.transpose(2, 0, 1)
            out = self.engine.infer(self._f32_buf)[0][0]  # [84, 5040]
        preds = out.T  # [5040, 84]

        cls_scores = preds[:, 4:]
        cls_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(cls_ids)), cls_ids]

        mask = scores >= self.low_score_thresh
        if not np.any(mask):
            return [], [], False

        idxs = np.where(mask)[0]
        sel_cls = cls_ids[idxs]
        allowed = set(ROAD_CLASS_MAP.keys()) | {TRAFFIC_LIGHT_COCO_ID, STOP_SIGN_COCO_ID}
        keep_mask = np.isin(sel_cls, list(allowed))
        if not np.any(keep_mask):
            return [], [], False

        idxs = idxs[keep_mask]
        sel_preds = preds[idxs]
        sel_cls = cls_ids[idxs]
        sel_scores = scores[idxs]

        cx = sel_preds[:, 0] / float(self.INPUT_W)
        cy = sel_preds[:, 1] / float(self.INPUT_H)
        bw = sel_preds[:, 2] / float(self.INPUT_W)
        bh = sel_preds[:, 3] / float(self.INPUT_H)
        boxes = np.stack(
            [
                np.clip(cx - bw * 0.5, 0.0, 1.0),
                np.clip(cy - bh * 0.5, 0.0, 1.0),
                np.clip(cx + bw * 0.5, 0.0, 1.0),
                np.clip(cy + bh * 0.5, 0.0, 1.0),
            ],
            axis=1,
        )

        detections: list[Detection2D] = []

        # 1. Class-agnostic NMS across ALL vehicle classes
        veh_idx = np.where(np.isin(sel_cls, VEHICLE_COCO_IDS))[0]
        if len(veh_idx) > 0:
            for k in _nms_boxes(boxes[veh_idx], sel_scores[veh_idx], self.iou_thresh):
                orig_i = int(veh_idx[k])
                b = boxes[orig_i]
                x1_n, y1_n, x2_n, y2_n = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                wn, hn = x2_n - x1_n, y2_n - y1_n
                if wn < 0.018 or hn < 0.020:
                    continue
                if 0.5 * (y1_n + y2_n) >= hood_cutoff_ratio:
                    continue
                if y2_n >= (hood_cutoff_ratio - 0.01) and wn >= 0.55:
                    continue
                vtype = ROAD_CLASS_MAP[int(sel_cls[orig_i])]
                if vtype == VehicleType.SEDAN and (hn / max(1e-4, wn)) > 0.82:
                    vtype = VehicleType.SUV
                detections.append(
                    Detection2D(
                        x1=x1_n,
                        y1=y1_n,
                        x2=x2_n,
                        y2=y2_n,
                        score=float(sel_scores[orig_i]),
                        vehicle_type=vtype,
                    )
                )

        # 2. Pedestrians
        ped_idx = np.where((sel_cls == 0) & (sel_scores >= self.high_score_thresh))[0]
        if len(ped_idx) > 0:
            for k in _nms_boxes(boxes[ped_idx], sel_scores[ped_idx], self.iou_thresh):
                orig_i = int(ped_idx[k])
                b = boxes[orig_i]
                if 0.5 * (b[1] + b[3]) >= hood_cutoff_ratio:
                    continue
                detections.append(
                    Detection2D(
                        x1=float(b[0]),
                        y1=float(b[1]),
                        x2=float(b[2]),
                        y2=float(b[3]),
                        score=float(sel_scores[orig_i]),
                        vehicle_type=VehicleType.PEDESTRIAN,
                    )
                )

        # 3. Traffic lights (ignore low-ground car taillight false positives)
        traffic_lights: list[TrafficLightDetection] = []
        tl_idx = np.where((sel_cls == TRAFFIC_LIGHT_COCO_ID) & (sel_scores >= 0.22))[0]
        if len(tl_idx) > 0:
            for k in _nms_boxes(boxes[tl_idx], sel_scores[tl_idx], 0.45):
                orig_i = int(tl_idx[k])
                b = boxes[orig_i]
                if 0.5 * (b[1] + b[3]) > 0.62:
                    continue
                ix1, iy1 = max(0, int(b[0] * w_src)), max(0, int(b[1] * h_src))
                ix2, iy2 = min(w_src, int(b[2] * w_src)), min(h_src, int(b[3] * h_src))
                color = _classify_traffic_light_color(frame_bgr[iy1:iy2, ix1:ix2])
                traffic_lights.append(
                    TrafficLightDetection(
                        x1=float(b[0]),
                        y1=float(b[1]),
                        x2=float(b[2]),
                        y2=float(b[3]),
                        score=float(sel_scores[orig_i]),
                        color=color,
                    )
                )

        # 4. Stop signs
        has_stop_sign = bool(
            np.any((sel_cls == STOP_SIGN_COCO_ID) & (sel_scores >= self.high_score_thresh))
        )

        return detections, traffic_lights, has_stop_sign
