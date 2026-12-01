"""Single-queue interleaved GPU scheduler (zero iGPU contention, 45-55+ FPS)."""

from __future__ import annotations

import pathlib
import threading
import time
from dataclasses import replace
from typing import Any

import numpy as np

from lanevision.core.auto_calibrator import AutoCameraCalibrator
from lanevision.core.camera_projector import CameraProjector
from lanevision.core.hood_detector import HoodMaskDetector
from lanevision.core.intersection_detector import IntersectionDetector, detect_stop_line_v
from lanevision.core.lane_curve_fitter import LaneCurveFitter
from lanevision.core.road_edge_detector import UnmarkedRoadDetector
from lanevision.core.twinlite_detector import TwinLiteLaneDetector
from lanevision.core.types import (
    CalibrationConfig,
    DiagnosticsState,
    DrivingSceneSnapshot,
    LaneCurve,
    RoadState,
    SpeedState,
)
from lanevision.core.ufld_detector import UfldLaneDetector
from lanevision.core.vehicle_tracker import VehicleTracker
from lanevision.core.vision_speed import VisionSpeedEstimator
from lanevision.core.yolo11_detector import Yolo11VehicleDetector
from lanevision.core.yolox_detector import YoloxVehicleDetector


class PerceptionPipeline:
    """Runs YOLO11 + UFLD serialized on a single GPU queue with interleaved lane stride."""

    def __init__(
        self,
        vehicle_model_path: str | pathlib.Path,
        lane_model_path: str | pathlib.Path,
        lane_every_n_frames: int = 4,
        async_lane: bool = False,
    ) -> None:
        v_path = pathlib.Path(vehicle_model_path)
        l_path = pathlib.Path(lane_model_path)
        self._models_dir = v_path.parent

        self._use_yolo11 = v_path.suffix.lower() == ".onnx"
        self.veh_detector: Any = (
            Yolo11VehicleDetector(v_path) if self._use_yolo11 else YoloxVehicleDetector(v_path)
        )

        self._use_ufld = "ufld" in l_path.name.lower()
        self.lane_detector: Any = (
            UfldLaneDetector(l_path) if self._use_ufld else TwinLiteLaneDetector(l_path)
        )

        self.lane_every_n_frames = max(1, lane_every_n_frames)
        self.model_profile = "accurate" if "11s" in v_path.name else "fast"

        self.calibration = CalibrationConfig()
        self.projector = CameraProjector(self.calibration, width=640, height=360)
        self.auto_calibrator = AutoCameraCalibrator()
        self.hood_detector = HoodMaskDetector()
        self.lane_fitter = LaneCurveFitter()
        self.unmarked_road_detector = UnmarkedRoadDetector()
        self.vision_speed = VisionSpeedEstimator()
        self.vehicle_tracker = VehicleTracker()
        self.intersection_detector = IntersectionDetector()

        self._frame_idx: int = 0
        self._hold_since_s: float | None = None
        self._last_ts_s: float | None = None
        self._last_lane_ts_s: float | None = None
        self._ema_fps = 0.0
        self._ema_yolo_ms = 0.0
        self._ema_lane_ms = 0.0

        self._lock = threading.Lock()
        self._last_lanes: list[LaneCurve] = []
        self._last_drivable: list[tuple[float, float]] = []
        self._last_da_mask: np.ndarray | None = None
        self._last_stop_line_v: float | None = None
        self._is_unmarked_road: bool = False
        self._last_in_intersection: bool = False
        self._last_veh_boxes: list[Any] = []

    def switch_vehicle_model(self, profile: str) -> str:
        name = "yolo11s_640x384.onnx" if profile == "accurate" else "yolo11n_640x384.onnx"
        target = self._models_dir / name
        if not target.exists():
            return self.model_profile
        new_det = Yolo11VehicleDetector(target)
        with self._lock:
            self.veh_detector = new_det
            self._use_yolo11 = True
            self.model_profile = "accurate" if profile == "accurate" else "fast"
        return self.model_profile

    def close(self) -> None:
        pass

    def update_calibration(self, config: CalibrationConfig) -> None:
        with self._lock:
            self.calibration = config
            self.projector.update_config(config)

    def reset_tracking(self) -> None:
        self.auto_calibrator.reset()
        self.hood_detector.reset()
        self.lane_fitter.reset()
        self.unmarked_road_detector.reset()
        self.vision_speed.reset()
        self.vehicle_tracker.reset()
        self.intersection_detector.reset()
        with self._lock:
            self._frame_idx = 0
            self._hold_since_s = None
            self._last_lanes = []
            self._last_drivable = []
            self._last_da_mask = None
            self._last_stop_line_v = None
            self._is_unmarked_road = False
            self._last_in_intersection = False
            self._last_veh_boxes = []

    def estimate_vision_speed_mps(self, frame_bgr: np.ndarray, dt_s: float) -> float:
        with self._lock:
            return self.vision_speed.update(
                frame_bgr, self.projector, dt_s, exclude_boxes=self._last_veh_boxes
            )

    def _run_lane_step(
        self,
        frame_bgr: np.ndarray,
        hood_cutoff: float,
        horizon_ratio: float,
        lane_dt: float,
        is_hold: bool = False,
    ) -> None:
        t0 = time.perf_counter()
        if self._use_ufld:
            ufld_lanes, frame_resized = self.lane_detector.detect_lanes(
                frame_bgr, hood_cutoff_ratio=hood_cutoff
            )
            stop_line_v = detect_stop_line_v(frame_bgr, horizon_ratio, hood_cutoff)
            lanes, left_line, right_line = self.lane_fitter.update_from_ufld(
                ufld_lanes=ufld_lanes,
                frame=frame_resized,
                projector=self.projector,
                dt_s=lane_dt,
                is_bgr=True,
                hood_cutoff_ratio=hood_cutoff,
                is_hold=is_hold,
                in_intersection=self._last_in_intersection,
            )
            da_mask = None
            drivable: list[tuple[float, float]] = []
            has_painted_ego = sum(
                1 for s in ufld_lanes.values() if len(s) >= 3
            ) >= 2
            if not has_painted_ego and len(lanes) < 2:
                unmarked_lanes, unmarked_poly = self.unmarked_road_detector.detect(
                    frame_bgr, self.projector, hood_cutoff, horizon_ratio
                )
                if unmarked_lanes:
                    lanes = unmarked_lanes
                    drivable = unmarked_poly
                    self._is_unmarked_road = True
                else:
                    self._is_unmarked_road = False
            else:
                self._is_unmarked_road = False
        else:
            da_mask, ll_mask, frame_rgb = self.lane_detector.segment(
                frame_bgr, hood_cutoff_ratio=hood_cutoff
            )
            lanes, drivable, stop_line_v, left_line, right_line = self.lane_fitter.update_with_meta(
                ll_mask=ll_mask,
                da_mask=da_mask,
                frame_rgb=frame_rgb,
                projector=self.projector,
                dt_s=lane_dt,
            )
        lane_ms = (time.perf_counter() - t0) * 1000.0
        self._ema_lane_ms = (
            lane_ms if self._ema_lane_ms == 0.0 else (0.8 * self._ema_lane_ms + 0.2 * lane_ms)
        )
        self._last_lanes = lanes
        self._last_drivable = drivable
        self._last_da_mask = da_mask
        self._last_stop_line_v = stop_line_v

        if self.calibration.auto_calibrate and left_line is not None and right_line is not None:
            updated_cal = self.auto_calibrator.update(
                self.calibration, left_line, right_line, img_width=640, img_height=360
            )
            if updated_cal != self.calibration:
                self.calibration = updated_cal
                self.projector.update_config(updated_cal)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        speed_state: SpeedState,
        active_source: str,
    ) -> DrivingSceneSnapshot:
        now_s = time.monotonic()
        dt_s = 0.03 if self._last_ts_s is None else max(0.005, min(0.25, now_s - self._last_ts_s))
        self._last_ts_s = now_s

        inst_fps = 1.0 / dt_s
        self._ema_fps = inst_fps if self._ema_fps == 0.0 else (0.85 * self._ema_fps + 0.15 * inst_fps)

        if speed_state.is_hold:
            if self._hold_since_s is None:
                self._hold_since_s = now_s
        else:
            self._hold_since_s = None
        is_idle_hold = self._hold_since_s is not None and (now_s - self._hold_since_s) > 2.0
        effective_stride = 12 if is_idle_hold else self.lane_every_n_frames

        with self._lock:
            # 0. Hood Masking: every frame for first 3 frames, then every 10th frame
            if self.calibration.auto_hood_mask:
                if self._frame_idx < 3 or (self._frame_idx % 10 == 0):
                    effective_hood = self.hood_detector.update(frame_bgr, self.calibration.horizon_ratio)
                    if abs(effective_hood - self.calibration.hood_cutoff_ratio) > 0.002:
                        self.calibration = replace(self.calibration, hood_cutoff_ratio=effective_hood)
                        self.projector.update_config(self.calibration)
                effective_hood = self.calibration.hood_cutoff_ratio
            else:
                effective_hood = self.calibration.hood_cutoff_ratio

            # 1. Interleaved Lane Step on same queue (zero GPU thread contention!)
            if self._frame_idx % effective_stride == 0 or not self._last_lanes:
                lane_dt = (
                    dt_s
                    if self._last_lane_ts_s is None
                    else max(0.02, min(0.5, now_s - self._last_lane_ts_s))
                )
                self._last_lane_ts_s = now_s
                self._run_lane_step(
                    frame_bgr,
                    effective_hood,
                    self.calibration.horizon_ratio,
                    lane_dt,
                    is_hold=speed_state.is_hold,
                )

            # 2. Vehicle + Traffic Light Detection
            t1 = time.perf_counter()
            if self._use_yolo11:
                detections, traffic_lights, has_stop_sign = self.veh_detector.detect_all(
                    frame_bgr, hood_cutoff_ratio=effective_hood
                )
            else:
                detections, traffic_lights = self.veh_detector.detect_all(
                    frame_bgr, hood_cutoff_ratio=effective_hood
                )
                has_stop_sign = False
            yolo_ms = (time.perf_counter() - t1) * 1000.0
            self._ema_yolo_ms = (
                yolo_ms if self._ema_yolo_ms == 0.0 else (0.8 * self._ema_yolo_ms + 0.2 * yolo_ms)
            )
            backend_str = f"{self.veh_detector.backend_name} ({self.model_profile})"

            # 3. 3D Vehicle Tracking & Forward Proximity
            ego_mps = speed_state.speed_kmh / 3.6
            vehicles, lead_dist, lead_prox = self.vehicle_tracker.update(
                detections=detections,
                projector=self.projector,
                lanes=self._last_lanes,
                ego_speed_mps=ego_mps,
                dt_s=dt_s,
            )

            # 4. Intersection & Traffic-Light State
            intersection = self.intersection_detector.update(
                da_mask=self._last_da_mask,
                stop_line_v=self._last_stop_line_v,
                traffic_lights=traffic_lights,
                vehicles=vehicles,
                projector=self.projector,
                has_stop_sign=has_stop_sign,
            )
            self._last_in_intersection = intersection.is_intersection
            self._last_veh_boxes = [v.box2d for v in vehicles if v.box2d is not None]
            road_state = (
                RoadState()
                if self._is_unmarked_road
                else self.lane_fitter.road_state
            )

            self._frame_idx += 1
            return DrivingSceneSnapshot(
                timestamp_ms=int(time.time() * 1000),
                speed=speed_state,
                vehicles=vehicles,
                lanes=list(self._last_lanes),
                drivable_polygon=list(self._last_drivable),
                lead_distance_m=lead_dist,
                lead_proximity=lead_prox,
                diagnostics=DiagnosticsState(
                    pipeline_fps=round(self._ema_fps, 1),
                    yolo_ms=round(self._ema_yolo_ms, 1),
                    lane_ms=round(self._ema_lane_ms, 1),
                    backend=backend_str,
                    active_source=active_source,
                    thermal_hint="ECO_HOLD" if is_idle_hold else "NORMAL",
                ),
                calibration=self.calibration,
                intersection=intersection,
                ego_lane_change=self.lane_fitter.ego_lane_change,
                is_unmarked_road=self._is_unmarked_road,
                road_state=road_state,
            )
