"""Unit tests for VisionSpeedEstimator (ground-plane optical flow)."""

import cv2
import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import CalibrationConfig
from lanevision.core.vision_speed import VisionSpeedEstimator


def _render_road_markers(proj: CameraProjector, z_offset: float) -> np.ndarray:
    h, w = 360, 640
    frame = np.full((h, w, 3), (75, 78, 82), dtype=np.uint8)
    # Draw crisp high-contrast road texture / dashed markings moving toward camera
    for base_z in range(4, 36, 3):
        z = float(base_z) - z_offset
        if z < 3.0:
            continue
        for x in (-2.2, -1.2, 0.0, 1.2, 2.2):
            uv = proj.ground_to_image(x, z)
            if uv is not None and 0.05 <= uv[0] <= 0.95 and 0.50 <= uv[1] <= 0.90:
                px, py = int(uv[0] * w), int(uv[1] * h)
                cv2.rectangle(frame, (px - 4, py - 3), (px + 4, py + 3), (225, 230, 235), -1)
    return frame


def test_stationary_frames_give_zero_speed() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.48, mount_height_m=1.25))
    est = VisionSpeedEstimator()
    frm = _render_road_markers(proj, z_offset=0.0)
    for _ in range(5):
        mps = est.update(frm, proj, dt_s=0.067)
    assert mps == 0.0


def test_synthetic_forward_road_motion_estimates_speed() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.48, mount_height_m=1.25))
    est = VisionSpeedEstimator()
    dt = 0.067
    for step in range(18):
        frm = _render_road_markers(proj, z_offset=step * 0.85)  # ~12.7 m/s (~46 km/h)
        est_mps = est.update(frm, proj, dt_s=dt)
    kmh = est_mps * 3.6
    assert 20.0 <= kmh <= 80.0
