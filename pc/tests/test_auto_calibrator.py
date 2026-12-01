"""Unit tests for AutoCameraCalibrator."""

from lanevision.core.auto_calibrator import AutoCameraCalibrator, default_hfov_for_source
from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import CalibrationConfig


def test_default_hfov_for_ultrawide_video() -> None:
    assert default_hfov_for_source("video", 2980.0 / 1440.0) == 108.0
    assert default_hfov_for_source("video", 16.0 / 9.0) == 92.0
    assert default_hfov_for_source("usb_phone", 16.0 / 9.0) == 70.0


def test_vanishing_point_convergence() -> None:
    # True horizon at 0.58, horizontal_offset +0.03
    true_cfg = CalibrationConfig(
        horizon_ratio=0.58,
        mount_height_m=1.30,
        hfov_deg=108.0,
        horizontal_offset=0.03,
        src_aspect_ratio=2980.0 / 1440.0,
    )
    proj = CameraProjector(true_cfg, 640, 360)
    uv_l1 = proj.ground_to_image(-1.75, 8.0)
    uv_l2 = proj.ground_to_image(-1.75, 25.0)
    uv_r1 = proj.ground_to_image(1.75, 8.0)
    uv_r2 = proj.ground_to_image(1.75, 25.0)
    assert uv_l1 and uv_l2 and uv_r1 and uv_r2

    b_l = (uv_l2[0] - uv_l1[0]) / (uv_l2[1] - uv_l1[1])
    a_l = uv_l1[0] - b_l * uv_l1[1]
    b_r = (uv_r2[0] - uv_r1[0]) / (uv_r2[1] - uv_r1[1])
    a_r = uv_r1[0] - b_r * uv_r1[1]

    cal = AutoCameraCalibrator()
    cfg = CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25, hfov_deg=108.0, src_aspect_ratio=2980.0 / 1440.0)
    for _ in range(15):
        cfg = cal.update(cfg, (a_l, b_l), (a_r, b_r), 640, 360)

    assert abs(cfg.horizon_ratio - 0.58) < 0.03
    assert abs(cfg.horizontal_offset - 0.03) < 0.02
