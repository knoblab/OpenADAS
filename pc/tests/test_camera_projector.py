"""Unit tests for CameraProjector IPM and vehicle depth fusion."""

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import CalibrationConfig, Detection2D, VehicleType


def test_horizon_and_ground_projection() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25, hfov_deg=62.0))
    # Above horizon must return None
    assert proj.image_to_ground(0.5, 0.30) is None
    # Below horizon at center should return x ~ 0 and positive z
    pt = proj.image_to_ground(0.5, 0.72)
    assert pt is not None
    x_m, z_m = pt
    assert abs(x_m) < 0.1
    assert 2.0 <= z_m <= 40.0

    # Roundtrip ground_to_image
    uv = proj.ground_to_image(x_m, z_m)
    assert uv is not None
    assert abs(uv[0] - 0.5) < 1e-3
    assert abs(uv[1] - 0.72) < 1e-3


def test_vehicle_position_forward_only() -> None:
    proj = CameraProjector(CalibrationConfig())
    det = Detection2D(x1=0.45, y1=0.48, x2=0.55, y2=0.62, score=0.9, vehicle_type=VehicleType.SEDAN)
    pos = proj.estimate_vehicle_position(det)
    assert pos is not None
    x_m, z_m = pos
    assert abs(x_m) < 1.0
    assert 2.0 <= z_m <= 75.0


def test_action_cam_155_deg_projection_and_roundtrip() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.48, mount_height_m=1.25, hfov_deg=155.0))
    # Equidistant fisheye keeps center focal length realistic (> 180px, not collapsed to ~71px)
    assert proj.fx > 180.0

    for u_in, v_in in ((0.50, 0.68), (0.12, 0.72), (0.88, 0.72)):
        pt = proj.image_to_ground(u_in, v_in)
        assert pt is not None
        uv = proj.ground_to_image(pt[0], pt[1])
        assert uv is not None
        assert abs(uv[0] - u_in) < 1e-3
        assert abs(uv[1] - v_in) < 1e-3

    det_center = Detection2D(x1=0.46, y1=0.48, x2=0.54, y2=0.60, score=0.9, vehicle_type=VehicleType.SEDAN)
    pos_c = proj.estimate_vehicle_position(det_center)
    assert pos_c is not None and abs(pos_c[0]) < 1.0 and 4.0 <= pos_c[1] <= 40.0

    det_edge = Detection2D(x1=0.08, y1=0.50, x2=0.18, y2=0.65, score=0.9, vehicle_type=VehicleType.SUV)
    pos_e = proj.estimate_vehicle_position(det_edge)
    assert pos_e is not None and pos_e[0] < -2.5 and 3.0 <= pos_e[1] <= 40.0
