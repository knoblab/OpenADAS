"""Unit tests for VehicleTracker (forward-only & lead-car proximity)."""

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import (
    CalibrationConfig,
    Detection2D,
    LaneColor,
    LaneCurve,
    LaneSlot,
    LaneStyle,
    ProximityLevel,
    VehicleType,
)
from lanevision.core.vehicle_tracker import VehicleTracker


def test_tracker_lead_vehicle_and_proximity() -> None:
    proj = CameraProjector(CalibrationConfig())
    tracker = VehicleTracker()

    # Large close-up vehicle in center lane -> WARNING
    close_det = Detection2D(x1=0.35, y1=0.45, x2=0.65, y2=0.88, score=0.92, vehicle_type=VehicleType.SUV)
    for _ in range(3):
        vehicles, lead_dist, prox = tracker.update([close_det], proj, [], ego_speed_mps=20.0, dt_s=0.05)

    assert len(vehicles) == 1
    assert vehicles[0].z_m >= 1.8
    assert vehicles[0].is_lead is True
    assert lead_dist is not None and lead_dist < 16.0
    assert prox in (ProximityLevel.CAUTION, ProximityLevel.WARNING)


def test_bytetrack_low_conf_recovery() -> None:
    proj = CameraProjector(CalibrationConfig())
    tracker = VehicleTracker()

    # Confirm track with high-conf detections
    hi = Detection2D(x1=0.45, y1=0.50, x2=0.55, y2=0.66, score=0.75, vehicle_type=VehicleType.SEDAN)
    for _ in range(2):
        vehicles, _, _ = tracker.update([hi], proj, [], ego_speed_mps=15.0, dt_s=0.05)
    assert len(vehicles) == 1
    tid = vehicles[0].track_id

    # Rain occlusion drops confidence to 0.25 -> ByteTrack Stage 2 must keep the same track alive!
    lo = Detection2D(x1=0.452, y1=0.502, x2=0.552, y2=0.662, score=0.25, vehicle_type=VehicleType.SEDAN)
    vehicles, _, _ = tracker.update([lo], proj, [], ego_speed_mps=15.0, dt_s=0.05)
    assert len(vehicles) == 1
    assert vehicles[0].track_id == tid


def test_oncoming_vehicle_facing_us() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.50, hfov_deg=90.0))
    tracker = VehicleTracker()

    # Oncoming car on the left lane closing rapidly toward camera (z shrinks 46m -> 16m over ~1.0s)
    for step in range(13):
        z_m = 46.0 - step * 2.5
        uv_l = proj.ground_to_image(-4.2, z_m)
        assert uv_l is not None
        bw = 1.85 / (2.0 * z_m)  # Exact pinhole normalized width for hfov=90 deg
        bh = bw * 1.42
        det = Detection2D(
            x1=max(0.0, uv_l[0] - bw * 0.5),
            y1=max(0.0, uv_l[1] - bh),
            x2=min(1.0, uv_l[0] + bw * 0.5),
            y2=min(1.0, uv_l[1]),
            score=0.85,
            vehicle_type=VehicleType.SEDAN,
        )
        vehicles, _, _ = tracker.update([det], proj, [], ego_speed_mps=15.0, dt_s=0.08)

    assert len(vehicles) == 1
    assert vehicles[0].x_m < -2.0
    assert vehicles[0].facing_us is True


def test_lane1_same_direction_slower_car_not_oncoming() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.50, hfov_deg=90.0))
    lanes = [
        LaneCurve(LaneSlot.ADJ_LEFT, c0=-5.25, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.SOLID, color=LaneColor.YELLOW),
        LaneCurve(LaneSlot.EGO_LEFT, c0=-1.75, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.DASHED, color=LaneColor.WHITE),
        LaneCurve(LaneSlot.EGO_RIGHT, c0=1.75, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.SOLID, color=LaneColor.WHITE),
    ]

    # Case A: with ADJ_LEFT yellow line, ego at 60 km/h (16.7 m/s) passing stopped car in Lane 1 (x=-3.5m)
    tracker_a = VehicleTracker()
    for step in range(6):
        z_m = 28.0 - step * 1.3  # relative vz ~ -16.2 m/s (stopped car: v_ground ~ 0)
        uv = proj.ground_to_image(-3.5, z_m)
        assert uv is not None
        bw = 1.85 / z_m * 0.9
        bh = bw * 0.8
        det = Detection2D(
            x1=max(0.0, uv[0] - bw * 0.5),
            y1=max(0.0, uv[1] - bh),
            x2=min(1.0, uv[0] + bw * 0.5),
            y2=min(1.0, uv[1]),
            score=0.85,
            vehicle_type=VehicleType.SEDAN,
        )
        vehicles, _, _ = tracker_a.update([det], proj, lanes, ego_speed_mps=16.7, dt_s=0.08)
    assert len(vehicles) == 1
    assert vehicles[0].facing_us is False

    # Case B: without yellow line, slower car in Lane 1 (v_ground = +4 m/s, relative vz = -12.7 m/s)
    tracker_b = VehicleTracker()
    for step in range(6):
        z_m = 28.0 - step * 1.0
        uv = proj.ground_to_image(-3.5, z_m)
        assert uv is not None
        bw = 1.85 / z_m * 0.9
        bh = bw * 0.8
        det = Detection2D(
            x1=max(0.0, uv[0] - bw * 0.5),
            y1=max(0.0, uv[1] - bh),
            x2=min(1.0, uv[0] + bw * 0.5),
            y2=min(1.0, uv[1]),
            score=0.85,
            vehicle_type=VehicleType.SEDAN,
        )
        vehicles, _, _ = tracker_b.update([det], proj, [], ego_speed_mps=16.7, dt_s=0.08)
    assert len(vehicles) == 1
    assert vehicles[0].facing_us is False


def test_soft_lane_centering_bias_not_hard_snap() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.50, hfov_deg=90.0))
    tracker = VehicleTracker()
    lanes = [
        LaneCurve(LaneSlot.EGO_LEFT, c0=-1.75, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.DASHED, color=LaneColor.WHITE),
        LaneCurve(LaneSlot.EGO_RIGHT, c0=1.75, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.SOLID, color=LaneColor.WHITE),
    ]
    # Car slightly right of ego center at x = +0.55m
    uv = proj.ground_to_image(0.55, 20.0)
    assert uv is not None
    bw = 1.85 / 20.0 * 0.9
    det = Detection2D(
        x1=uv[0] - bw * 0.5,
        y1=uv[1] - bw * 0.8,
        x2=uv[0] + bw * 0.5,
        y2=uv[1],
        score=0.85,
        vehicle_type=VehicleType.SEDAN,
    )
    for _ in range(4):
        vehicles, _, _ = tracker.update([det], proj, lanes, ego_speed_mps=15.0, dt_s=0.06)
    assert len(vehicles) == 1
    # Softly pulled toward 0.0 (less than raw 0.55), but NOT hard-snapped to 0.0!
    assert 0.15 < vehicles[0].x_m < 0.50


def test_vehicle_lane_assignment_hysteresis_and_interpolation() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.50, hfov_deg=90.0))
    tracker = VehicleTracker()
    lanes = [
        LaneCurve(LaneSlot.EGO_LEFT, c0=-1.75, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.DASHED, color=LaneColor.WHITE, boundary_id=0),
        LaneCurve(LaneSlot.EGO_RIGHT, c0=1.75, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.DASHED, color=LaneColor.WHITE, boundary_id=1),
        LaneCurve(LaneSlot.ADJ_RIGHT, c0=5.25, c1=0.0, c2=0.0, confidence=0.9, style=LaneStyle.SOLID, color=LaneColor.WHITE, boundary_id=2),
    ]

    def make_det(x_m: float, z_m: float = 22.0) -> Detection2D:
        uv = proj.ground_to_image(x_m, z_m)
        assert uv is not None
        bw = 1.85 / (2.0 * z_m)
        return Detection2D(uv[0] - bw * 0.5, uv[1] - bw * 1.4, uv[0] + bw * 0.5, uv[1], 0.85, VehicleType.SEDAN)

    # Confirm car in ego lane (lane_index=0)
    for _ in range(4):
        vehs, _, _ = tracker.update([make_det(0.1)], proj, lanes, ego_speed_mps=15.0, dt_s=0.067)
    assert vehs[0].lane_index == 0

    # Brief 2-frame jitter across right boundary (x=2.2m) -> hysteresis must keep lane_index=0!
    for _ in range(2):
        vehs, _, _ = tracker.update([make_det(2.2)], proj, lanes, ego_speed_mps=15.0, dt_s=0.067)
    assert vehs[0].lane_index == 0

    # Sustained 25-frame (~1.6s) lane change to right lane (x=3.5m) -> transitions cleanly to lane_index=1
    for _ in range(25):
        vehs, _, _ = tracker.update([make_det(3.5)], proj, lanes, ego_speed_mps=15.0, dt_s=0.067)
    assert vehs[0].lane_index == 1
    assert vehs[0].x_m > 1.8
