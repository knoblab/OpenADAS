"""60 FPS forward-only highway simulation for instant UI/3D/HUD testing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import (
    CalibrationConfig,
    Detection2D,
    DiagnosticsState,
    DrivingSceneSnapshot,
    LaneColor,
    LaneCurve,
    LaneSlot,
    LaneStyle,
    ProximityLevel,
    SpeedState,
    TrackedVehicle,
    VehicleType,
)


@dataclass
class _SimActor:
    track_id: int
    vehicle_type: VehicleType
    lane_offset_m: float
    z_m: float
    rel_speed_mps: float


class DemoHighwaySimulator:
    """Procedural forward-only multi-lane highway scenario (no ego car rendered)."""

    def __init__(self) -> None:
        self._start_s = time.monotonic()
        self._actors: list[_SimActor] = [
            _SimActor(1, VehicleType.SUV, 0.0, 26.0, 0.0),         # In-path lead vehicle
            _SimActor(2, VehicleType.SEDAN, -3.55, 16.0, 3.2),     # Left lane overtaking
            _SimActor(3, VehicleType.TRUCK, 3.65, 34.0, -2.2),     # Right lane truck
            _SimActor(4, VehicleType.SEDAN, 3.55, 11.5, 2.4),      # Right lane sedan
            _SimActor(5, VehicleType.MOTORCYCLE, -3.45, 42.0, 4.5),
            _SimActor(6, VehicleType.SEDAN, 0.05, 52.0, 0.5),
        ]
        self._last_t = self._start_s
        self._projector = CameraProjector(CalibrationConfig(), width=640, height=360)

    def step(self, calibration: CalibrationConfig) -> DrivingSceneSnapshot:
        now = time.monotonic()
        dt = max(0.005, min(0.1, now - self._last_t))
        self._last_t = now
        elapsed = now - self._start_s
        self._projector.update_config(calibration)

        # Smooth highway speed profile with occasional slow-down to showcase CAUTION/WARNING
        cycle = elapsed % 28.0
        if calibration.manual_speed_kmh is not None:
            speed_kmh = max(0.0, calibration.manual_speed_kmh)
            is_braking = False
        elif cycle < 18.0:
            speed_kmh = 74.0 + 6.0 * math.sin(elapsed * 0.45)
            is_braking = False
        elif cycle < 23.0:
            # Gentle braking phase
            t_b = (cycle - 18.0) / 5.0
            speed_kmh = 74.0 - 46.0 * math.sin(t_b * math.pi * 0.5)
            is_braking = True
        else:
            t_r = (cycle - 23.0) / 5.0
            speed_kmh = 28.0 + 46.0 * t_r
            is_braking = False

        is_hold = speed_kmh < 1.0
        ego_mps = speed_kmh / 3.6

        # Smooth S-curve highway geometry
        c2 = 0.0014 * math.sin(elapsed * 0.25)
        c1 = 0.015 * math.cos(elapsed * 0.25)
        lane_specs = [
            (LaneSlot.ADJ_LEFT, -5.25, LaneStyle.SOLID, LaneColor.YELLOW),
            (LaneSlot.EGO_LEFT, -1.78, LaneStyle.DASHED, LaneColor.WHITE),
            (LaneSlot.EGO_RIGHT, 1.78, LaneStyle.DASHED, LaneColor.WHITE),
            (LaneSlot.ADJ_RIGHT, 5.25, LaneStyle.SOLID, LaneColor.WHITE),
        ]
        z_samples = [3.0, 6.0, 10.0, 16.0, 24.0, 34.0, 46.0, 60.0]
        lanes: list[LaneCurve] = []
        for slot, c0, style, color in lane_specs:
            img_pts: list[tuple[float, float]] = []
            for z in z_samples:
                x = c0 + c1 * z + c2 * z * z
                uv = self._projector.ground_to_image(x, z)
                if uv is not None and -0.2 <= uv[0] <= 1.2 and 0.0 <= uv[1] <= 1.05:
                    img_pts.append(uv)
            lanes.append(
                LaneCurve(
                    slot=slot,
                    c0=c0,
                    c1=c1,
                    c2=c2,
                    confidence=0.96,
                    style=style,
                    color=color,
                    image_points=img_pts,
                )
            )

        # Update forward-only actors (always z >= 6.0m)
        lead_dist: float | None = None
        lead_prox = ProximityLevel.SAFE
        vehicles: list[TrackedVehicle] = []

        for actor in self._actors:
            if actor.track_id == 1:
                # Lead vehicle oscillates smoothly between 8.5m and 28m
                actor.z_m = 18.0 + 9.5 * math.sin(elapsed * 0.42)
                actor.rel_speed_mps = 4.0 * math.cos(elapsed * 0.42)
            else:
                actor.z_m += actor.rel_speed_mps * dt
                if actor.z_m > 68.0:
                    actor.z_m = 7.5
                elif actor.z_m < 6.5:
                    actor.z_m = 65.0

            x_m = actor.lane_offset_m + c1 * actor.z_m + c2 * actor.z_m * actor.z_m
            yaw = math.atan(c1 + 2.0 * c2 * actor.z_m)
            is_lead = actor.track_id == 1
            prox = ProximityLevel.SAFE
            if is_lead:
                lead_dist = actor.z_m
                if actor.z_m < 10.5:
                    prox = ProximityLevel.WARNING
                elif actor.z_m < 16.5:
                    prox = ProximityLevel.CAUTION
                lead_prox = prox

            uv_bot = self._projector.ground_to_image(x_m, actor.z_m)
            box2d = None
            if uv_bot is not None:
                bw = min(0.28, max(0.03, 1.85 / actor.z_m * 0.85))
                bh = bw * (1.15 if actor.vehicle_type == VehicleType.TRUCK else 0.78)
                box2d = Detection2D(
                    x1=max(0.0, uv_bot[0] - bw * 0.5),
                    y1=max(0.0, uv_bot[1] - bh),
                    x2=min(1.0, uv_bot[0] + bw * 0.5),
                    y2=min(1.0, uv_bot[1]),
                    score=0.95,
                    vehicle_type=actor.vehicle_type,
                )

            vehicles.append(
                TrackedVehicle(
                    track_id=actor.track_id,
                    vehicle_type=actor.vehicle_type,
                    x_m=x_m,
                    z_m=actor.z_m,
                    vx_mps=0.0,
                    vz_mps=actor.rel_speed_mps,
                    yaw_rad=yaw,
                    confidence=0.95,
                    alpha=1.0,
                    is_lead=is_lead,
                    proximity=prox,
                    box2d=box2d,
                )
            )

        return DrivingSceneSnapshot(
            timestamp_ms=int(time.time() * 1000),
            speed=SpeedState(
                speed_kmh=round(speed_kmh, 1),
                is_hold=is_hold,
                is_braking=is_braking,
                has_gps_fix=True,
                source="demo",
            ),
            vehicles=sorted(vehicles, key=lambda v: v.z_m),
            lanes=lanes,
            drivable_polygon=[],
            lead_distance_m=lead_dist,
            lead_proximity=lead_prox,
            diagnostics=DiagnosticsState(
                pipeline_fps=60.0,
                yolo_ms=0.0,
                lane_ms=0.0,
                backend="Demo Simulator",
                active_source="demo",
                thermal_hint="NORMAL",
            ),
            calibration=calibration,
        )
