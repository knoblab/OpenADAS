"""Core immutable domain types for LaneVision."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class VehicleType(str, Enum):
    SEDAN = "SEDAN"
    SUV = "SUV"
    TRUCK = "TRUCK"
    BUS = "BUS"
    MOTORCYCLE = "MOTORCYCLE"
    BICYCLE = "BICYCLE"
    PEDESTRIAN = "PEDESTRIAN"


class LaneSlot(str, Enum):
    EGO_LEFT = "EGO_LEFT"
    EGO_RIGHT = "EGO_RIGHT"
    ADJ_LEFT = "ADJ_LEFT"
    ADJ_RIGHT = "ADJ_RIGHT"
    ROAD_BOUNDARY = "ROAD_BOUNDARY"


class LaneStyle(str, Enum):
    SOLID = "SOLID"
    DASHED = "DASHED"


class LaneColor(str, Enum):
    WHITE = "WHITE"
    YELLOW = "YELLOW"


class ProximityLevel(str, Enum):
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    WARNING = "WARNING"


class TrafficLightColor(str, Enum):
    NONE = "NONE"
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


class IntersectionType(str, Enum):
    NONE = "NONE"
    FOUR_WAY = "FOUR_WAY"
    LEFT_JUNCTION = "LEFT_JUNCTION"
    RIGHT_JUNCTION = "RIGHT_JUNCTION"
    CROSSWALK = "CROSSWALK"


@dataclass(frozen=True)
class Detection2D:
    """Normalized [0..1] image-space detection."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    vehicle_type: VehicleType

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)


@dataclass(frozen=True)
class TrafficLightDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    color: TrafficLightColor


@dataclass(frozen=True)
class IntersectionState:
    is_intersection: bool = False
    intersection_type: IntersectionType = IntersectionType.NONE
    distance_m: float | None = None
    confidence: float = 0.0
    stop_line_v: float | None = None
    traffic_light_color: TrafficLightColor = TrafficLightColor.NONE
    traffic_lights: list[TrafficLightDetection] = field(default_factory=list)


@dataclass(frozen=True)
class TrackedVehicle:
    """3D tracked forward vehicle (strictly z_m >= 1.8m, no ego car)."""

    track_id: int
    vehicle_type: VehicleType
    x_m: float
    z_m: float
    vx_mps: float
    vz_mps: float
    yaw_rad: float
    confidence: float
    alpha: float
    is_lead: bool
    proximity: ProximityLevel
    box2d: Detection2D | None = None
    facing_us: bool = False
    lane_index: int | None = None


@dataclass(frozen=True)
class LaneCurve:
    """Quadratic ground-plane lane curve x(z) = c0 + c1*z + c2*z^2."""

    slot: LaneSlot
    c0: float
    c1: float
    c2: float
    confidence: float
    style: LaneStyle
    color: LaneColor
    image_points: list[tuple[float, float]] = field(default_factory=list)
    boundary_id: int | None = None
    z_max_m: float = 74.0
    is_merging: bool = False

    def eval_x(self, z_m: float) -> float:
        return self.c0 + self.c1 * z_m + self.c2 * z_m * z_m


@dataclass(frozen=True)
class RoadState:
    """Dynamic, unbounded road topology state."""

    ego_lane_index: int = 0
    total_ego_lanes: int = 0
    ego_road_u: float = 0.5
    has_center_line: bool = False
    merge_alert: str = "NONE"


@dataclass(frozen=True)
class SpeedState:
    speed_kmh: float
    is_hold: bool
    is_braking: bool
    has_gps_fix: bool
    source: str = "idle"


@dataclass(frozen=True)
class CalibrationConfig:
    horizon_ratio: float = 0.46
    mount_height_m: float = 1.25
    hfov_deg: float = 68.0
    horizontal_offset: float = 0.0
    manual_speed_kmh: float | None = None
    auto_hood_mask: bool = True
    hood_cutoff_ratio: float = 0.98
    auto_calibrate: bool = True
    src_aspect_ratio: float = 16.0 / 9.0


@dataclass(frozen=True)
class DiagnosticsState:
    pipeline_fps: float
    yolo_ms: float
    lane_ms: float
    backend: str
    active_source: str
    thermal_hint: str = "NORMAL"


@dataclass(frozen=True)
class DrivingSceneSnapshot:
    timestamp_ms: int
    speed: SpeedState
    vehicles: list[TrackedVehicle]
    lanes: list[LaneCurve]
    drivable_polygon: list[tuple[float, float]]
    lead_distance_m: float | None
    lead_proximity: ProximityLevel
    diagnostics: DiagnosticsState
    calibration: CalibrationConfig
    intersection: IntersectionState = field(default_factory=IntersectionState)
    ego_lane_change: str = "NONE"
    is_unmarked_road: bool = False
    road_state: RoadState = field(default_factory=RoadState)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_ms": self.timestamp_ms,
            "speed": asdict(self.speed),
            "vehicles": [
                {
                    "track_id": v.track_id,
                    "vehicle_type": v.vehicle_type.value,
                    "x_m": round(v.x_m, 3),
                    "z_m": round(v.z_m, 3),
                    "vx_mps": round(v.vx_mps, 3),
                    "vz_mps": round(v.vz_mps, 3),
                    "yaw_rad": round(v.yaw_rad, 4),
                    "confidence": round(v.confidence, 3),
                    "alpha": round(v.alpha, 3),
                    "is_lead": v.is_lead,
                    "proximity": v.proximity.value,
                    "facing_us": v.facing_us,
                    "lane_index": v.lane_index,
                    "box2d": (
                        {
                            "x1": round(v.box2d.x1, 4),
                            "y1": round(v.box2d.y1, 4),
                            "x2": round(v.box2d.x2, 4),
                            "y2": round(v.box2d.y2, 4),
                            "score": round(v.box2d.score, 3),
                            "vehicle_type": v.box2d.vehicle_type.value,
                        }
                        if v.box2d is not None
                        else None
                    ),
                }
                for v in self.vehicles
            ],
            "lanes": [
                {
                    "slot": l.slot.value,
                    "c0": round(l.c0, 4),
                    "c1": round(l.c1, 5),
                    "c2": round(l.c2, 6),
                    "confidence": round(l.confidence, 3),
                    "style": l.style.value,
                    "color": l.color.value,
                    "boundary_id": l.boundary_id,
                    "z_max_m": round(l.z_max_m, 1),
                    "is_merging": l.is_merging,
                    "image_points": [[round(u, 4), round(v, 4)] for u, v in l.image_points],
                }
                for l in self.lanes
            ],
            "drivable_polygon": [[round(u, 4), round(v, 4)] for u, v in self.drivable_polygon],
            "lead_distance_m": round(self.lead_distance_m, 2) if self.lead_distance_m is not None else None,
            "lead_proximity": self.lead_proximity.value,
            "intersection": {
                "is_intersection": self.intersection.is_intersection,
                "intersection_type": self.intersection.intersection_type.value,
                "distance_m": (
                    round(self.intersection.distance_m, 1)
                    if self.intersection.distance_m is not None
                    else None
                ),
                "confidence": round(self.intersection.confidence, 3),
                "stop_line_v": (
                    round(self.intersection.stop_line_v, 4)
                    if self.intersection.stop_line_v is not None
                    else None
                ),
                "traffic_light_color": self.intersection.traffic_light_color.value,
                "traffic_lights": [
                    {
                        "x1": round(tl.x1, 4),
                        "y1": round(tl.y1, 4),
                        "x2": round(tl.x2, 4),
                        "y2": round(tl.y2, 4),
                        "score": round(tl.score, 3),
                        "color": tl.color.value,
                    }
                    for tl in self.intersection.traffic_lights
                ],
            },
            "diagnostics": asdict(self.diagnostics),
            "calibration": asdict(self.calibration),
            "ego_lane_change": self.ego_lane_change,
            "is_unmarked_road": self.is_unmarked_road,
            "road_state": asdict(self.road_state),
        }
