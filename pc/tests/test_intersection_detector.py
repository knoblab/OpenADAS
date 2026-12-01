"""Unit tests for IntersectionDetector."""

import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.intersection_detector import IntersectionDetector
from lanevision.core.types import (
    CalibrationConfig,
    IntersectionType,
    TrafficLightColor,
    TrafficLightDetection,
)


def test_four_way_flare_and_traffic_light_hysteresis() -> None:
    proj = CameraProjector(CalibrationConfig())
    det = IntersectionDetector()
    h, w = 360, 640
    da_mask = np.zeros((h, w), dtype=bool)
    # Wide drivable area reaching both left & right edges in mid-zone
    da_mask[int(0.56 * h) : int(0.84 * h), :] = True
    tls = [TrafficLightDetection(x1=0.45, y1=0.20, x2=0.48, y2=0.28, score=0.85, color=TrafficLightColor.RED)]

    for _ in range(3):
        st = det.update(da_mask, stop_line_v=0.72, traffic_lights=tls, vehicles=[], projector=proj)

    assert st.is_intersection is True
    assert st.intersection_type == IntersectionType.FOUR_WAY
    assert st.traffic_light_color == TrafficLightColor.RED
    assert st.distance_m is not None and 6.0 <= st.distance_m <= 40.0


def test_traffic_light_confirmed_independently_of_intersection() -> None:
    proj = CameraProjector(CalibrationConfig())
    det = IntersectionDetector()
    tl = TrafficLightDetection(x1=0.45, y1=0.15, x2=0.49, y2=0.25, score=0.42, color=TrafficLightColor.GREEN)
    # 2 frames of traffic light alone (score 0.45 < 0.50 -> is_intersection False, but HUD signal GREEN confirmed!)
    for _ in range(2):
        state = det.update(da_mask=None, stop_line_v=None, traffic_lights=[tl], vehicles=[], projector=proj)
    assert state.is_intersection is False
    assert state.traffic_light_color == TrafficLightColor.GREEN
