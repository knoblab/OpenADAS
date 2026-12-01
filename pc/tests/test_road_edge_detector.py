"""Unit tests for UnmarkedRoadDetector (rural / unpaved / unmarked roads)."""

import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.road_edge_detector import UnmarkedRoadDetector
from lanevision.core.types import CalibrationConfig, LaneSlot


def test_unmarked_rural_road_boundaries_and_polygon() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.48, mount_height_m=1.25))
    detector = UnmarkedRoadDetector()
    h, w = 360, 640
    # Grass/soil background (greenish-brown BGR)
    frame_bgr = np.full((h, w, 3), (45, 95, 65), dtype=np.uint8)

    # Gray/tan concrete rural road from x = -1.6m to +1.6m (near-field 2.0m to far 40.0m)
    for z in np.linspace(2.0, 40.0, 200):
        uv_l = proj.ground_to_image(-1.6, float(z))
        uv_r = proj.ground_to_image(1.6, float(z))
        if uv_l and uv_r:
            py = int(round(0.5 * (uv_l[1] + uv_r[1]) * h))
            x0 = max(0, int(round(uv_l[0] * w)))
            x1 = min(w, int(round(uv_r[0] * w)))
            if 0 <= py < h and x1 > x0 + 6:
                frame_bgr[max(0, py - 3) : min(h, py + 4), x0:x1] = (145, 152, 158)

    lanes, poly = detector.detect(frame_bgr, proj, hood_cutoff_ratio=0.88, horizon_ratio=0.48)
    slots = {l.slot: l for l in lanes}
    assert LaneSlot.EGO_LEFT in slots
    assert LaneSlot.EGO_RIGHT in slots
    assert slots[LaneSlot.EGO_LEFT].c0 < 0.0
    assert slots[LaneSlot.EGO_RIGHT].c0 > 0.0
    assert len(poly) >= 8
