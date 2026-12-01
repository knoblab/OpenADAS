"""Unit tests for unbounded DynamicRoadMap (1..N lanes fluidly)."""

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.road_topology import DynamicRoadMap
from lanevision.core.types import CalibrationConfig, LaneColor, LaneSlot


def _obs(
    adj_l: float | None = None,
    ego_l: float | None = None,
    ego_r: float | None = None,
    adj_r: float | None = None,
    y_adj_l: float | None = None,
    y_ego_l: float | None = None,
) -> dict[LaneSlot, tuple[float | None, float | None, float | None, list[tuple[float, float]]]]:
    return {
        LaneSlot.ADJ_LEFT: (adj_l, y_adj_l, 0.9 if adj_l is not None else None, []),
        LaneSlot.EGO_LEFT: (ego_l, y_ego_l, 0.9 if ego_l is not None else None, []),
        LaneSlot.EGO_RIGHT: (ego_r, None, 0.9 if ego_r is not None else None, []),
        LaneSlot.ADJ_RIGHT: (adj_r, None, 0.9 if adj_r is not None else None, []),
    }


def test_dynamic_lane_expansion_and_shrinking() -> None:
    proj = CameraProjector(CalibrationConfig())
    rm = DynamicRoadMap()

    # Start on a 2-lane road (boundaries 0 and 1 visible)
    for _ in range(3):
        curves, st = rm.update(_obs(ego_l=-1.75, ego_r=1.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)
    assert st.total_ego_lanes == 1
    assert st.ego_lane_index == 1

    # Dynamically discover right lane (b=2) -> expands to 2 lanes
    for _ in range(3):
        curves, st = rm.update(_obs(ego_l=-1.75, ego_r=1.75, adj_r=5.25), 3.5, 0.0, 0.0, proj, dt_s=0.067)
    assert st.total_ego_lanes == 2

    # Move right into Lane 2 and discover another right lane (b=3) -> expands to 3 lanes!
    for _ in range(4):
        rm.update(_obs(adj_l=-5.25, ego_l=-1.75, ego_r=1.75, adj_r=5.25), 3.5, 0.0, 0.0, proj, dt_s=0.067)
    # Shift smoothly right across b=1 into [b=1, b=2]
    for d in (-1.0, -1.75):
        rm.update(_obs(ego_l=-1.75 - d, ego_r=1.75 - d), 3.5, 0.0, 0.0, proj, dt_s=0.067)
    for _ in range(4):
        curves, st = rm.update(
            _obs(adj_l=-5.25, ego_l=-1.75, ego_r=1.75, adj_r=5.25), 3.5, 0.0, 0.0, proj, dt_s=0.067
        )
    assert st.total_ego_lanes == 3
    assert st.ego_lane_index == 2

    # Now b=3 (ADJ_RIGHT) merges/disappears while in FOV -> shrinks back to 2 lanes after ~2.6s!
    for _ in range(45):
        curves, st = rm.update(_obs(adj_l=-5.25, ego_l=-1.75, ego_r=1.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)
    assert st.total_ego_lanes == 2


def test_unbounded_lane_changes_preserve_yellow_center_line() -> None:
    proj = CameraProjector(CalibrationConfig())
    rm = DynamicRoadMap()

    # Start in Lane 1 with yellow center line at b=0
    for _ in range(4):
        curves, st = rm.update(_obs(ego_l=-1.75, ego_r=1.75, adj_r=5.25, y_ego_l=0.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)
    yellow_c = [c for c in curves if c.color == LaneColor.YELLOW]
    assert len(yellow_c) == 1
    cl_id = yellow_c[0].boundary_id
    assert st.has_center_line is True
    assert st.ego_lane_index == 1

    # Change right: Lane 1 -> Lane 2 -> Lane 3 -> Lane 4
    # Simulate ego_u moving continuously across 3 boundaries while UFLD swaps slots at each crossing
    for target_lane in range(1, 4):
        # Drift right across current EGO_RIGHT
        for frac in (0.65, 0.85):
            mid = (0.5 - frac) * 3.5
            rm.update(_obs(ego_l=mid - 1.75, ego_r=mid + 1.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)
        # Crossed into new lane (mid ~ +1.35m -> on left side of new lane)
        for mid in (1.35, 0.7, 0.0):
            curves, st = rm.update(
                _obs(adj_l=mid - 5.25, ego_l=mid - 1.75, ego_r=mid + 1.75, adj_r=mid + 5.25),
                3.5,
                0.0,
                0.0,
                proj,
                dt_s=0.067,
            )

    assert st.ego_lane_index == 4
    assert st.total_ego_lanes == 5
    # Even in Lane 4 (center line out of UFLD FOV!), yellow center line b=cl_id is STILL preserved!
    yellow_c4 = [c for c in curves if c.color == LaneColor.YELLOW]
    assert len(yellow_c4) == 1
    assert yellow_c4[0].boundary_id == cl_id

    # Change left back to Lane 2: Lane 4 -> Lane 3 -> Lane 2
    for _ in range(2):
        for frac in (0.35, 0.15):
            mid = (0.5 - frac) * 3.5
            rm.update(_obs(ego_l=mid - 1.75, ego_r=mid + 1.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)
        for mid in (-1.35, -0.7, 0.0):
            curves, st = rm.update(
                _obs(adj_l=mid - 5.25, ego_l=mid - 1.75, ego_r=mid + 1.75, adj_r=mid + 5.25),
                3.5,
                0.0,
                0.0,
                proj,
                dt_s=0.067,
            )

    assert st.ego_lane_index == 2
    yellow_c2 = [c for c in curves if c.color == LaneColor.YELLOW]
    assert len(yellow_c2) == 1
    assert yellow_c2[0].boundary_id == cl_id


def test_one_way_highway_no_fake_center_line() -> None:
    proj = CameraProjector(CalibrationConfig())
    rm = DynamicRoadMap()
    for _ in range(6):
        curves, st = rm.update(
            _obs(adj_l=-5.25, ego_l=-1.75, ego_r=1.75, adj_r=5.25, y_adj_l=0.0, y_ego_l=0.0),
            3.5,
            0.0,
            0.0,
            proj,
            dt_s=0.067,
        )
    assert st.has_center_line is False
    assert all(c.color == LaneColor.WHITE for c in curves)
    assert st.total_ego_lanes == 3


def test_hold_pauses_out_of_fov_boundary_decay() -> None:
    proj = CameraProjector(CalibrationConfig())
    rm = DynamicRoadMap()
    for _ in range(4):
        rm.update(_obs(ego_l=-1.75, ego_r=1.75, adj_r=5.25, y_ego_l=0.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)
    # Move to Lane 3 so b=0 is out of FOV
    for _ in range(2):
        for frac in (0.65, 0.85):
            mid = (0.5 - frac) * 3.5
            rm.update(_obs(ego_l=mid - 1.75, ego_r=mid + 1.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)
        for mid in (1.35, 0.0):
            rm.update(_obs(adj_l=mid - 5.25, ego_l=mid - 1.75, ego_r=mid + 1.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)

    # Wait 25s at HOLD (red light) -> out-of-FOV yellow center line MUST NOT expire!
    for _ in range(50):
        curves, st = rm.update(_obs(ego_l=-1.75, ego_r=1.75), 3.5, 0.0, 0.0, proj, dt_s=0.5, is_hold=True)
    assert st.has_center_line is True
    assert any(c.color == LaneColor.YELLOW for c in curves)


def test_yellow_line_never_flips_to_white_on_glare_or_occlusion() -> None:
    proj = CameraProjector(CalibrationConfig())
    rm = DynamicRoadMap()

    # Confirm yellow center line
    for _ in range(6):
        rm.update(_obs(ego_l=-1.75, ego_r=1.75, y_ego_l=0.75), 3.5, 0.0, 0.0, proj, dt_s=0.067)

    # 30 frames of faded/glare yellow (y_ratio=0.0, white_ratio=0.10 -> NOT neutral white paint!)
    for _ in range(30):
        obs = {
            LaneSlot.EGO_LEFT: (-1.75, 0.0, 0.8, [], 0.10, None),
            LaneSlot.EGO_RIGHT: (1.75, None, 0.9, [], None, None),
        }
        curves, st = rm.update(obs, 3.5, 0.0, 0.0, proj, dt_s=0.067)
    assert st.has_center_line is True
    assert next(c for c in curves if c.slot == LaneSlot.EGO_LEFT).color == LaneColor.YELLOW

    # Only after 30+ continuous frames of verified pure neutral white paint (white_ratio >= 0.65) should it revert
    for _ in range(36):
        obs = {
            LaneSlot.EGO_LEFT: (-1.75, 0.0, 0.8, [], 0.70, None),
            LaneSlot.EGO_RIGHT: (1.75, None, 0.9, [], None, None),
        }
        curves, st = rm.update(obs, 3.5, 0.0, 0.0, proj, dt_s=0.067)
    assert st.has_center_line is False


def test_merging_lane_converges_and_truncates_at_merge_point() -> None:
    proj = CameraProjector(CalibrationConfig())
    rm = DynamicRoadMap()
    for _ in range(6):
        obs = {
            LaneSlot.EGO_LEFT: (-1.75, 0.0, 0.8, [], 0.7, None),
            LaneSlot.EGO_RIGHT: (1.75, None, 0.9, [], None, None),
            LaneSlot.ADJ_RIGHT: (5.25, None, 0.9, [], None, (-0.2, -0.09)),
        }
        curves, st = rm.update(obs, 3.5, 0.0, 0.0, proj, dt_s=0.067)

    adj_r = next(c for c in curves if c.slot == LaneSlot.ADJ_RIGHT)
    assert adj_r.is_merging is True
    assert 6.0 <= adj_r.z_max_m < 60.0
    assert st.merge_alert == "MERGE_RIGHT"
