"""Unit tests for LaneCurveFitter."""

import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.lane_curve_fitter import LaneCurveFitter
from lanevision.core.types import CalibrationConfig, LaneColor, LaneSlot, LaneStyle


def test_fit_synthetic_straight_and_yellow_lanes() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 360, 640
    ll_mask = np.zeros((h, w), dtype=bool)
    da_mask = np.zeros((h, w), dtype=bool)
    frame_rgb = np.full((h, w, 3), 235, dtype=np.uint8)

    # Project synthetic EGO_LEFT (-1.8m, yellow solid) and EGO_RIGHT (+1.8m, white dashed)
    for z in np.linspace(4.0, 40.0, 120):
        uv_l = proj.ground_to_image(-1.8, float(z))
        if uv_l is not None:
            px, py = int(uv_l[0] * w), int(uv_l[1] * h)
            if 0 <= py < h and 3 <= px < w - 3:
                ll_mask[py, px - 2 : px + 3] = True
                frame_rgb[py, px - 2 : px + 3] = [245, 200, 40]  # yellow RGB

        if int(z) % 6 < 3:  # dashed right lane
            uv_r = proj.ground_to_image(1.8, float(z))
            if uv_r is not None:
                px, py = int(uv_r[0] * w), int(uv_r[1] * h)
                if 0 <= py < h and 3 <= px < w - 3:
                    ll_mask[py, px - 2 : px + 3] = True

        da_mask[int(0.55 * h) : int(0.95 * h), int(0.2 * w) : int(0.8 * w)] = True

    curves, poly = fitter.update(ll_mask, da_mask, frame_rgb, proj, dt_s=0.05)
    slots = {c.slot: c for c in curves}
    assert LaneSlot.EGO_LEFT in slots
    assert LaneSlot.EGO_RIGHT in slots
    assert abs(slots[LaneSlot.EGO_LEFT].eval_x(10.0) + 1.8) < 0.45
    assert abs(slots[LaneSlot.EGO_RIGHT].eval_x(10.0) - 1.8) < 0.45
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.YELLOW
    assert slots[LaneSlot.EGO_RIGHT].style == LaneStyle.DASHED
    assert len(poly) >= 4

    # Parallel guarantee & gentle curvature bound: lanes must never cross or over-bend
    assert abs(slots[LaneSlot.EGO_LEFT].c2) <= 0.0018
    for z in (0.0, 15.0, 30.0, 60.0):
        width_z = slots[LaneSlot.EGO_RIGHT].eval_x(z) - slots[LaneSlot.EGO_LEFT].eval_x(z)
        assert 3.0 <= width_z <= 4.1


def test_yellow_center_line_asphalt_relative() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    # Warm-tinted wet asphalt background (should NOT trigger false yellow on white lines!)
    frame_bgr = np.full((h, w, 3), (82, 88, 92), dtype=np.uint8)

    pts_l = []
    pts_r = []
    for z in np.linspace(6.0, 32.0, 10):
        uv_l = proj.ground_to_image(-1.75, float(z))
        uv_r = proj.ground_to_image(1.75, float(z))
        if uv_l and 0.0 <= uv_l[1] < 0.99:
            px, py = int(uv_l[0] * w), int(uv_l[1] * h)
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (40, 185, 225)
            pts_l.append(uv_l)
        if uv_r and 0.0 <= uv_r[1] < 0.99:
            px, py = int(uv_r[0] * w), int(uv_r[1] * h)
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (210, 220, 228)
            pts_r.append(uv_r)

    lanes, _, _ = fitter.update_from_ufld(
        {LaneSlot.EGO_LEFT: pts_l, LaneSlot.EGO_RIGHT: pts_r},
        frame_bgr,
        proj,
        dt_s=0.05,
        is_bgr=True,
    )
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.YELLOW
    assert slots[LaneSlot.EGO_RIGHT].color == LaneColor.WHITE


def test_yellow_white_no_flicker_on_single_spike() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    white_frame = np.full((h, w, 3), (85, 88, 90), dtype=np.uint8)
    yellow_frame = white_frame.copy()

    pts_el, pts_er = [], []
    for z in np.linspace(6.0, 30.0, 10):
        uv_el = proj.ground_to_image(-1.75, float(z))
        uv_er = proj.ground_to_image(1.75, float(z))
        if uv_el and 0.0 <= uv_el[1] < 0.96:
            px, py = int(uv_el[0] * w), int(uv_el[1] * h)
            white_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            # Moderate/noisy yellow on only half the points (ratio ~ 0.40) -> 1 spike shouldn't flip!
            if len(pts_el) % 2 == 0:
                yellow_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (50, 170, 210)
            else:
                yellow_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            pts_el.append(uv_el)
        if uv_er and 0.0 <= uv_er[1] < 0.96:
            px, py = int(uv_er[0] * w), int(uv_er[1] * h)
            white_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            yellow_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            pts_er.append(uv_er)

    # 3 white frames + 1 noisy spike -> must stay WHITE
    for frm in (white_frame, white_frame, white_frame, yellow_frame):
        lanes, _, _ = fitter.update_from_ufld(
            {LaneSlot.EGO_LEFT: pts_el, LaneSlot.EGO_RIGHT: pts_er},
            frm,
            proj,
            dt_s=0.067,
            is_bgr=True,
        )
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.WHITE


def test_solid_vs_dashed_classification() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    frame_bgr = np.full((h, w, 3), (82, 85, 88), dtype=np.uint8)

    pts_l, pts_r = [], []
    # Continuous solid paint on EGO_RIGHT
    for z in np.linspace(4.0, 34.0, 180):
        uv_r = proj.ground_to_image(1.75, float(z))
        if uv_r and 0.0 <= uv_r[1] < 0.96:
            px, py = int(uv_r[0] * w), int(uv_r[1] * h)
            frame_bgr[max(0, py - 2) : min(h, py + 3), max(0, px - 3) : min(w, px + 4)] = (225, 228, 232)
    for z in np.linspace(5.0, 34.0, 12):
        uv_r = proj.ground_to_image(1.75, float(z))
        if uv_r and 0.0 <= uv_r[1] < 0.96:
            pts_r.append(uv_r)

    # Sparse dashed paint on EGO_LEFT (paint only in 2 short dashes)
    for z in np.linspace(5.0, 34.0, 12):
        uv_l = proj.ground_to_image(-1.75, float(z))
        if uv_l and 0.0 <= uv_l[1] < 0.96:
            if int(z) in (6, 7, 20, 21):
                px, py = int(uv_l[0] * w), int(uv_l[1] * h)
                frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (225, 228, 232)
            pts_l.append(uv_l)

    for _ in range(3):
        lanes, _, _ = fitter.update_from_ufld(
            {LaneSlot.EGO_LEFT: pts_l, LaneSlot.EGO_RIGHT: pts_r},
            frame_bgr,
            proj,
            dt_s=0.067,
            is_bgr=True,
        )
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_RIGHT].style == LaneStyle.SOLID
    assert slots[LaneSlot.EGO_LEFT].style == LaneStyle.DASHED


def test_ego_lane_change_shifts_yellow_slot() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    frame_bgr = np.full((h, w, 3), (82, 85, 88), dtype=np.uint8)

    def make_uvs(offset_x: float) -> dict[LaneSlot, list[tuple[float, float]]]:
        out: dict[LaneSlot, list[tuple[float, float]]] = {}
        for slot, bx in ((LaneSlot.ADJ_LEFT, -5.25), (LaneSlot.EGO_LEFT, -1.75), (LaneSlot.EGO_RIGHT, 1.75)):
            pts = []
            for z in np.linspace(6.0, 30.0, 8):
                uv = proj.ground_to_image(bx + offset_x, float(z))
                if uv and 0.02 < uv[0] < 0.98 and 0.0 <= uv[1] < 0.96:
                    pts.append(uv)
            out[slot] = pts
        return out

    # Step 1: Establish yellow on ADJ_LEFT while in Lane 2
    ufld_2 = make_uvs(0.0)
    for u, v in ufld_2[LaneSlot.ADJ_LEFT]:
        px, py = int(u * w), int(v * h)
        frame_bgr[max(0, py - 2) : min(h, py + 3), max(0, px - 4) : min(w, px + 5)] = (45, 175, 220)
    for _ in range(4):
        fitter.update_from_ufld(ufld_2, frame_bgr, proj, dt_s=0.067, is_bgr=True)
    assert fitter._slot_is_yellow.get(LaneSlot.ADJ_LEFT) is True

    # Step 2: Ego drifts left (+1.7m lane-center offset), then crosses left boundary -> now on right side of new lane (-1.5m)
    for _ in range(5):
        fitter.update_from_ufld(make_uvs(1.7), frame_bgr, proj, dt_s=0.067, is_bgr=True)
    ufld_1 = make_uvs(-1.5)
    ufld_1[LaneSlot.ADJ_LEFT] = []
    for _ in range(2):
        lanes, _, _ = fitter.update_from_ufld(ufld_1, frame_bgr, proj, dt_s=0.067, is_bgr=True)
    assert fitter.ego_lane_change == "LEFT"
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.YELLOW


def test_yellow_adj_left_near_edge_and_wet_contrast() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    # Wet overcast asphalt
    frame_bgr = np.full((h, w, 3), (95, 98, 100), dtype=np.uint8)

    pts_al, pts_el, pts_er = [], [], []
    for z in np.linspace(6.0, 30.0, 8):
        uv_al = proj.ground_to_image(-5.25, float(z))
        uv_el = proj.ground_to_image(-1.75, float(z))
        uv_er = proj.ground_to_image(1.75, float(z))
        if uv_al and 0.006 <= uv_al[0] < 0.99 and 0.0 <= uv_al[1] < 0.96:
            px, py = int(uv_al[0] * w), int(uv_al[1] * h)
            # Low-contrast wet yellow paint extending into px < 24 edge region
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 2) : min(w, px + 3)] = (
                78,
                118,
                136,
            )
            pts_al.append(uv_al)
        if uv_el and 0.0 <= uv_el[1] < 0.96:
            px, py = int(uv_el[0] * w), int(uv_el[1] * h)
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 2) : min(w, px + 3)] = (
                195,
                200,
                205,
            )
            pts_el.append(uv_el)
        if uv_er and 0.0 <= uv_er[1] < 0.96:
            px, py = int(uv_er[0] * w), int(uv_er[1] * h)
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 2) : min(w, px + 3)] = (
                195,
                200,
                205,
            )
            pts_er.append(uv_er)

    lanes, _, _ = fitter.update_from_ufld(
        {LaneSlot.ADJ_LEFT: pts_al, LaneSlot.EGO_LEFT: pts_el, LaneSlot.EGO_RIGHT: pts_er},
        frame_bgr,
        proj,
        dt_s=0.05,
        is_bgr=True,
    )
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.ADJ_LEFT].color == LaneColor.YELLOW
    assert slots[LaneSlot.ADJ_LEFT].style == LaneStyle.SOLID
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.WHITE
    assert slots[LaneSlot.EGO_RIGHT].color == LaneColor.WHITE


def test_yellow_adj_left_projected_fallback() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    frame_bgr = np.full((h, w, 3), (85, 88, 90), dtype=np.uint8)

    pts_el, pts_er = [], []
    for z in np.linspace(5.0, 32.0, 12):
        uv_el = proj.ground_to_image(-1.75, float(z))
        uv_er = proj.ground_to_image(1.75, float(z))
        uv_al = proj.ground_to_image(-5.25, float(z))
        if uv_el and 0.0 <= uv_el[1] < 0.95:
            px, py = int(uv_el[0] * w), int(uv_el[1] * h)
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 2) : min(w, px + 3)] = (
                205,
                210,
                215,
            )
            pts_el.append(uv_el)
        if uv_er and 0.0 <= uv_er[1] < 0.95:
            px, py = int(uv_er[0] * w), int(uv_er[1] * h)
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 2) : min(w, px + 3)] = (
                205,
                210,
                215,
            )
            pts_er.append(uv_er)
        if uv_al and 0.02 <= uv_al[0] <= 0.52 and 0.48 <= uv_al[1] < 0.95:
            px, py = int(uv_al[0] * w), int(uv_al[1] * h)
            frame_bgr[max(0, py - 2) : min(h, py + 3), max(0, px - 4) : min(w, px + 5)] = (
                45,
                175,
                215,
            )

    # First tick establishes road spine; second tick exercises projected ADJ_LEFT fallback
    for _ in range(2):
        lanes, _, _ = fitter.update_from_ufld(
            {LaneSlot.EGO_LEFT: pts_el, LaneSlot.EGO_RIGHT: pts_er},
            frame_bgr,
            proj,
            dt_s=0.05,
            is_bgr=True,
        )
    slots = {l.slot: l for l in lanes}
    assert LaneSlot.ADJ_LEFT in slots
    assert slots[LaneSlot.ADJ_LEFT].color == LaneColor.YELLOW
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.WHITE


def test_yellow_wet_glare_darker_than_asphalt() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    # Bright sky-reflecting wet asphalt (glare, ~24 luma brighter than the yellow paint)
    frame_bgr = np.full((h, w, 3), (170, 173, 176), dtype=np.uint8)

    pts_el, pts_er = [], []
    for z in np.linspace(6.0, 30.0, 10):
        uv_el = proj.ground_to_image(-1.75, float(z))
        uv_er = proj.ground_to_image(1.75, float(z))
        if uv_el and 0.0 <= uv_el[1] < 0.96:
            px, py = int(uv_el[0] * w), int(uv_el[1] * h)
            # Yellow paint darker than bright sky-glare asphalt
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (
                120,
                152,
                174,
            )
            pts_el.append(uv_el)
        if uv_er and 0.0 <= uv_er[1] < 0.96:
            px, py = int(uv_er[0] * w), int(uv_er[1] * h)
            # Warm-tinted white lane
            frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (
                188,
                195,
                205,
            )
            pts_er.append(uv_er)

    lanes, _, _ = fitter.update_from_ufld(
        {LaneSlot.EGO_LEFT: pts_el, LaneSlot.EGO_RIGHT: pts_er},
        frame_bgr,
        proj,
        dt_s=0.067,
        is_bgr=True,
    )
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.YELLOW
    assert slots[LaneSlot.EGO_RIGHT].color == LaneColor.WHITE


def test_yellow_white_no_flicker_on_single_spike() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    white_frame = np.full((h, w, 3), (85, 88, 90), dtype=np.uint8)
    yellow_frame = white_frame.copy()

    pts_el, pts_er = [], []
    for z in np.linspace(6.0, 30.0, 10):
        uv_el = proj.ground_to_image(-1.75, float(z))
        uv_er = proj.ground_to_image(1.75, float(z))
        if uv_el and 0.0 <= uv_el[1] < 0.96:
            px, py = int(uv_el[0] * w), int(uv_el[1] * h)
            white_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            # Moderate/noisy yellow on only half the points (ratio ~ 0.40) -> 1 spike shouldn't flip!
            if len(pts_el) % 2 == 0:
                yellow_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (50, 170, 210)
            else:
                yellow_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            pts_el.append(uv_el)
        if uv_er and 0.0 <= uv_er[1] < 0.96:
            px, py = int(uv_er[0] * w), int(uv_er[1] * h)
            white_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            yellow_frame[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (205, 210, 215)
            pts_er.append(uv_er)

    # 3 white frames + 1 noisy spike -> must stay WHITE
    for frm in (white_frame, white_frame, white_frame, yellow_frame):
        lanes, _, _ = fitter.update_from_ufld(
            {LaneSlot.EGO_LEFT: pts_el, LaneSlot.EGO_RIGHT: pts_er},
            frm,
            proj,
            dt_s=0.067,
            is_bgr=True,
        )
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.WHITE


def test_solid_vs_dashed_classification() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    frame_bgr = np.full((h, w, 3), (82, 85, 88), dtype=np.uint8)

    pts_l, pts_r = [], []
    # Continuous solid paint on EGO_RIGHT
    for z in np.linspace(4.0, 34.0, 180):
        uv_r = proj.ground_to_image(1.75, float(z))
        if uv_r and 0.0 <= uv_r[1] < 0.96:
            px, py = int(uv_r[0] * w), int(uv_r[1] * h)
            frame_bgr[max(0, py - 2) : min(h, py + 3), max(0, px - 3) : min(w, px + 4)] = (225, 228, 232)
    for z in np.linspace(5.0, 34.0, 12):
        uv_r = proj.ground_to_image(1.75, float(z))
        if uv_r and 0.0 <= uv_r[1] < 0.96:
            pts_r.append(uv_r)

    # Sparse dashed paint on EGO_LEFT (paint only in 2 short dashes)
    for z in np.linspace(5.0, 34.0, 12):
        uv_l = proj.ground_to_image(-1.75, float(z))
        if uv_l and 0.0 <= uv_l[1] < 0.96:
            if int(z) in (6, 7, 20, 21):
                px, py = int(uv_l[0] * w), int(uv_l[1] * h)
                frame_bgr[max(0, py - 1) : min(h, py + 2), max(0, px - 3) : min(w, px + 4)] = (225, 228, 232)
            pts_l.append(uv_l)

    for _ in range(3):
        lanes, _, _ = fitter.update_from_ufld(
            {LaneSlot.EGO_LEFT: pts_l, LaneSlot.EGO_RIGHT: pts_r},
            frame_bgr,
            proj,
            dt_s=0.067,
            is_bgr=True,
        )
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_RIGHT].style == LaneStyle.SOLID
    assert slots[LaneSlot.EGO_LEFT].style == LaneStyle.DASHED


def test_ego_lane_change_shifts_yellow_slot() -> None:
    proj = CameraProjector(CalibrationConfig(horizon_ratio=0.46, mount_height_m=1.25))
    fitter = LaneCurveFitter()
    h, w = 288, 800
    frame_bgr = np.full((h, w, 3), (82, 85, 88), dtype=np.uint8)

    def make_uvs(offset_x: float) -> dict[LaneSlot, list[tuple[float, float]]]:
        out: dict[LaneSlot, list[tuple[float, float]]] = {}
        for slot, bx in ((LaneSlot.ADJ_LEFT, -5.25), (LaneSlot.EGO_LEFT, -1.75), (LaneSlot.EGO_RIGHT, 1.75)):
            pts = []
            for z in np.linspace(6.0, 30.0, 8):
                uv = proj.ground_to_image(bx + offset_x, float(z))
                if uv and 0.02 < uv[0] < 0.98 and 0.0 <= uv[1] < 0.96:
                    pts.append(uv)
            out[slot] = pts
        return out

    # Step 1: Establish yellow on ADJ_LEFT while in Lane 2
    ufld_2 = make_uvs(0.0)
    for u, v in ufld_2[LaneSlot.ADJ_LEFT]:
        px, py = int(u * w), int(v * h)
        frame_bgr[max(0, py - 2) : min(h, py + 3), max(0, px - 4) : min(w, px + 5)] = (45, 175, 220)
    for _ in range(4):
        fitter.update_from_ufld(ufld_2, frame_bgr, proj, dt_s=0.067, is_bgr=True)
    assert fitter._slot_is_yellow.get(LaneSlot.ADJ_LEFT) is True

    # Step 2: Ego drifts left (+1.7m lane-center offset), then crosses left boundary -> now on right side of new lane (-1.5m)
    for _ in range(5):
        fitter.update_from_ufld(make_uvs(1.7), frame_bgr, proj, dt_s=0.067, is_bgr=True)
    ufld_1 = make_uvs(-1.5)
    ufld_1[LaneSlot.ADJ_LEFT] = []
    for _ in range(2):
        lanes, _, _ = fitter.update_from_ufld(ufld_1, frame_bgr, proj, dt_s=0.067, is_bgr=True)
    assert fitter.ego_lane_change == "LEFT"
    slots = {l.slot: l for l in lanes}
    assert slots[LaneSlot.EGO_LEFT].color == LaneColor.YELLOW
