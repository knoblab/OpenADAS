"""Connected-component lane filtering + rigid parallel road spline fitter."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass

import cv2
import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.road_topology import DynamicRoadMap
from lanevision.core.types import LaneColor, LaneCurve, LaneSlot, LaneStyle, RoadState


@dataclass
class _SlotMeta:
    confidence: float
    style: LaneStyle
    color: LaneColor
    age_s: float = 0.0


def _sample_dense_polyline(
    pts: list[tuple[float, float]], h: int, hood_cutoff_ratio: float
) -> list[tuple[float, float]]:
    """Sort polyline by v_norm, interpolate ~3px vertical steps, and extend slightly into near-field."""
    if len(pts) < 2:
        return list(pts)
    ordered = sorted(pts, key=lambda p: p[1])
    dense: list[tuple[float, float]] = []
    step_v = 3.0 / max(1.0, float(h))
    for i in range(len(ordered) - 1):
        u0, v0 = ordered[i]
        u1, v1 = ordered[i + 1]
        dense.append((u0, v0))
        dv = v1 - v0
        if dv > step_v * 1.5:
            n_sub = min(12, int(dv / step_v))
            for k in range(1, n_sub):
                t = k / float(n_sub)
                dense.append((u0 + t * (u1 - u0), v0 + t * dv))
    dense.append(ordered[-1])

    # Extrapolate bottommost segment slightly downward to catch crisp near-field yellow paint
    u_a, v_a = ordered[-2]
    u_b, v_b = ordered[-1]
    dv_end = v_b - v_a
    if dv_end > 0.01:
        slope = (u_b - u_a) / dv_end
        v_limit = min(hood_cutoff_ratio - 0.015, v_b + 0.06)
        v_cur = v_b + step_v
        while v_cur <= v_limit:
            u_cur = u_b + slope * (v_cur - v_b)
            if 0.0 <= u_cur <= 1.0:
                dense.append((u_cur, v_cur))
            v_cur += step_v
    return dense


def _evaluate_lane_appearance(
    frame: np.ndarray,
    pts: list[tuple[float, float]],
    is_bgr: bool = True,
    half_w: int = 24,
    hood_cutoff_ratio: float = 0.96,
    compute_color: bool = True,
    compute_solid: bool = True,
) -> tuple[float, float, float, int]:
    """Evaluate (yellow_ratio, white_ratio, solid_duty, transitions) in one vectorized pass."""
    if not pts:
        return 0.0, 0.0, 0.0, 0
    h, w = frame.shape[:2]
    sampled = _sample_dense_polyline(pts, h, hood_cutoff_ratio)
    if not sampled:
        return 0.0, 0.0, 0.0, 0

    arr = np.asarray(sampled, dtype=np.float32)
    pxs = np.rint(arr[:, 0] * w).astype(np.int32)
    pys = np.rint(arr[:, 1] * h).astype(np.int32)
    keep = (pys >= 1) & (pys < h - 1) & (pxs >= 4) & (pxs < w - 4)
    if not np.any(keep):
        return 0.0, 0.0, 0.0, 0
    pxs = pxs[keep]
    pys = pys[keep]
    n_rows = len(pxs)

    band_off = np.arange(-half_w, half_w + 1, dtype=np.int32)
    band_x = pxs[:, None] + band_off[None, :]
    band_valid = (band_x >= 0) & (band_x < w)
    band_x_clip = np.clip(band_x, 0, w - 1)
    band = frame[pys[:, None], band_x_clip].astype(np.float32)

    bg_w = 14
    left_off = np.arange(-(half_w + bg_w), -half_w, dtype=np.int32)
    right_off = np.arange(half_w, half_w + bg_w, dtype=np.int32)
    left_ok = pxs >= (half_w + bg_w)
    right_ok = (pxs + half_w + bg_w) <= w
    fallback_x = np.linspace(
        int(w * 0.2), max(int(w * 0.2) + 1, int(w * 0.8) - 1), bg_w, dtype=np.int32
    )
    fallback_x = np.clip(fallback_x, 0, w - 1)

    bg_left_x = np.where(
        left_ok[:, None],
        pxs[:, None] + left_off[None, :],
        np.where(right_ok[:, None], pxs[:, None] + right_off[None, :], fallback_x[None, :]),
    )
    bg_right_x = np.where(
        right_ok[:, None],
        pxs[:, None] + right_off[None, :],
        np.where(left_ok[:, None], pxs[:, None] + left_off[None, :], fallback_x[None, :]),
    )
    bg_x = np.concatenate([bg_left_x, bg_right_x], axis=1)
    bg = frame[pys[:, None], bg_x].astype(np.float32)

    if is_bgr:
        r, g, b = band[:, :, 2], band[:, :, 1], band[:, :, 0]
        bg_r, bg_g, bg_b = bg[:, :, 2], bg[:, :, 1], bg[:, :, 0]
    else:
        r, g, b = band[:, :, 0], band[:, :, 1], band[:, :, 2]
        bg_r, bg_g, bg_b = bg[:, :, 0], bg[:, :, 1], bg[:, :, 2]

    bg_l = np.median((bg_r + bg_g + bg_b) * (1.0 / 3.0), axis=1)[:, None]
    bg_y = np.median(0.5 * (bg_r + bg_g) - bg_b, axis=1)[:, None]
    b_l = (r + g + b) * (1.0 / 3.0)
    b_y = 0.5 * (r + g) - b

    yellow_ratio = 0.0
    white_ratio = 0.0
    solid_duty = 0.0
    transitions = 0
    row_6 = (pxs >= 6) & (pxs < w - 6)
    has_row_6 = bool(np.any(row_6))
    band_w = band.shape[1]

    if compute_color:
        rb = r - b
        gb = g - b
        rg = r - g
        is_y = (
            (b_l >= 72.0)
            & (b_l > bg_l - 28.0)
            & ((b_y - bg_y) > 10.0)
            & (rb > 13.0)
            & (rb >= 0.135 * np.maximum(1.0, r))
            & (gb > 5.5)
            & (rg < 54.0)
            & (r >= g * 0.92)
            & band_valid
        )
        y_hits = np.any(is_y[:, :-1] & is_y[:, 1:], axis=1)
        yellow_ratio = float(np.count_nonzero(y_hits) / max(1, n_rows))

        if has_row_6:
            c0_w = max(0, half_w - 16)
            c1_w = min(band_w, half_w + 17)
            if c1_w - c0_w >= 2:
                b_l_w = b_l[row_6, c0_w:c1_w]
                r_w = r[row_6, c0_w:c1_w]
                g_w = g[row_6, c0_w:c1_w]
                b_w = b[row_6, c0_w:c1_w]
                bv_w = band_valid[row_6, c0_w:c1_w]
                is_w = (
                    (b_l_w > bg_l[row_6] + 22.0)
                    & (np.abs(r_w - b_w) < 12.0)
                    & (np.abs(r_w - g_w) < 10.0)
                    & bv_w
                )
                w_hits = np.any(is_w[:, :-1] & is_w[:, 1:], axis=1)
                white_ratio = float(w_hits.mean())

    if compute_solid and has_row_6:
        c0_s = max(0, half_w - 14)
        c1_s = min(band_w, half_w + 15)
        if c1_s - c0_s >= 2:
            b_l_s = b_l[row_6, c0_s:c1_s]
            b_y_s = b_y[row_6, c0_s:c1_s]
            r_s = r[row_6, c0_s:c1_s]
            b_s = b[row_6, c0_s:c1_s]
            bv_s = band_valid[row_6, c0_s:c1_s]
            is_p = (
                ((b_l_s - bg_l[row_6]) > 16.0)
                | (((b_y_s - bg_y[row_6]) > 12.0) & ((r_s - b_s) > 14.0))
            ) & bv_s
            p_hits = np.any(is_p[:, :-1] & is_p[:, 1:], axis=1)
            solid_duty = float(p_hits.mean())
            if len(p_hits) >= 2:
                transitions = int(np.count_nonzero(p_hits[1:] != p_hits[:-1]))

    return yellow_ratio, white_ratio, solid_duty, transitions


def _score_lane_yellowness(
    frame: np.ndarray,
    pts: list[tuple[float, float]],
    is_bgr: bool = False,
    half_w: int = 24,
    hood_cutoff_ratio: float = 0.96,
) -> float:
    """Compare paint band against flanking local asphalt on the same row (immune to WB shifts)."""
    y_ratio, _, _, _ = _evaluate_lane_appearance(
        frame,
        pts,
        is_bgr=is_bgr,
        half_w=half_w,
        hood_cutoff_ratio=hood_cutoff_ratio,
        compute_color=True,
        compute_solid=False,
    )
    return y_ratio


def _score_lane_solidness(
    frame: np.ndarray,
    pts: list[tuple[float, float]],
    is_bgr: bool = True,
    hood_cutoff_ratio: float = 0.96,
) -> tuple[float, int]:
    """Return (paint_duty_ratio, transition_count) along a densely sampled polyline."""
    _, _, solid_duty, transitions = _evaluate_lane_appearance(
        frame,
        pts,
        is_bgr=is_bgr,
        half_w=24,
        hood_cutoff_ratio=hood_cutoff_ratio,
        compute_color=False,
        compute_solid=True,
    )
    return solid_duty, transitions


def _score_lane_whiteness(
    frame: np.ndarray,
    pts: list[tuple[float, float]],
    is_bgr: bool = True,
    hood_cutoff_ratio: float = 0.96,
) -> float:
    """Return fraction of sampled rows containing neutral bright white paint."""
    _, white_ratio, _, _ = _evaluate_lane_appearance(
        frame,
        pts,
        is_bgr=is_bgr,
        half_w=24,
        hood_cutoff_ratio=hood_cutoff_ratio,
        compute_color=True,
        compute_solid=False,
    )
    return white_ratio


def _is_yellow_rgb(r: int, g: int, b: int) -> bool:
    if (r - b) < 18 or (g - b) < 10:
        return False
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h_deg = h * 360.0
    return 12.0 <= h_deg <= 58.0 and s >= 0.16 and v >= 0.28


class LaneCurveFitter:
    """
    Extracts clean lane markings via connected-component filtering + vanishing-point
    consistency, then fits a single rigid parallel road spine (c1, c2) with damped
    lane_width & ego_offset so lanes NEVER cross or collapse.
    """

    NUM_SCANLINES = 26
    DEFAULT_LANE_WIDTH_M = 3.50
    LEFT_CENTER_SLOTS = (LaneSlot.EGO_LEFT, LaneSlot.ADJ_LEFT)

    def __init__(self) -> None:
        self._c1: float = 0.0
        self._c2: float = 0.0
        self._lane_width: float = self.DEFAULT_LANE_WIDTH_M
        self._ego_offset: float = 0.0
        self._slots: dict[LaneSlot, _SlotMeta] = {}
        self._slot_yellow_ema: dict[LaneSlot, float] = {}
        self._slot_is_yellow: dict[LaneSlot, bool] = {}
        self._slot_yellow_on_streak: dict[LaneSlot, int] = {}
        self._slot_yellow_off_streak: dict[LaneSlot, int] = {}
        self._slot_solid_ema: dict[LaneSlot, float] = {}
        self._slot_is_solid: dict[LaneSlot, bool] = {}
        self._ego_lane_change: str = "NONE"
        self._lane_change_hold_s: float = 0.0
        self._last_shift_cooldown_s: float = 0.0
        self._has_fix: bool = False
        self.road_map = DynamicRoadMap()
        self._road_state = RoadState()

    @property
    def ego_lane_change(self) -> str:
        return self._ego_lane_change

    @property
    def road_state(self) -> RoadState:
        return self._road_state

    def reset(self) -> None:
        self._c1 = 0.0
        self._c2 = 0.0
        self._lane_width = self.DEFAULT_LANE_WIDTH_M
        self._ego_offset = 0.0
        self._slots.clear()
        self._slot_yellow_ema.clear()
        self._slot_is_yellow.clear()
        self._slot_yellow_on_streak.clear()
        self._slot_yellow_off_streak.clear()
        self._slot_solid_ema.clear()
        self._slot_is_solid.clear()
        self._ego_lane_change = "NONE"
        self._lane_change_hold_s = 0.0
        self._last_shift_cooldown_s = 0.0
        self._has_fix = False
        self.road_map.reset()
        self._road_state = RoadState()

    def update(
        self,
        ll_mask: np.ndarray,
        da_mask: np.ndarray,
        frame_rgb: np.ndarray,
        projector: CameraProjector,
        dt_s: float = 0.05,
    ) -> tuple[list[LaneCurve], list[tuple[float, float]]]:
        lanes, poly, _, _, _ = self.update_with_meta(
            ll_mask=ll_mask,
            da_mask=da_mask,
            frame_rgb=frame_rgb,
            projector=projector,
            dt_s=dt_s,
        )
        return lanes, poly

    def update_with_meta(
        self,
        ll_mask: np.ndarray,
        da_mask: np.ndarray,
        frame_rgb: np.ndarray,
        projector: CameraProjector,
        dt_s: float = 0.05,
    ) -> tuple[
        list[LaneCurve],
        list[tuple[float, float]],
        float | None,
        tuple[float, float] | None,
        tuple[float, float] | None,
    ]:
        h, w = ll_mask.shape[:2]
        y_start = min(0.86, max(0.25, projector.config.horizon_ratio + 0.03))
        y_end = max(y_start + 0.05, min(0.96, projector.config.hood_cutoff_ratio - 0.015))
        y_top_px = int(y_start * h)
        y_bot_px = int(y_end * h)

        # Stage A: Connected-component filtering on lane mask
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        roi_mask[y_top_px:y_bot_px, :] = ll_mask[y_top_px:y_bot_px, :].astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_mask, connectivity=8)

        stop_line_v: float | None = None
        vanish_u = 0.5 + projector.config.horizontal_offset
        horizon_v = projector.config.horizon_ratio

        # Each valid component: (img_line (a, b), ground_pts [(x, z, is_yel, scan_idx)])
        valid_instances: list[tuple[tuple[float, float], list[tuple[float, float, bool, int]]]] = []
        ys = np.linspace(y_top_px, max(y_top_px + 2, y_bot_px - 1), self.NUM_SCANLINES, dtype=np.int32)

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

            # Check for horizontal stop-line / crosswalk bar
            if bw >= 70 and bh <= 24 and (bw / max(1, bh)) >= 4.0:
                cx_norm = (bx + bw * 0.5) / float(w)
                cy_norm = (by + bh * 0.5) / float(h)
                if 0.25 <= cx_norm <= 0.75 and cy_norm >= horizon_v + 0.08:
                    stop_line_v = cy_norm if stop_line_v is None else max(stop_line_v, cy_norm)
                continue

            if area < 12 or bh < 4:
                continue
            if (bw / max(1, bh)) > 3.8:
                continue

            comp_mask = labels == lbl
            uv_pts: list[tuple[float, float]] = []
            g_pts: list[tuple[float, float, bool, int]] = []
            row_step = max(1, bh // 12)
            for y in range(by, by + bh, row_step):
                cols = np.where(comp_mask[y])[0]
                if len(cols) < 2 or len(cols) > 45:
                    continue
                u_px = float(cols.mean())
                u_n = u_px / float(w)
                v_n = float(y) / float(h)
                uv_pts.append((u_n, v_n))
                pt = projector.image_to_ground(u_n, v_n)
                if pt is not None and pt[1] <= 60.0:
                    rgb = frame_rgb[int(y), min(w - 1, max(0, int(round(u_px))))]
                    s_idx = int((y - y_top_px) * self.NUM_SCANLINES / max(1, y_bot_px - y_top_px))
                    g_pts.append((pt[0], pt[1], _is_yellow_rgb(int(rgb[0]), int(rgb[1]), int(rgb[2])), s_idx))

            if len(uv_pts) < 2 or len(g_pts) < 2:
                continue

            # Fit image-space line u = a + b*v (when enough vertical span) and verify vanishing-region consistency
            vs = np.array([p[1] for p in uv_pts], dtype=np.float64)
            us = np.array([p[0] for p in uv_pts], dtype=np.float64)
            if vs.std() >= 0.012:
                b_slope, a_inter = np.polyfit(vs, us, 1)
                u_at_horizon = float(a_inter + b_slope * horizon_v)
                if abs(u_at_horizon - vanish_u) > 0.32:
                    continue
                img_line = (float(a_inter), float(b_slope))
            else:
                # Short distant dash: check lateral proximity to vanishing region
                if abs(float(us.mean()) - vanish_u) > 0.35:
                    continue
                img_line = None

            valid_instances.append((img_line, g_pts))

        # Stage B: Assign valid instances to slots and merge dashes belonging to the same slot
        slot_data: dict[LaneSlot, list[tuple[float, float, bool, int]]] = {s: [] for s in LaneSlot}
        slot_uv: dict[LaneSlot, list[tuple[float, float]]] = {s: [] for s in LaneSlot}

        for img_line, g_pts in valid_instances:
            xs = np.array([p[0] for p in g_pts], dtype=np.float64)
            med_x = float(np.median(xs))
            if -2.7 <= med_x < -0.35:
                slot = LaneSlot.EGO_LEFT
            elif 0.35 <= med_x <= 2.7:
                slot = LaneSlot.EGO_RIGHT
            elif -6.5 <= med_x < -2.7:
                slot = LaneSlot.ADJ_LEFT
            elif 2.7 < med_x <= 6.5:
                slot = LaneSlot.ADJ_RIGHT
            else:
                continue

            slot_data[slot].extend(g_pts)
            for x_m, z_m, _, _ in g_pts:
                uv = projector.ground_to_image(x_m, z_m)
                if uv is not None:
                    slot_uv[slot].append(uv)

        slot_lines: dict[LaneSlot, tuple[float, float]] = {}
        for slot in (LaneSlot.EGO_LEFT, LaneSlot.EGO_RIGHT):
            pts_uv = slot_uv[slot]
            if len(pts_uv) >= 4:
                vs = np.array([p[1] for p in pts_uv], dtype=np.float64)
                us = np.array([p[0] for p in pts_uv], dtype=np.float64)
                if vs.std() >= 0.02:
                    b_s, a_i = np.polyfit(vs, us, 1)
                    slot_lines[slot] = (float(a_i), float(b_s))

        # Compute observed ego lane width & offset
        ego_l_pts = slot_data[LaneSlot.EGO_LEFT]
        ego_r_pts = slot_data[LaneSlot.EGO_RIGHT]

        obs_left_x = float(np.median([p[0] for p in ego_l_pts])) if ego_l_pts else None
        obs_right_x = float(np.median([p[0] for p in ego_r_pts])) if ego_r_pts else None

        if obs_left_x is not None and obs_right_x is not None:
            raw_width = obs_right_x - obs_left_x
            if 2.4 <= raw_width <= 4.8:
                clamped_w = max(3.0, min(4.1, raw_width))
                w_alpha = 0.25 if not self._has_fix else 0.06
                self._lane_width = (1.0 - w_alpha) * self._lane_width + w_alpha * clamped_w
            obs_offset = 0.5 * (obs_left_x + obs_right_x)
        elif obs_left_x is not None:
            obs_offset = obs_left_x + 0.5 * self._lane_width
        elif obs_right_x is not None:
            obs_offset = obs_right_x - 0.5 * self._lane_width
        else:
            obs_offset = self._ego_offset * 0.96

        obs_offset = max(-2.2, min(2.2, obs_offset))

        # Detect ego lane-change & shift yellow/solid slot states when crossing a lane line
        self._lane_change_hold_s = max(0.0, self._lane_change_hold_s - dt_s)
        self._last_shift_cooldown_s = max(0.0, self._last_shift_cooldown_s - dt_s)
        if self._lane_change_hold_s <= 0.0:
            self._ego_lane_change = "NONE"

        if self._has_fix and self._last_shift_cooldown_s <= 0.0:
            jump = obs_offset - self._ego_offset
            # Note: drifting LEFT makes lane center move RIGHT (+ego_offset), so crossing left causes a negative jump
            if jump < -0.55 * self._lane_width or (
                self._ego_offset > 0.45 * self._lane_width and obs_offset < 0.15 * self._lane_width
            ):
                # Crossed left boundary: old ADJ_LEFT becomes new EGO_LEFT
                self._transfer_slot_state(LaneSlot.ADJ_LEFT, LaneSlot.EGO_LEFT)
                self._clear_yellow_state(LaneSlot.ADJ_LEFT)
                self._ego_lane_change = "LEFT"
                self._lane_change_hold_s = 1.6
                self._last_shift_cooldown_s = 1.2
            elif jump > 0.55 * self._lane_width or (
                self._ego_offset < -0.45 * self._lane_width and obs_offset > -0.15 * self._lane_width
            ):
                # Crossed right boundary: old EGO_LEFT becomes new ADJ_LEFT
                self._transfer_slot_state(LaneSlot.EGO_LEFT, LaneSlot.ADJ_LEFT)
                self._clear_yellow_state(LaneSlot.EGO_LEFT)
                self._ego_lane_change = "RIGHT"
                self._lane_change_hold_s = 1.6
                self._last_shift_cooldown_s = 1.2

        off_alpha = 0.35 if not self._has_fix else 0.18
        self._ego_offset = (1.0 - off_alpha) * self._ego_offset + off_alpha * obs_offset
        if self._lane_change_hold_s <= 0.0 and abs(self._ego_offset) > 0.34 * self._lane_width:
            self._ego_lane_change = "LEFT" if self._ego_offset > 0.0 else "RIGHT"

        # Rigid slot base positions (guarantees zero crossing!)
        base_c0: dict[LaneSlot, float] = {
            LaneSlot.EGO_LEFT: self._ego_offset - 0.5 * self._lane_width,
            LaneSlot.EGO_RIGHT: self._ego_offset + 0.5 * self._lane_width,
            LaneSlot.ADJ_LEFT: self._ego_offset - 1.5 * self._lane_width,
            LaneSlot.ADJ_RIGHT: self._ego_offset + 1.5 * self._lane_width,
        }

        # Solve ONE shared road spine (c1, c2) across valid near/mid-field lane points (z <= 42m)
        all_z: list[float] = []
        all_dx: list[float] = []
        all_w: list[float] = []
        for slot, pts in slot_data.items():
            if not pts:
                continue
            c0_s = base_c0[slot]
            for x_m, z_m, _, _ in pts:
                if z_m > 42.0:
                    continue
                all_z.append(z_m)
                all_dx.append(x_m - c0_s)
                all_w.append(1.0 / (1.0 + 0.015 * z_m * z_m))

        if len(all_z) >= 5:
            z_arr = np.array(all_z, dtype=np.float64)
            dx_arr = np.array(all_dx, dtype=np.float64)
            w_arr = np.array(all_w, dtype=np.float64)
            design = np.stack([z_arr, z_arr * z_arr], axis=1)
            wd = design * w_arr[:, None]
            ata = design.T @ wd
            ata[0, 0] += 80.0
            ata[1, 1] += 8.0e5  # Properly scaled to z^4 (~10^6) to prevent exaggerated curves
            atb = wd.T @ dx_arr
            try:
                c1_fit, c2_fit = np.linalg.solve(ata, atb)
                c1_fit = max(-0.14, min(0.14, float(c1_fit)))
                c2_fit = max(-0.0018, min(0.0018, float(c2_fit)))
                spine_alpha = 0.28 if not self._has_fix else 0.14
                self._c1 = (1.0 - spine_alpha) * self._c1 + spine_alpha * c1_fit
                self._c2 = (1.0 - spine_alpha) * self._c2 + spine_alpha * c2_fit
                self._has_fix = True
            except np.linalg.LinAlgError:
                pass

        # Update slot metadata (style, color, coasting)
        for slot in list(self._slots.keys()):
            if not slot_data[slot]:
                meta = self._slots[slot]
                meta.age_s += dt_s
                meta.confidence *= max(0.0, 1.0 - dt_s * 1.2)
                if meta.age_s > 0.9 or meta.confidence < 0.12:
                    del self._slots[slot]

        for slot, pts in slot_data.items():
            if not pts:
                continue
            unique_lines = len({p[3] for p in pts})
            duty = unique_lines / float(self.NUM_SCANLINES)
            style = LaneStyle.SOLID if duty > 0.55 else LaneStyle.DASHED
            yellow_votes = sum(1 for p in pts if p[2])
            color = LaneColor.YELLOW if yellow_votes >= max(2, int(0.35 * len(pts))) else LaneColor.WHITE
            conf = min(1.0, len(pts) / 12.0)
            if slot in self._slots:
                meta = self._slots[slot]
                meta.confidence = 0.65 * meta.confidence + 0.35 * conf
                meta.style = style
                meta.color = color
                meta.age_s = 0.0
            else:
                self._slots[slot] = _SlotMeta(confidence=conf, style=style, color=color, age_s=0.0)

        # Build parallel LaneCurves
        curves: list[LaneCurve] = []
        z_samples = [3.0, 6.0, 10.0, 16.0, 24.0, 34.0, 46.0, 60.0]
        for slot in (LaneSlot.ADJ_LEFT, LaneSlot.EGO_LEFT, LaneSlot.EGO_RIGHT, LaneSlot.ADJ_RIGHT):
            meta = self._slots.get(slot)
            if meta is None:
                continue
            c0 = base_c0[slot]
            img_pts: list[tuple[float, float]] = []
            for z in z_samples:
                x = c0 + self._c1 * z + self._c2 * z * z
                uv = projector.ground_to_image(x, z)
                if uv is not None and -0.2 <= uv[0] <= 1.2 and 0.0 <= uv[1] <= 1.05:
                    img_pts.append(uv)
            curves.append(
                LaneCurve(
                    slot=slot,
                    c0=c0,
                    c1=self._c1,
                    c2=self._c2,
                    confidence=meta.confidence,
                    style=meta.style,
                    color=meta.color,
                    image_points=img_pts,
                )
            )

        drivable_poly = self._extract_drivable_polygon(
            da_mask, projector.config.horizon_ratio, projector.config.hood_cutoff_ratio
        )
        return (
            curves,
            drivable_poly,
            stop_line_v,
            slot_lines.get(LaneSlot.EGO_LEFT),
            slot_lines.get(LaneSlot.EGO_RIGHT),
        )

    def update_from_ufld(
        self,
        ufld_lanes: dict[LaneSlot, list[tuple[float, float]]],
        frame: np.ndarray,
        projector: CameraProjector,
        dt_s: float = 0.05,
        is_bgr: bool = True,
        hood_cutoff_ratio: float | None = None,
        is_hold: bool = False,
        in_intersection: bool = False,
    ) -> tuple[
        list[LaneCurve],
        tuple[float, float] | None,
        tuple[float, float] | None,
    ]:
        """Consume UFLD 4-instance (u_norm, v_norm) curves and fit rigid parallel 3D road spine."""
        h, w = frame.shape[:2]
        slot_data: dict[LaneSlot, list[tuple[float, float, int]]] = {s: [] for s in LaneSlot}
        slot_lines: dict[LaneSlot, tuple[float, float]] = {}

        for slot, pts in ufld_lanes.items():
            if len(pts) < 3:
                continue
            uv_valid: list[tuple[float, float]] = []
            for idx, (u_n, v_n) in enumerate(pts):
                pt = projector.image_to_ground(u_n, v_n)
                if pt is None or pt[1] > 65.0:
                    continue
                slot_data[slot].append((pt[0], pt[1], idx))
                uv_valid.append((u_n, v_n))

            if len(uv_valid) >= 4:
                vs = np.array([p[1] for p in uv_valid], dtype=np.float64)
                us = np.array([p[0] for p in uv_valid], dtype=np.float64)
                if vs.std() >= 0.015:
                    b_s, a_i = np.polyfit(vs, us, 1)
                    slot_lines[slot] = (float(a_i), float(b_s))

        ego_l_pts = slot_data[LaneSlot.EGO_LEFT]
        ego_r_pts = slot_data[LaneSlot.EGO_RIGHT]
        obs_left_x = float(np.median([p[0] for p in ego_l_pts])) if ego_l_pts else None
        obs_right_x = float(np.median([p[0] for p in ego_r_pts])) if ego_r_pts else None

        if obs_left_x is not None and obs_right_x is not None:
            raw_width = obs_right_x - obs_left_x
            if 2.4 <= raw_width <= 4.8:
                clamped_w = max(3.0, min(4.1, raw_width))
                w_alpha = 0.25 if not self._has_fix else 0.06
                self._lane_width = (1.0 - w_alpha) * self._lane_width + w_alpha * clamped_w
            obs_offset = 0.5 * (obs_left_x + obs_right_x)
        elif obs_left_x is not None:
            obs_offset = obs_left_x + 0.5 * self._lane_width
        elif obs_right_x is not None:
            obs_offset = obs_right_x - 0.5 * self._lane_width
        else:
            obs_offset = self._ego_offset * 0.96

        obs_offset = max(-2.2, min(2.2, obs_offset))

        # Detect ego lane-change & shift yellow/solid slot states when crossing a lane line
        self._lane_change_hold_s = max(0.0, self._lane_change_hold_s - dt_s)
        self._last_shift_cooldown_s = max(0.0, self._last_shift_cooldown_s - dt_s)
        if self._lane_change_hold_s <= 0.0:
            self._ego_lane_change = "NONE"

        if self._has_fix and self._last_shift_cooldown_s <= 0.0:
            jump = obs_offset - self._ego_offset
            # Note: drifting LEFT makes lane center move RIGHT (+ego_offset), so crossing left causes a negative jump
            if jump < -0.55 * self._lane_width or (
                self._ego_offset > 0.45 * self._lane_width and obs_offset < 0.15 * self._lane_width
            ):
                # Crossed left boundary: old ADJ_LEFT becomes new EGO_LEFT
                self._transfer_slot_state(LaneSlot.ADJ_LEFT, LaneSlot.EGO_LEFT)
                self._clear_yellow_state(LaneSlot.ADJ_LEFT)
                self._ego_lane_change = "LEFT"
                self._lane_change_hold_s = 1.6
                self._last_shift_cooldown_s = 1.2
            elif jump > 0.55 * self._lane_width or (
                self._ego_offset < -0.45 * self._lane_width and obs_offset > -0.15 * self._lane_width
            ):
                # Crossed right boundary: old EGO_LEFT becomes new ADJ_LEFT
                self._transfer_slot_state(LaneSlot.EGO_LEFT, LaneSlot.ADJ_LEFT)
                self._clear_yellow_state(LaneSlot.EGO_LEFT)
                self._ego_lane_change = "RIGHT"
                self._lane_change_hold_s = 1.6
                self._last_shift_cooldown_s = 1.2

        off_alpha = 0.35 if not self._has_fix else 0.18
        self._ego_offset = (1.0 - off_alpha) * self._ego_offset + off_alpha * obs_offset
        if self._lane_change_hold_s <= 0.0 and abs(self._ego_offset) > 0.34 * self._lane_width:
            self._ego_lane_change = "LEFT" if self._ego_offset > 0.0 else "RIGHT"

        base_c0: dict[LaneSlot, float] = {
            LaneSlot.EGO_LEFT: self._ego_offset - 0.5 * self._lane_width,
            LaneSlot.EGO_RIGHT: self._ego_offset + 0.5 * self._lane_width,
            LaneSlot.ADJ_LEFT: self._ego_offset - 1.5 * self._lane_width,
            LaneSlot.ADJ_RIGHT: self._ego_offset + 1.5 * self._lane_width,
        }

        all_z, all_dx, all_w = [], [], []
        for slot, pts in slot_data.items():
            if not pts:
                continue
            c0_s = base_c0[slot]
            for x_m, z_m, _ in pts:
                if z_m > 42.0:
                    continue
                all_z.append(z_m)
                all_dx.append(x_m - c0_s)
                all_w.append(1.0 / (1.0 + 0.015 * z_m * z_m))

        if len(all_z) >= 5:
            z_arr = np.array(all_z, dtype=np.float64)
            dx_arr = np.array(all_dx, dtype=np.float64)
            w_arr = np.array(all_w, dtype=np.float64)
            design = np.stack([z_arr, z_arr * z_arr], axis=1)
            wd = design * w_arr[:, None]
            ata = design.T @ wd
            ata[0, 0] += 80.0
            ata[1, 1] += 8.0e5
            atb = wd.T @ dx_arr
            try:
                c1_fit, c2_fit = np.linalg.solve(ata, atb)
                c1_fit = max(-0.14, min(0.14, float(c1_fit)))
                c2_fit = max(-0.0018, min(0.0018, float(c2_fit)))
                spine_alpha = 0.28 if not self._has_fix else 0.14
                self._c1 = (1.0 - spine_alpha) * self._c1 + spine_alpha * c1_fit
                self._c2 = (1.0 - spine_alpha) * self._c2 + spine_alpha * c2_fit
                self._has_fix = True
            except np.linalg.LinAlgError:
                pass

        # Feed per-slot observations into unbounded DynamicRoadMap
        eff_hood = (
            hood_cutoff_ratio
            if hood_cutoff_ratio is not None
            else projector.config.hood_cutoff_ratio
        )
        obs_by_slot: dict[
            LaneSlot,
            tuple[
                float | None,
                float | None,
                float | None,
                list[tuple[float, float]],
                float | None,
                tuple[float, float] | None,
            ],
        ] = {}
        for slot in (LaneSlot.ADJ_LEFT, LaneSlot.EGO_LEFT, LaneSlot.EGO_RIGHT, LaneSlot.ADJ_RIGHT):
            pts = slot_data[slot]
            med_x = float(np.median([p[0] for p in pts])) if pts else None
            raw_uv = ufld_lanes.get(slot, [])

            y_ratio: float | None = None
            white_ratio: float | None = None
            solid_duty: float | None = None
            want_color = slot in self.LEFT_CENTER_SLOTS
            if len(raw_uv) >= 3:
                y_eval, w_eval, duty, transitions = _evaluate_lane_appearance(
                    frame,
                    raw_uv,
                    is_bgr=is_bgr,
                    half_w=24,
                    hood_cutoff_ratio=eff_hood,
                    compute_color=want_color,
                    compute_solid=True,
                )
                if want_color:
                    y_ratio = y_eval
                    white_ratio = w_eval
                solid_duty = duty - 0.10 if transitions >= 4 else duty
            elif want_color and self._has_fix and (
                (slot == LaneSlot.ADJ_LEFT and not self._slot_is_yellow.get(LaneSlot.EGO_LEFT, False))
                or (slot == LaneSlot.EGO_LEFT and not self._slot_is_yellow.get(LaneSlot.ADJ_LEFT, False))
            ):
                proj_uv: list[tuple[float, float]] = []
                c0_slot = base_c0[slot]
                v_min = projector.config.horizon_ratio + 0.02
                v_max = eff_hood - 0.015
                u_max = 0.52 if slot == LaneSlot.ADJ_LEFT else 0.62
                for z in np.linspace(5.0, 30.0, 14):
                    x_m = c0_slot + self._c1 * float(z) + self._c2 * float(z) * float(z)
                    uv = projector.ground_to_image(x_m, float(z))
                    if uv is not None and 0.02 <= uv[0] <= u_max and v_min <= uv[1] <= v_max:
                        proj_uv.append(uv)
                if len(proj_uv) >= 4:
                    fb_score = _score_lane_yellowness(
                        frame,
                        proj_uv,
                        is_bgr=is_bgr,
                        half_w=28,
                        hood_cutoff_ratio=eff_hood,
                    )
                    if fb_score >= 0.24:
                        y_ratio = fb_score

            merge_deltas: tuple[float, float] | None = None
            if slot in (LaneSlot.ADJ_LEFT, LaneSlot.ADJ_RIGHT) and len(pts) >= 4:
                near_pts = [(p[0], p[1]) for p in pts if p[1] <= 38.0]
                if len(near_pts) >= 4:
                    zs_m = np.array([p[1] for p in near_pts], dtype=np.float64)
                    if float(zs_m.max() - zs_m.min()) >= 7.0:
                        xs_m = np.array([p[0] for p in near_pts], dtype=np.float64)
                        x_lin = xs_m - self._c2 * zs_m * zs_m
                        des = np.stack([np.ones_like(zs_m), zs_m], axis=1)
                        ata_m = des.T @ des
                        ata_m[1, 1] += 20.0
                        atb_m = des.T @ x_lin
                        try:
                            obs_c0, obs_c1 = np.linalg.solve(ata_m, atb_m)
                            dc1 = float(obs_c1) - self._c1
                            if abs(dc1) >= 0.032:
                                dc1 = max(-0.15, min(0.15, dc1))
                                dc0 = max(-1.6, min(1.6, float(obs_c0) - base_c0[slot]))
                                merge_deltas = (dc0, dc1)
                            else:
                                merge_deltas = (0.0, 0.0)
                        except np.linalg.LinAlgError:
                            pass

            obs_by_slot[slot] = (med_x, y_ratio, solid_duty, raw_uv, white_ratio, merge_deltas)

        curves, road_state = self.road_map.update(
            obs_by_slot=obs_by_slot,
            lane_width=self._lane_width,
            c1=self._c1,
            c2=self._c2,
            projector=projector,
            dt_s=dt_s,
            is_hold=is_hold,
            in_intersection=in_intersection,
        )
        self._ego_lane_change = self.road_map.ego_lane_change
        self._road_state = road_state
        for s in self.LEFT_CENTER_SLOTS:
            c_match = next((c for c in curves if c.slot == s), None)
            self._slot_is_yellow[s] = bool(c_match is not None and c_match.color == LaneColor.YELLOW)

        return curves, slot_lines.get(LaneSlot.EGO_LEFT), slot_lines.get(LaneSlot.EGO_RIGHT)

    def _transfer_slot_state(self, src: LaneSlot, dst: LaneSlot) -> None:
        if src in self._slot_yellow_ema:
            self._slot_yellow_ema[dst] = self._slot_yellow_ema[src]
        if src in self._slot_is_yellow:
            self._slot_is_yellow[dst] = self._slot_is_yellow[src]
        if src in self._slot_yellow_on_streak:
            self._slot_yellow_on_streak[dst] = self._slot_yellow_on_streak[src]
        self._slot_yellow_off_streak[dst] = 0
        if src in self._slot_solid_ema:
            self._slot_solid_ema[dst] = self._slot_solid_ema[src]
        if src in self._slot_is_solid:
            self._slot_is_solid[dst] = self._slot_is_solid[src]

    def _clear_yellow_state(self, slot: LaneSlot) -> None:
        self._slot_yellow_ema[slot] = 0.0
        self._slot_is_yellow[slot] = False
        self._slot_yellow_on_streak[slot] = 0
        self._slot_yellow_off_streak[slot] = 0

    def _extract_drivable_polygon(
        self, da_mask: np.ndarray, horizon_ratio: float, hood_cutoff_ratio: float = 0.98
    ) -> list[tuple[float, float]]:
        h, w = da_mask.shape[:2]
        y_top = min(0.85, max(0.25, horizon_ratio + 0.05))
        y_bot = max(y_top + 0.04, min(0.96, hood_cutoff_ratio - 0.015))
        ys = np.linspace(int(y_top * h), int(y_bot * h), 6, dtype=np.int32)
        left_pts: list[tuple[float, float]] = []
        right_pts: list[tuple[float, float]] = []
        for y in ys:
            cols = np.where(da_mask[y])[0]
            if len(cols) < 12:
                continue
            v_norm = float(y) / float(h)
            left_pts.append((float(cols[0]) / float(w), v_norm))
            right_pts.append((float(cols[-1]) / float(w), v_norm))
        if len(left_pts) < 2:
            return []
        return left_pts + list(reversed(right_pts))
