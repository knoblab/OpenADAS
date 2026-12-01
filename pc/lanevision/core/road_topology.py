"""Dynamic, unbounded persistent road topology model (supports 1..N lanes fluidly)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import LaneColor, LaneCurve, LaneSlot, LaneStyle, RoadState


@dataclass
class _RoadBoundary:
    bid: int
    hits: int = 0
    confidence: float = 0.4
    age_s: float = 0.0
    yellow_ema: float = 0.0
    yellow_on_streak: int = 0
    yellow_off_streak: int = 0
    is_yellow: bool = False
    has_yellow_init: bool = False
    yellow_trust: float = 0.0
    white_confirm_streak: int = 0
    solid_ema: float = 0.5
    is_solid: bool = False
    has_solid_init: bool = False
    delta_c0: float = 0.0
    delta_c1: float = 0.0
    merge_streak: int = 0
    last_raw_uv: list[tuple[float, float]] = field(default_factory=list)


class DynamicRoadMap:
    """Maintains an unbounded road-frame map of boundaries b in Z with continuous ego_u."""

    Z_SAMPLES = (3.0, 6.0, 10.0, 16.0, 24.0, 34.0, 46.0, 60.0)

    def __init__(self) -> None:
        self._boundaries: dict[int, _RoadBoundary] = {}
        self._ego_u: float = 0.5
        self._has_fix: bool = False
        self._center_line_id: int | None = None
        self._ego_lane_change: str = "NONE"
        self._lane_change_hold_s: float = 0.0
        self._road_state: RoadState = RoadState()

    @property
    def ego_lane_change(self) -> str:
        return self._ego_lane_change

    @property
    def road_state(self) -> RoadState:
        return self._road_state

    def reset(self) -> None:
        self._boundaries.clear()
        self._ego_u = 0.5
        self._has_fix = False
        self._center_line_id = None
        self._ego_lane_change = "NONE"
        self._lane_change_hold_s = 0.0
        self._road_state = RoadState()

    def update(
        self,
        obs_by_slot: dict[LaneSlot, tuple],
        lane_width: float,
        c1: float,
        c2: float,
        projector: CameraProjector,
        dt_s: float,
        is_hold: bool = False,
        in_intersection: bool = False,
    ) -> tuple[list[LaneCurve], RoadState]:
        # 1. Continuous phase-unwrapping for ego_u in lane units
        x_l = obs_by_slot[LaneSlot.EGO_LEFT][0] if LaneSlot.EGO_LEFT in obs_by_slot else None
        x_r = obs_by_slot[LaneSlot.EGO_RIGHT][0] if LaneSlot.EGO_RIGHT in obs_by_slot else None
        if x_l is not None and x_r is not None:
            mid_x: float | None = 0.5 * (x_l + x_r)
        elif x_l is not None:
            mid_x = x_l + 0.5 * lane_width
        elif x_r is not None:
            mid_x = x_r - 0.5 * lane_width
        else:
            mid_x = None

        self._lane_change_hold_s = max(0.0, self._lane_change_hold_s - dt_s)
        if self._lane_change_hold_s <= 0.0:
            self._ego_lane_change = "NONE"

        if mid_x is not None:
            d = max(-0.85, min(0.85, mid_x / max(2.5, lane_width)))
            if not self._has_fix:
                self._ego_u = 0.5 - d
                self._has_fix = True
            else:
                prev_k = math.floor(self._ego_u)
                best_m = prev_k
                best_u = (prev_k + 0.5) - d
                best_dist = abs(best_u - self._ego_u)
                for m in (prev_k - 1, prev_k + 1):
                    cand_u = (m + 0.5) - d
                    cand_dist = abs(cand_u - self._ego_u)
                    if cand_dist < best_dist:
                        best_m = m
                        best_u = cand_u
                        best_dist = cand_dist
                alpha = 0.45 if (best_m != prev_k or best_dist > 0.14) else 0.26
                self._ego_u = (1.0 - alpha) * self._ego_u + alpha * best_u
                new_k = math.floor(self._ego_u)
                if new_k < prev_k:
                    self._ego_lane_change = "LEFT"
                    self._lane_change_hold_s = 1.6
                elif new_k > prev_k:
                    self._ego_lane_change = "RIGHT"
                    self._lane_change_hold_s = 1.6

        if self._lane_change_hold_s <= 0.0:
            frac = self._ego_u - math.floor(self._ego_u)
            if frac < 0.16:
                self._ego_lane_change = "LEFT"
            elif frac > 0.84:
                self._ego_lane_change = "RIGHT"

        # 2. Map UFLD relative slots to persistent integer boundary IDs
        k = math.floor(self._ego_u)
        slot_to_bid: dict[LaneSlot, int] = {
            LaneSlot.ADJ_LEFT: k - 1,
            LaneSlot.EGO_LEFT: k,
            LaneSlot.EGO_RIGHT: k + 1,
            LaneSlot.ADJ_RIGHT: k + 2,
        }

        observed_bids: set[int] = set()
        for slot, obs_tuple in obs_by_slot.items():
            med_x, y_ratio, solid_duty, raw_uv = obs_tuple[:4]
            white_ratio = obs_tuple[4] if len(obs_tuple) > 4 else None
            merge_deltas = obs_tuple[5] if len(obs_tuple) > 5 else None
            if med_x is None and y_ratio is None:
                continue
            bid = slot_to_bid[slot]
            observed_bids.add(bid)
            b = self._boundaries.get(bid)
            if b is None:
                b = _RoadBoundary(bid=bid)
                self._boundaries[bid] = b

            if med_x is not None:
                b.hits += 1
                conf = min(1.0, len(raw_uv) / 10.0) if raw_uv else 0.60
                b.confidence = 0.65 * b.confidence + 0.35 * conf
                b.last_raw_uv = list(raw_uv)
            else:
                b.hits = max(b.hits, 3)
                b.confidence = max(b.confidence, 0.60)
            b.age_s = 0.0

            if bid in (k - 1, k + 2):
                if merge_deltas is not None and abs(merge_deltas[1]) >= 0.032:
                    b.merge_streak += 1
                    b.delta_c0 = 0.72 * b.delta_c0 + 0.28 * merge_deltas[0]
                    b.delta_c1 = 0.72 * b.delta_c1 + 0.28 * merge_deltas[1]
                else:
                    b.merge_streak = max(0, b.merge_streak - 1)
                    b.delta_c0 *= 0.80
                    b.delta_c1 *= 0.80
                    if abs(b.delta_c1) < 0.008:
                        b.delta_c0 = 0.0
                        b.delta_c1 = 0.0
            else:
                b.delta_c0 = 0.0
                b.delta_c1 = 0.0
                b.merge_streak = 0

            if solid_duty is not None:
                if not b.has_solid_init:
                    b.solid_ema = solid_duty
                    b.is_solid = solid_duty >= 0.68
                    b.has_solid_init = True
                else:
                    b.solid_ema = 0.70 * b.solid_ema + 0.30 * solid_duty
                    if not b.is_solid and b.solid_ema >= 0.72:
                        b.is_solid = True
                    elif b.is_solid and b.solid_ema <= 0.54:
                        b.is_solid = False

            # Yellow center-line update (left-of-ego boundaries only: bid <= k)
            if y_ratio is not None and bid <= k:
                skip_yellow = False
                on_thresh = 0.24
                if self._center_line_id is not None and bid != self._center_line_id:
                    if bid < self._center_line_id:
                        skip_yellow = True
                    else:
                        cl_b = self._boundaries.get(self._center_line_id)
                        if cl_b is not None and cl_b.age_s <= 1.0:
                            on_thresh = 0.38

                if not skip_yellow:
                    if y_ratio >= on_thresh:
                        b.yellow_on_streak += 1
                        b.yellow_off_streak = 0
                        b.yellow_trust = min(1.0, b.yellow_trust + 0.14)
                        b.white_confirm_streak = 0
                    elif y_ratio <= 0.12:
                        b.yellow_off_streak += 1
                        b.yellow_on_streak = 0
                    else:
                        b.yellow_on_streak = 0
                        b.yellow_off_streak = 0

                    if not b.has_yellow_init:
                        b.yellow_ema = y_ratio
                        b.has_yellow_init = True
                    else:
                        y_alpha = 0.42 if y_ratio > b.yellow_ema else 0.14
                        b.yellow_ema = (1.0 - y_alpha) * b.yellow_ema + y_alpha * y_ratio

                    if not b.is_yellow and (
                        (b.yellow_on_streak >= 3 and b.yellow_ema >= 0.24)
                        or b.yellow_ema >= 0.34
                    ):
                        if self._center_line_id is not None and self._center_line_id in self._boundaries:
                            old_cl = self._boundaries[self._center_line_id]
                            old_cl.is_yellow = False
                            old_cl.yellow_on_streak = 0
                            old_cl.yellow_trust = 0.0
                        b.is_yellow = True
                        b.yellow_trust = max(b.yellow_trust, 0.55)
                        b.white_confirm_streak = 0
                        self._center_line_id = bid
                    elif b.is_yellow:
                        # NEVER flip yellow -> white on glare/occlusion alone; require verified bright neutral white paint
                        if (
                            med_x is not None
                            and y_ratio <= 0.04
                            and white_ratio is not None
                            and white_ratio >= 0.50
                        ):
                            b.white_confirm_streak += 1
                            b.yellow_trust = max(0.0, b.yellow_trust - 0.03)
                        else:
                            b.white_confirm_streak = max(0, b.white_confirm_streak - 1)

                        if (
                            b.white_confirm_streak >= 25
                            and b.yellow_trust <= 0.05
                            and b.yellow_ema <= 0.06
                        ):
                            b.is_yellow = False
                            if self._center_line_id == bid:
                                self._center_line_id = None

        # 3. Dynamic aging & pruning (paused on HOLD)
        for bid in list(self._boundaries.keys()):
            if bid in observed_bids:
                continue
            b = self._boundaries[bid]
            if not is_hold:
                b.age_s += dt_s
            in_fov = abs(bid - self._ego_u) <= 1.8
            if b.hits < 3:
                if b.age_s > 0.6:
                    del self._boundaries[bid]
                continue

            if in_fov:
                max_in_ttl = 15.0 if bid == self._center_line_id else 2.5
                b.confidence *= max(0.0, 1.0 - dt_s * (0.12 if bid == self._center_line_id else 0.65))
                if b.age_s > max_in_ttl:
                    del self._boundaries[bid]
                    if self._center_line_id == bid:
                        self._center_line_id = None
            else:
                max_out_ttl = 4.0 if in_intersection else (25.0 if bid == self._center_line_id else 18.0)
                b.confidence = max(0.50, b.confidence * max(0.0, 1.0 - dt_s * 0.03))
                if b.age_s > max_out_ttl:
                    del self._boundaries[bid]
                    if self._center_line_id == bid:
                        self._center_line_id = None

        # 4. Compute dynamic RoadState & emit sorted LaneCurves for entire road
        same_bids = [
            bid
            for bid in self._boundaries
            if self._center_line_id is None or bid >= self._center_line_id
        ]
        if same_bids:
            left_b = self._center_line_id if self._center_line_id is not None else min(same_bids)
            right_b = max(max(same_bids), k + 1)
            total_ego_lanes = max(1, right_b - left_b)
            ego_lane_index = max(1, min(total_ego_lanes, (k - left_b) + 1))
        else:
            total_ego_lanes = 0
            ego_lane_index = 0

        merge_alert = "NONE"
        curves: list[LaneCurve] = []
        for bid in sorted(self._boundaries.keys()):
            b = self._boundaries[bid]
            # Require >= 2 hits for far out-of-FOV boundaries so 1-frame noise never expands road
            if abs(bid - k) > 2 and b.hits < 2:
                continue
            c0 = (bid - self._ego_u) * lane_width
            c0_eff = c0 + b.delta_c0
            c1_eff = c1 + b.delta_c1
            z_max_m = 74.0
            is_merging = False

            if bid == k + 2 and abs(b.delta_c1) >= 0.025:
                c0_inner = (k + 1 - self._ego_u) * lane_width
                if b.delta_c1 < -0.025:
                    z_merge = (c0_eff - c0_inner) / (-b.delta_c1)
                    if 6.0 <= z_merge <= 65.0:
                        z_max_m = z_merge
                        is_merging = True
                        if b.merge_streak >= 3:
                            merge_alert = "MERGE_RIGHT"
                elif b.delta_c1 >= 0.04 and b.merge_streak >= 3:
                    merge_alert = "SPLIT_RIGHT"
            elif bid == k - 1 and abs(b.delta_c1) >= 0.025:
                c0_inner = (k - self._ego_u) * lane_width
                if b.delta_c1 > 0.025:
                    z_merge = (c0_inner - c0_eff) / b.delta_c1
                    if 6.0 <= z_merge <= 65.0:
                        z_max_m = z_merge
                        is_merging = True
                        if b.merge_streak >= 3:
                            merge_alert = "MERGE_LEFT"
                elif b.delta_c1 <= -0.04 and b.merge_streak >= 3:
                    merge_alert = "SPLIT_LEFT"

            if bid == k:
                slot = LaneSlot.EGO_LEFT
            elif bid == k + 1:
                slot = LaneSlot.EGO_RIGHT
            elif bid == k - 1:
                slot = LaneSlot.ADJ_LEFT
            elif bid == k + 2:
                slot = LaneSlot.ADJ_RIGHT
            else:
                slot = LaneSlot.ROAD_BOUNDARY

            is_cl = bid == self._center_line_id
            color = LaneColor.YELLOW if is_cl else LaneColor.WHITE
            style = LaneStyle.SOLID if (is_cl or b.is_solid) else LaneStyle.DASHED

            if b.age_s < 0.2 and len(b.last_raw_uv) >= 3 and not is_merging:
                img_pts = list(b.last_raw_uv)
            else:
                img_pts = []
                for z in self.Z_SAMPLES:
                    if z > z_max_m:
                        break
                    x = c0_eff + c1_eff * z + c2 * z * z
                    uv = projector.ground_to_image(x, z)
                    if uv is not None and -0.2 <= uv[0] <= 1.2 and 0.0 <= uv[1] <= 1.05:
                        img_pts.append(uv)

            curves.append(
                LaneCurve(
                    slot=slot,
                    c0=c0_eff,
                    c1=c1_eff,
                    c2=c2,
                    confidence=b.confidence,
                    style=style,
                    color=color,
                    image_points=img_pts,
                    boundary_id=bid,
                    z_max_m=z_max_m,
                    is_merging=is_merging,
                )
            )

        self._road_state = RoadState(
            ego_lane_index=ego_lane_index,
            total_ego_lanes=total_ego_lanes,
            ego_road_u=round(self._ego_u, 3),
            has_center_line=self._center_line_id is not None,
            merge_alert=merge_alert,
        )
        return curves, self._road_state
