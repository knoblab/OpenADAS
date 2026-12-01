"""Multi-cue intersection, stop-line & traffic-light state detector (< 0.5 ms CPU)."""

from __future__ import annotations

import cv2
import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import (
    IntersectionState,
    IntersectionType,
    TrackedVehicle,
    TrafficLightColor,
    TrafficLightDetection,
)


def detect_stop_line_v(
    frame_bgr: np.ndarray, horizon_ratio: float, hood_cutoff_ratio: float
) -> float | None:
    """Fast horizontal white-bar Top-Hat detector for stop lines & crosswalks."""
    h, w = frame_bgr.shape[:2]
    y0 = int(min(0.82, max(0.35, horizon_ratio + 0.12)) * h)
    y1 = int(min(0.92, max(0.45, hood_cutoff_ratio - 0.03)) * h)
    x0, x1 = int(0.28 * w), int(0.72 * w)
    if y1 <= y0 + 12 or x1 <= x0 + 40:
        return None

    gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    # Subtract vertical local mean so only sharp horizontal bright bars survive
    blur_v = cv2.blur(gray, (1, 15))
    diff = cv2.subtract(gray, blur_v)
    row_energy = (diff > 28).mean(axis=1)
    peak_idx = int(np.argmax(row_energy))
    if row_energy[peak_idx] >= 0.42:
        return (y0 + peak_idx) / float(h)
    return None


class IntersectionDetector:
    """Detects intersections using stop-lines, traffic lights, stop signs, cross-traffic & optional DA flare."""

    ENTER_FRAMES = 3
    EXIT_FRAMES = 6

    def __init__(self) -> None:
        self._active = False
        self._on_streak = 0
        self._off_streak = 0
        self._smooth_dist: float | None = None
        self._last_type = IntersectionType.NONE
        self._tl_cand_color = TrafficLightColor.NONE
        self._tl_color_streak = 0
        self._tl_confirmed_color = TrafficLightColor.NONE
        self._tl_hold_frames = 0

    def reset(self) -> None:
        self._active = False
        self._on_streak = 0
        self._off_streak = 0
        self._smooth_dist = None
        self._last_type = IntersectionType.NONE
        self._tl_cand_color = TrafficLightColor.NONE
        self._tl_color_streak = 0
        self._tl_confirmed_color = TrafficLightColor.NONE
        self._tl_hold_frames = 0

    def update(
        self,
        da_mask: np.ndarray | None,
        stop_line_v: float | None,
        traffic_lights: list[TrafficLightDetection],
        vehicles: list[TrackedVehicle],
        projector: CameraProjector,
        has_stop_sign: bool = False,
    ) -> IntersectionState:
        score = 0.0
        cand_type = IntersectionType.NONE
        cand_dist: float | None = None

        # 1. Optional drivable-area lateral flare (legacy TwinLiteNet path & unit tests)
        if da_mask is not None and da_mask.size > 0:
            h, w = da_mask.shape[:2]
            y0 = int(min(0.82, max(0.30, projector.config.horizon_ratio + 0.08)) * h)
            y1 = int(min(0.92, max(0.35, projector.config.hood_cutoff_ratio - 0.06)) * h)
            if y1 > y0 + 4:
                mid = da_mask[y0:y1, :]
                row_cov = mid.mean(axis=1)
                wide_rows = np.where(row_cov > 0.76)[0]
                left_flare = float(mid[:, : int(0.08 * w)].mean()) > 0.45
                right_flare = float(mid[:, int(0.92 * w) :].mean()) > 0.45
                if len(wide_rows) >= max(3, int(0.25 * (y1 - y0))) and (left_flare or right_flare):
                    score += 0.45
                    if left_flare and right_flare:
                        cand_type = IntersectionType.FOUR_WAY
                    elif left_flare:
                        cand_type = IntersectionType.LEFT_JUNCTION
                    else:
                        cand_type = IntersectionType.RIGHT_JUNCTION
                    flare_v = (y0 + float(wide_rows.mean())) / float(h)
                    pt = projector.image_to_ground(0.5, flare_v)
                    if pt is not None:
                        cand_dist = pt[1]

        # 2. Horizontal stop-line / crosswalk bar
        if stop_line_v is not None:
            score += 0.55
            if cand_type == IntersectionType.NONE:
                cand_type = IntersectionType.CROSSWALK
            pt = projector.image_to_ground(0.5, stop_line_v)
            if pt is not None:
                cand_dist = pt[1]

        # 3. Cross-traffic vehicle motion
        cross_cars = [
            v
            for v in vehicles
            if abs(v.vx_mps) > 2.2
            and v.box2d is not None
            and (v.box2d.width / max(0.01, v.box2d.height)) > 1.45
            and 6.0 <= v.z_m <= 45.0
        ]
        if cross_cars:
            score += 0.50
            if cand_type == IntersectionType.NONE:
                cand_type = IntersectionType.FOUR_WAY
            nearest_z = min(v.z_m for v in cross_cars)
            cand_dist = nearest_z if cand_dist is None else min(cand_dist, nearest_z)

        # 4. Traffic lights & stop signs (independent temporal smoothing for HUD)
        dom_tl_color = TrafficLightColor.NONE
        dom_tl_score = 0.0
        if traffic_lights:
            score += 0.45
            if cand_type == IntersectionType.NONE:
                cand_type = IntersectionType.FOUR_WAY
            for tl in sorted(traffic_lights, key=lambda t: t.score, reverse=True):
                if tl.color != TrafficLightColor.NONE:
                    dom_tl_color = tl.color
                    dom_tl_score = tl.score
                    break

        if dom_tl_color != TrafficLightColor.NONE:
            if dom_tl_color == self._tl_cand_color:
                self._tl_color_streak += 1
            else:
                self._tl_cand_color = dom_tl_color
                self._tl_color_streak = 1
            if self._tl_color_streak >= 2 or dom_tl_score >= 0.45:
                self._tl_confirmed_color = dom_tl_color
                self._tl_hold_frames = 12
        else:
            self._tl_color_streak = 0
            if self._tl_hold_frames > 0:
                self._tl_hold_frames -= 1
            else:
                self._tl_confirmed_color = TrafficLightColor.NONE

        if has_stop_sign:
            score += 0.45
            if cand_type == IntersectionType.NONE:
                cand_type = IntersectionType.FOUR_WAY

        is_hit = score >= 0.50
        if is_hit:
            self._on_streak += 1
            self._off_streak = 0
            if self._on_streak >= self.ENTER_FRAMES:
                self._active = True
            if cand_type != IntersectionType.NONE:
                self._last_type = cand_type
        else:
            self._off_streak += 1
            self._on_streak = 0
            if self._off_streak >= self.EXIT_FRAMES:
                self._active = False
                self._smooth_dist = None
                self._last_type = IntersectionType.NONE

        if self._active:
            target_d = cand_dist if cand_dist is not None else (self._smooth_dist or 22.0)
            target_d = max(6.0, min(40.0, target_d))
            self._smooth_dist = (
                target_d if self._smooth_dist is None else (0.75 * self._smooth_dist + 0.25 * target_d)
            )
            return IntersectionState(
                is_intersection=True,
                intersection_type=self._last_type,
                distance_m=self._smooth_dist,
                confidence=min(1.0, score),
                stop_line_v=stop_line_v,
                traffic_light_color=self._tl_confirmed_color,
                traffic_lights=traffic_lights,
            )

        return IntersectionState(
            is_intersection=False,
            intersection_type=IntersectionType.NONE,
            distance_m=None,
            confidence=min(1.0, score),
            stop_line_v=stop_line_v,
            traffic_light_color=self._tl_confirmed_color,
            traffic_lights=traffic_lights,
        )
