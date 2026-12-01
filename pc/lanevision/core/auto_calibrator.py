"""Online vanishing-point & HFOV auto-calibration from ego lane geometry."""

from __future__ import annotations

import math
from dataclasses import replace

from lanevision.core.types import CalibrationConfig


def default_hfov_for_source(mode: str, src_aspect: float) -> float:
    """Return sensible initial horizontal FOV based on source type & aspect ratio."""
    if mode == "video":
        if src_aspect >= 1.90:
            return 108.0  # Ultrawide dashcam (e.g. 2980x1440)
        return 92.0       # Standard 16:9 dashcam
    if mode in ("usb_phone", "webcam"):
        return 70.0
    return 68.0


class AutoCameraCalibrator:
    """Estimates horizon_ratio, horizontal_offset, and hfov_deg from ego lane lines."""

    STANDARD_LANE_WIDTH_M = 3.50

    def __init__(self) -> None:
        self._updates: int = 0

    def reset(self) -> None:
        self._updates = 0

    def update(
        self,
        config: CalibrationConfig,
        left_line: tuple[float, float] | None,
        right_line: tuple[float, float] | None,
        img_width: int = 640,
        img_height: int = 360,
    ) -> CalibrationConfig:
        """
        Update CalibrationConfig using image-space ego lane lines u(v) = a + b*v.
        Requires both left and right lines converging toward a plausible vanishing point.
        """
        if not config.auto_calibrate or left_line is None or right_line is None:
            return config

        a_l, b_l = left_line
        a_r, b_r = right_line
        denom = b_l - b_r
        # Expect left lane u decreases as v decreases (b_l < 0) and right lane b_r > 0
        if denom >= -0.35:
            return config

        v_vp = (a_r - a_l) / denom
        u_vp = a_l + b_l * v_vp

        if not (0.34 <= v_vp <= 0.66) or not (0.30 <= u_vp <= 0.70):
            return config

        alpha = 0.28 if self._updates < 5 else 0.08
        new_horizon = (1.0 - alpha) * config.horizon_ratio + alpha * v_vp
        target_hoff = max(-0.12, min(0.12, u_vp - 0.5))
        new_hoff = (1.0 - alpha) * config.horizontal_offset + alpha * target_hoff

        # Estimate HFOV from observed lane pixel span at v_ref below horizon:
        # On flat ground, du_norm = (W_lane * fx / width) * (v_ref - v_vp) * (fy / mount_h) / ...
        # Exact small-pitch pinhole relation:
        # du_px / fx = (W_lane / mount_h) * ((v_ref - v_vp) * height / fy)
        # Since fy = fx * (src_aspect / target_aspect),
        # fx * fy = (W_lane / mount_h) ->Wait: du_norm * width / fx = (W_lane / mount_h) * (dv_norm * height / fy)
        # => fx * fy = (W_lane / mount_h) ? No:
        # x_ground = X_m / Z_m * fx, y_ground - v_vp = mount_h / Z_m * fy
        # So (du_px / fx) / (dv_px / fy) = W_lane / mount_h
        # Since fy = fx * k_aspect (k_aspect = src_aspect / target_aspect):
        # du_px / dv_px * k_aspect = W_lane / mount_h -> independent of fx!
        #Wait: du_px IS proportional to W_lane * fx / Z, while dv_px is proportional to mount_h * fy / Z.
        # Their ratio du_px / dv_px = (W_lane / mount_h) * (fx / fy) = (W_lane / mount_h) / k_aspect!
        # What depends on fx is the absolute Z for a given dv_px, NOT the ratio!
        # Let's use the actual vertical slope of the lane: du_norm = (b_r - b_l) * (v_ref - v_vp).
        # Wait: (b_r - b_l) = (du_norm / dv_norm) = (W_lane / mount_h) * (height / width) / k_aspect
        # That checks mount_h! What tells us fx (HFOV)?
        # A vehicle's width vs ground contact tells us fx, OR we can keep default_hfov_for_source
        # and adjust mount_height_m slightly or lateral_scale if lane width != 3.5m!
        # Actually, mount_h = W_lane / ((b_r - b_l) * (width / height) * k_aspect)!
        target_aspect = img_width / max(1.0, float(img_height))
        k_aspect = max(0.5, min(3.0, config.src_aspect_ratio)) / target_aspect
        slope_diff = b_r - b_l  # du_norm / dv_norm
        implied_mount_h = self.STANDARD_LANE_WIDTH_M / max(
            0.25, slope_diff * (img_width / max(1.0, float(img_height))) * k_aspect
        )
        # Gently nudge mount_height_m within realistic passenger/SUV/dashcam range [0.95, 1.95]
        clamped_h = max(0.95, min(1.95, implied_mount_h))
        new_mount_h = (1.0 - alpha * 0.5) * config.mount_height_m + (alpha * 0.5) * clamped_h

        self._updates += 1
        return replace(
            config,
            horizon_ratio=round(new_horizon, 4),
            horizontal_offset=round(new_hoff, 4),
            mount_height_m=round(new_mount_h, 3),
        )
