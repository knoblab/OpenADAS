"""Aspect-aware calibrated pinhole camera IPM and horizon-safe vehicle depth fusion."""

from __future__ import annotations

import math

from lanevision.core.types import CalibrationConfig, Detection2D, VehicleType

VEHICLE_REAL_WIDTH_M: dict[VehicleType, float] = {
    VehicleType.SEDAN: 1.85,
    VehicleType.SUV: 1.92,
    VehicleType.TRUCK: 2.45,
    VehicleType.BUS: 2.50,
    VehicleType.MOTORCYCLE: 0.80,
    VehicleType.BICYCLE: 0.65,
    VehicleType.PEDESTRIAN: 0.55,
}

VEHICLE_REAL_HEIGHT_M: dict[VehicleType, float] = {
    VehicleType.SEDAN: 1.48,
    VehicleType.SUV: 1.72,
    VehicleType.TRUCK: 2.85,
    VehicleType.BUS: 3.10,
    VehicleType.MOTORCYCLE: 1.35,
    VehicleType.BICYCLE: 1.45,
    VehicleType.PEDESTRIAN: 1.70,
}


class CameraProjector:
    """Projects normalized [0..1] image pixels to flat ground (X, Z) meters ahead of camera."""

    def __init__(self, config: CalibrationConfig, width: int = 640, height: int = 360) -> None:
        self.width = float(width)
        self.height = float(height)
        self._lateral_scale = 1.0
        self.update_config(config)

    def update_config(self, config: CalibrationConfig) -> None:
        self.config = config
        hfov_deg = max(35.0, min(165.0, config.hfov_deg))
        hfov_rad = math.radians(hfov_deg)
        self._fisheye_blend = max(0.0, min(1.0, (hfov_deg - 110.0) / 25.0))
        fx_pin = (self.width * 0.5) / math.tan(min(math.radians(65.0), hfov_rad * 0.5))
        fx_fish = (self.width * 0.5) / (hfov_rad * 0.5)
        self.fx = (1.0 - self._fisheye_blend) * fx_pin + self._fisheye_blend * fx_fish
        # Compensate anamorphic stretch when ultrawide/portrait source is resized to 640x360
        target_aspect = self.width / max(1.0, self.height)
        src_aspect = max(0.5, min(3.0, config.src_aspect_ratio))
        self.fy = self.fx * (src_aspect / target_aspect)

        self.cx = self.width * (0.5 + config.horizontal_offset)
        self.cy = self.height * 0.5
        horizon_y = max(0.20, min(0.75, config.horizon_ratio)) * self.height
        self.pitch_rad = math.atan2(horizon_y - self.cy, self.fy)
        self.cos_p = math.cos(self.pitch_rad)
        self.sin_p = math.sin(self.pitch_rad)
        self.mount_h = max(0.5, min(3.0, config.mount_height_m))

    def _unproject_norm(self, u_px: float, v_px: float) -> tuple[float, float]:
        dx = (u_px - self.cx) / self.fx
        dy = (v_px - self.cy) / self.fy
        w = self._fisheye_blend
        if w <= 0.0:
            return (dx, dy)
        r = math.hypot(dx, dy)
        if r < 1e-6:
            return (dx, dy)
        r_c = min(math.radians(82.0), r)
        scale = (1.0 - w) + w * (math.tan(r_c) / r_c)
        return (dx * scale, dy * scale)

    def _project_norm(self, xn: float, yn: float) -> tuple[float, float]:
        w = self._fisheye_blend
        if w <= 0.0:
            return (self.fx * xn + self.cx, self.fy * yn + self.cy)
        r_rect = math.hypot(xn, yn)
        if r_rect < 1e-6:
            return (self.cx, self.cy)
        if w >= 0.999:
            r = math.atan(r_rect)
        else:
            r = math.atan(r_rect)
            max_r = math.radians(82.0)
            for _ in range(3):
                r = min(max_r, max(1e-6, r))
                c = math.cos(r)
                f_val = (1.0 - w) * r + w * math.tan(r) - r_rect
                df_val = (1.0 - w) + w / max(1e-4, c * c)
                r -= f_val / df_val
        scale = r / r_rect
        return (self.fx * xn * scale + self.cx, self.fy * yn * scale + self.cy)

    def apply_lateral_scale(self, scale: float) -> None:
        self._lateral_scale = max(0.75, min(1.35, scale))

    def image_to_ground(self, u_norm: float, v_norm: float) -> tuple[float, float] | None:
        """Project normalized image point (u, v) to ground (X_m, Z_m) ahead of camera."""
        u_px = u_norm * self.width
        v_px = v_norm * self.height

        xn, yn = self._unproject_norm(u_px, v_px)

        y_world = yn * self.cos_p - self.sin_p
        z_world = yn * self.sin_p + self.cos_p

        if y_world <= 1e-3 or z_world <= 1e-3:
            return None

        t = self.mount_h / y_world
        z_m = t * z_world
        x_m = t * xn * self._lateral_scale

        if z_m < 1.8 or z_m > 80.0 or abs(x_m) > 22.0:
            return None
        return (x_m, z_m)

    def ground_to_image(self, x_m: float, z_m: float) -> tuple[float, float] | None:
        """Project ground point (X_m, Z_m) back to normalized [0..1] image coordinates."""
        if z_m <= 0.5:
            return None

        y_w = self.mount_h
        y_cam = y_w * self.cos_p + z_m * self.sin_p
        z_cam = -y_w * self.sin_p + z_m * self.cos_p
        if z_cam <= 0.2:
            return None

        x_unscaled = x_m / max(0.5, self._lateral_scale)
        u_px, v_px = self._project_norm(x_unscaled / z_cam, y_cam / z_cam)
        return (u_px / self.width, v_px / self.height)

    def estimate_vehicle_position(self, det: Detection2D) -> tuple[float, float] | None:
        """Fuse flat-ground bottom-edge IPM with class width+height pinhole depth priors."""
        box_w_px = max(4.0, det.width * self.width)
        box_h_px = max(4.0, det.height * self.height)
        real_w = VEHICLE_REAL_WIDTH_M.get(det.vehicle_type, 1.85)
        real_h = VEHICLE_REAL_HEIGHT_M.get(det.vehicle_type, 1.50)

        z_width = (real_w * self.fx) / box_w_px
        z_height = (real_h * self.fy) / box_h_px
        z_size = 0.65 * z_width + 0.35 * z_height

        ground_pt = self.image_to_ground(det.cx, det.y2)
        if ground_pt is not None:
            _, z_ground = ground_pt
            margin_below_horizon = det.y2 - self.config.horizon_ratio
            if det.y2 >= self.config.hood_cutoff_ratio - 0.025:
                w_ground = 0.12
            elif margin_below_horizon < 0.08:
                # Near horizon: 2px jitter explodes z_ground, so rely on box size prior
                w_ground = 0.10
            elif margin_below_horizon < 0.14:
                w_ground = 0.30
            else:
                w_ground = max(0.25, min(0.75, 1.0 - (z_ground - 8.0) / 55.0))
            z_m = w_ground * z_ground + (1.0 - w_ground) * z_size
        else:
            z_m = z_size

        z_m = max(2.0, min(75.0, z_m))
        xn, _ = self._unproject_norm(det.cx * self.width, det.y2 * self.height)
        x_m = (xn * z_m) * self._lateral_scale
        if abs(x_m) > 20.0:
            return None
        return (x_m, z_m)
