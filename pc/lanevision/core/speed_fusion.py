"""GPS + IMU complementary speed fusion with HOLD and braking detection."""

from __future__ import annotations

import time

from lanevision.core.types import SpeedState


class SpeedSensorFusion:
    """Fuses GPS speed and forward linear acceleration into smooth km/h + HOLD state."""

    def __init__(self) -> None:
        self._speed_mps: float = 0.0
        self._last_update_s: float | None = None
        self._low_speed_since_s: float | None = None
        self._is_hold: bool = True
        self._is_braking: bool = False
        self._has_gps_fix: bool = False
        self._last_gps_s: float = 0.0
        self._source: str = "idle"

    def reset(self) -> None:
        self._speed_mps = 0.0
        self._last_update_s = None
        self._low_speed_since_s = None
        self._is_hold = True
        self._is_braking = False
        self._has_gps_fix = False
        self._last_gps_s = 0.0

    def update(
        self,
        now_s: float | None = None,
        gps_speed_mps: float | None = None,
        accel_forward_mps2: float | None = None,
        manual_speed_kmh: float | None = None,
        source_label: str = "live",
    ) -> SpeedState:
        t = time.monotonic() if now_s is None else now_s
        self._source = source_label

        if manual_speed_kmh is not None:
            kmh = max(0.0, float(manual_speed_kmh))
            self._speed_mps = kmh / 3.6
            self._is_hold = kmh < 1.0
            self._is_braking = False
            return SpeedState(
                speed_kmh=round(kmh, 1),
                is_hold=self._is_hold,
                is_braking=False,
                has_gps_fix=False,
                source="manual",
            )

        dt = 0.05 if self._last_update_s is None else max(0.0, min(0.5, t - self._last_update_s))
        self._last_update_s = t

        if accel_forward_mps2 is not None:
            # Deadband tiny IMU noise
            a = accel_forward_mps2 if abs(accel_forward_mps2) > 0.25 else 0.0
            self._speed_mps = max(0.0, self._speed_mps + a * dt)
            self._is_braking = accel_forward_mps2 < -1.8
        else:
            self._is_braking = False

        if gps_speed_mps is not None and gps_speed_mps >= 0.0:
            self._has_gps_fix = True
            self._last_gps_s = t
            # Complementary blend toward GPS (snap faster when GPS reports near-zero speed)
            if gps_speed_mps < 0.3:
                alpha = 0.75
            else:
                alpha = 0.35 if accel_forward_mps2 is not None else 0.65
            self._speed_mps = (1.0 - alpha) * self._speed_mps + alpha * gps_speed_mps
        elif t - self._last_gps_s > 4.0:
            self._has_gps_fix = False
            # Gentle decay when no telemetry arrives
            self._speed_mps *= max(0.0, 1.0 - 0.5 * dt)

        kmh = max(0.0, self._speed_mps * 3.6)
        if kmh < 1.5:
            if self._low_speed_since_s is None:
                self._low_speed_since_s = t
            if (t - self._low_speed_since_s) >= 1.2:
                self._is_hold = True
                kmh = 0.0
                self._speed_mps = 0.0
        else:
            self._low_speed_since_s = None
            self._is_hold = False

        return SpeedState(
            speed_kmh=round(kmh, 1),
            is_hold=self._is_hold,
            is_braking=self._is_braking,
            has_gps_fix=self._has_gps_fix,
            source=self._source,
        )
