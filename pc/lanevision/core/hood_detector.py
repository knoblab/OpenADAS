"""Automatic car dashboard / hood boundary detection for windshield-mounted cameras."""

from __future__ import annotations

import cv2
import numpy as np


class HoodMaskDetector:
    """Detects stationary car dashboard/hood at the bottom of the frame (< 0.3 ms CPU)."""

    THUMB_W = 160
    THUMB_H = 90

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._hood_ratio: float = 0.98
        self._frames_seen: int = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._hood_ratio = 0.98
        self._frames_seen = 0

    @property
    def hood_ratio(self) -> float:
        return self._hood_ratio

    def update(self, frame_bgr: np.ndarray, horizon_ratio: float = 0.46) -> float:
        """Estimate normalized y cutoff [0.58..0.98] above the car's dashboard/hood."""
        small = cv2.resize(frame_bgr, (self.THUMB_W, self.THUMB_H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        x0 = int(self.THUMB_W * 0.12)
        x1 = int(self.THUMB_W * 0.88)
        roi = gray[:, x0:x1]
        row_means = roi.mean(axis=1)  # [90]

        # Cue A: Spatial horizontal boundary between exterior road above and dashboard/hood below
        y_min = max(int(self.THUMB_H * max(0.58, horizon_ratio + 0.12)), int(self.THUMB_H * 0.58))
        y_max = int(self.THUMB_H * 0.94)
        bottom_band_mean = float(row_means[int(self.THUMB_H * 0.90) : int(self.THUMB_H * 0.97)].mean())

        best_score = 0.0
        best_y_spatial: int | None = None
        for y in range(y_min, y_max):
            above = float(row_means[max(0, y - 6) : y].mean())
            below = float(row_means[y + 1 : min(self.THUMB_H, y + 7)].mean())
            # Vertical gradient strength across the center width
            vgrad = float(np.abs(roi[y + 1] - roi[y - 1]).mean())
            lum_drop = above - below

            # 1) Dark interior dashboard or dark hood touching bottom
            if below < 115.0 and bottom_band_mean < 120.0 and lum_drop > 16.0:
                score = lum_drop * 1.1 + vgrad * 0.9
                if score > best_score:
                    best_score = score
                    best_y_spatial = y
            # 2) Bright/metallic hood separated from road by sharp horizontal rim
            elif vgrad > 14.0 and abs(lum_drop) > 12.0:
                # Check that below region is relatively uniform compared to road texture
                below_std = float(roi[y + 1 : min(self.THUMB_H, y + 8)].std())
                if below_std < 38.0:
                    score = vgrad * 1.2 + abs(lum_drop) * 0.6
                    if score > best_score:
                        best_score = score
                        best_y_spatial = y

        candidate: float | None = None
        if best_y_spatial is not None and best_score >= 24.0:
            candidate = (best_y_spatial / float(self.THUMB_H)) - 0.015

        # Cue B: Temporal static bottom-region refinement when vehicle is moving
        if self._prev_gray is not None:
            diff = np.abs(roi - self._prev_gray[:, x0:x1])
            row_motion = diff.mean(axis=1)
            mid_motion = float(row_motion[int(self.THUMB_H * 0.48) : int(self.THUMB_H * 0.66)].mean())
            if mid_motion > 4.5:
                static_thresh = mid_motion * 0.38
                # Walk upward from bottom while rows remain static
                static_top = self.THUMB_H - 1
                while static_top > y_min and row_motion[static_top] < static_thresh:
                    static_top -= 1
                if static_top < int(self.THUMB_H * 0.92):
                    temp_cand = (static_top / float(self.THUMB_H)) - 0.015
                    candidate = temp_cand if candidate is None else (0.5 * candidate + 0.5 * temp_cand)
                else:
                    # Bottom has strong road motion -> relax toward no mask
                    bot_motion = float(row_motion[int(self.THUMB_H * 0.85) : int(self.THUMB_H * 0.95)].mean())
                    if bot_motion > mid_motion * 0.75 and candidate is None:
                        candidate = 0.98

        self._prev_gray = roi if False else gray  # keep full gray for clean slice

        target = 0.98 if candidate is None else max(0.58, min(0.98, candidate))
        alpha = 0.65 if self._frames_seen < 3 else 0.14
        self._hood_ratio = (1.0 - alpha) * self._hood_ratio + alpha * target
        self._hood_ratio = max(0.58, min(0.98, self._hood_ratio))
        self._frames_seen += 1
        return round(self._hood_ratio, 4)
