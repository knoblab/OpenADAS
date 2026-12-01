"""Lightweight Lab-space road boundary detector for unmarked / rural / unpaved roads (< 1.5 ms CPU)."""

from __future__ import annotations

import cv2
import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import LaneColor, LaneCurve, LaneSlot, LaneStyle


class UnmarkedRoadDetector:
    """Extracts drivable road edges when painted lane markings are absent."""

    PROC_W = 320
    PROC_H = 180

    def __init__(self) -> None:
        self._has_fix = False
        self._c0_l = -1.6
        self._c0_r = 1.6
        self._c1 = 0.0
        self._c2 = 0.0

    def reset(self) -> None:
        self._has_fix = False
        self._c0_l = -1.6
        self._c0_r = 1.6
        self._c1 = 0.0
        self._c2 = 0.0

    def detect(
        self,
        frame_bgr: np.ndarray,
        projector: CameraProjector,
        hood_cutoff_ratio: float,
        horizon_ratio: float,
    ) -> tuple[list[LaneCurve], list[tuple[float, float]]]:
        sm = cv2.resize(frame_bgr, (self.PROC_W, self.PROC_H), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
        h, w = self.PROC_H, self.PROC_W

        y_bot = min(0.94, max(horizon_ratio + 0.12, hood_cutoff_ratio - 0.03))
        y_top = max(horizon_ratio + 0.025, y_bot - 0.22)
        py_patch0 = int(max(0, (y_bot - 0.11) * h))
        py_patch1 = int(min(h, y_bot * h))
        px0, px1 = int(0.42 * w), int(0.58 * w)
        if py_patch1 <= py_patch0 + 2:
            return [], []

        patch = lab[py_patch0:py_patch1, px0:px1].reshape(-1, 3)
        mu = np.median(patch, axis=0)
        weights = np.array([0.8, 1.35, 1.35], dtype=np.float32)
        patch_dist = np.linalg.norm((patch - mu) * weights, axis=1)
        thresh = max(16.0, min(28.0, float(np.median(patch_dist)) * 2.1 + 7.0))

        dist_map = np.linalg.norm((lab - mu) * weights, axis=2)

        left_uv: list[tuple[float, float]] = []
        right_uv: list[tuple[float, float]] = []
        cx = w // 2
        y_start_px = int(y_bot * h)
        y_end_px = int(y_top * h)
        for py in range(y_start_px, y_end_px, -3):
            row = dist_map[py] < thresh
            if not row[cx]:
                win0, win1 = max(0, cx - 22), min(w, cx + 22)
                near = np.where(row[win0:win1])[0]
                if len(near) == 0:
                    continue
                cx = win0 + int(np.median(near))

            l_idx = cx
            while l_idx > 2 and row[l_idx - 1]:
                l_idx -= 1
            r_idx = cx
            while r_idx < w - 3 and row[r_idx + 1]:
                r_idx += 1

            width_px = r_idx - l_idx
            if width_px < 12 or width_px > int(0.90 * w):
                continue
            cx = (l_idx + r_idx) // 2
            v_n = py / float(h)
            left_uv.append((l_idx / float(w), v_n))
            right_uv.append((r_idx / float(w), v_n))

        if len(left_uv) < 5:
            return [], []

        # Project road boundaries to ground and fit smooth parallel curves
        lx_list: list[float] = []
        rx_list: list[float] = []
        z_list: list[float] = []
        for (lu, lv), (ru, rv) in zip(left_uv, right_uv):
            gl = projector.image_to_ground(lu, lv)
            gr = projector.image_to_ground(ru, rv)
            if gl is None or gr is None:
                continue
            if gl[1] > 42.0 or gr[1] > 42.0:
                continue
            width_m = gr[0] - gl[0]
            if 1.1 <= width_m <= 6.2:
                lx_list.append(gl[0])
                rx_list.append(gr[0])
                z_list.append(0.5 * (gl[1] + gr[1]))

        if len(z_list) < 3:
            return [], []

        raw_c0_l = float(np.median(lx_list))
        raw_c0_r = float(np.median(rx_list))
        raw_w = max(1.6, min(5.2, raw_c0_r - raw_c0_l))
        raw_mid = max(-1.2, min(1.2, 0.5 * (raw_c0_l + raw_c0_r)))
        c0_l_target = raw_mid - 0.5 * raw_w
        c0_r_target = raw_mid + 0.5 * raw_w

        # Mild slope estimation from near-to-far midpoint drift
        z_arr = np.array(z_list, dtype=np.float64)
        mid_arr = 0.5 * (np.array(lx_list) + np.array(rx_list)) - raw_mid
        c1_target = 0.0
        if len(z_arr) >= 4 and np.std(z_arr) > 1.5:
            c1_target = max(-0.10, min(0.10, float(np.dot(z_arr, mid_arr) / (np.dot(z_arr, z_arr) + 60.0))))

        alpha = 0.35 if not self._has_fix else 0.18
        self._c0_l = (1.0 - alpha) * self._c0_l + alpha * c0_l_target
        self._c0_r = (1.0 - alpha) * self._c0_r + alpha * c0_r_target
        self._c1 = (1.0 - alpha) * self._c1 + alpha * c1_target
        self._c2 = 0.0
        self._has_fix = True

        drivable_poly = left_uv + list(reversed(right_uv))
        curves = [
            LaneCurve(
                slot=LaneSlot.EGO_LEFT,
                c0=self._c0_l,
                c1=self._c1,
                c2=self._c2,
                confidence=0.60,
                style=LaneStyle.SOLID,
                color=LaneColor.WHITE,
                image_points=left_uv,
            ),
            LaneCurve(
                slot=LaneSlot.EGO_RIGHT,
                c0=self._c0_r,
                c1=self._c1,
                c2=self._c2,
                confidence=0.60,
                style=LaneStyle.SOLID,
                color=LaneColor.WHITE,
                image_points=right_uv,
            ),
        ]
        return curves, drivable_poly
