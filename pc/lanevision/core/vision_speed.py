"""Calibrated ground-plane optical-flow visual speed estimator (< 1.5 ms CPU)."""

from __future__ import annotations

import cv2
import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import Detection2D


class VisionSpeedEstimator:
    """Estimates approximate forward ego speed (m/s) from road optical flow."""

    PROC_W = 240
    PROC_H = 135
    FLOW_STRIDE = 2

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._smooth_mps: float = 0.0
        self._frame_count: int = 0
        self._accum_dt_s: float = 0.0

    def reset(self) -> None:
        self._prev_gray = None
        self._smooth_mps = 0.0
        self._frame_count = 0
        self._accum_dt_s = 0.0

    def update(
        self,
        frame_bgr: np.ndarray,
        projector: CameraProjector,
        dt_s: float,
        exclude_boxes: list[Detection2D] | None = None,
    ) -> float:
        if dt_s <= 1e-4:
            return 0.0

        self._frame_count += 1
        if self._prev_gray is not None and (self._frame_count % self.FLOW_STRIDE) != 0:
            self._accum_dt_s += dt_s
            return self._smooth_mps

        eff_dt = self._accum_dt_s + dt_s
        self._accum_dt_s = 0.0

        sm = cv2.resize(frame_bgr, (self.PROC_W, self.PROC_H), interpolation=cv2.INTER_LINEAR)
        curr_gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:
            self._prev_gray = curr_gray
            return 0.0

        h, w = self.PROC_H, self.PROC_W
        mask = np.zeros((h, w), dtype=np.uint8)
        y0 = int(min(0.84, max(0.30, projector.config.horizon_ratio + 0.03)) * h)
        y1 = int(min(0.95, max(y0 / float(h) + 0.06, projector.config.hood_cutoff_ratio - 0.02)) * h)
        if y1 <= y0 + 6:
            self._prev_gray = curr_gray
            return self._smooth_mps

        mask[y0:y1, int(0.03 * w) : int(0.97 * w)] = 255
        if exclude_boxes:
            for b in exclude_boxes:
                bx1 = max(0, int((b.x1 - 0.02) * w))
                by1 = max(0, int((b.y1 - 0.02) * h))
                bx2 = min(w, int((b.x2 + 0.02) * w))
                by2 = min(h, int((b.y2 + 0.02) * h))
                if bx2 > bx1 and by2 > by1:
                    mask[by1:by2, bx1:bx2] = 0

        p0 = cv2.goodFeaturesToTrack(
            self._prev_gray, maxCorners=64, qualityLevel=0.01, minDistance=5, mask=mask
        )
        if p0 is None or len(p0) < 5:
            self._prev_gray = curr_gray
            self._smooth_mps *= max(0.0, 1.0 - 0.8 * eff_dt)
            return self._smooth_mps

        p1, st, err = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, curr_gray, p0, None, winSize=(15, 15), maxLevel=2
        )
        self._prev_gray = curr_gray
        if p1 is None or st is None or err is None:
            self._smooth_mps *= max(0.0, 1.0 - 0.8 * eff_dt)
            return self._smooth_mps

        ok = (st.ravel() == 1) & (err.ravel() < 25.0)
        p0_ok = p0[ok].reshape(-1, 2)
        p1_ok = p1[ok].reshape(-1, 2)
        if len(p0_ok) < 5:
            self._smooth_mps *= max(0.0, 1.0 - 0.8 * eff_dt)
            return self._smooth_mps

        delta = p1_ok - p0_ok
        flows = np.linalg.norm(delta, axis=1)
        if float(np.percentile(flows, 75)) < 0.45:
            raw_mps = 0.0
        else:
            vp_x = (0.5 + projector.config.horizontal_offset) * w
            vp_y = projector.config.horizon_ratio * h
            du = delta[:, 0]
            dv = delta[:, 1]
            rad_dot = du * (p0_ok[:, 0] - vp_x) + dv * (p0_ok[:, 1] - vp_y)
            keep = (dv >= 0.15) & (rad_dot > 0.0)
            p0_f = p0_ok[keep]
            p1_f = p1_ok[keep]
            inv_w, inv_h = 1.0 / w, 1.0 / h
            vs: list[float] = []
            for (u0, v0), (u1, v1) in zip(p0_f, p1_f):
                gp0 = projector.image_to_ground(float(u0) * inv_w, float(v0) * inv_h)
                gp1 = projector.image_to_ground(float(u1) * inv_w, float(v1) * inv_h)
                if gp0 is None or gp1 is None:
                    continue
                dz = gp0[1] - gp1[1]
                dx = abs(gp0[0] - gp1[0])
                if 0.02 <= dz <= 5.5 and dx <= max(0.8, 1.3 * dz):
                    vs.append(dz / eff_dt)
            raw_mps = 0.0 if len(vs) < 3 else min(42.0, float(np.percentile(vs, 75)))

        alpha = 0.35 if raw_mps < self._smooth_mps else 0.28
        blended = (1.0 - alpha) * self._smooth_mps + alpha * raw_mps
        max_accel = 12.0 * eff_dt
        max_decel = 18.0 * eff_dt
        self._smooth_mps = max(
            0.0,
            max(self._smooth_mps - max_decel, min(self._smooth_mps + max_accel, blended)),
        )
        if self._smooth_mps < 0.35 and raw_mps < 0.35:
            self._smooth_mps = 0.0
        return self._smooth_mps
