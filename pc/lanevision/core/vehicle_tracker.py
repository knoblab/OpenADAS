"""ByteTrack-style 2-stage 3D Kalman vehicle tracker with oncoming orientation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lanevision.core.camera_projector import CameraProjector
from lanevision.core.types import (
    Detection2D,
    LaneColor,
    LaneCurve,
    LaneSlot,
    ProximityLevel,
    TrackedVehicle,
    VehicleType,
)


@dataclass
class _KalmanTrack:
    track_id: int
    vehicle_type: VehicleType
    state: np.ndarray  # [x, z, vx, vz]
    cov: np.ndarray  # [4, 4]
    confidence: float
    alpha: float
    hits: int
    missed_frames: int
    box2d: Detection2D
    oncoming_votes: int = 0
    is_oncoming: bool = False
    assigned_lane_k: int | None = None
    pending_lane_k: int | None = None
    pending_lane_frames: int = 0
    smooth_lane_offset: float = 0.0
    smooth_x_m: float | None = None


def _iou(a: Detection2D, b: Detection2D) -> float:
    xx1 = max(a.x1, b.x1)
    yy1 = max(a.y1, b.y1)
    xx2 = min(a.x2, b.x2)
    yy2 = min(a.y2, b.y2)
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 1e-6 else 0.0


def _smooth_box(prev: Detection2D, curr: Detection2D, horizon_ratio: float) -> Detection2D:
    k = 0.24 if (curr.y2 - horizon_ratio) < 0.12 else 0.40
    return Detection2D(
        x1=(1.0 - k) * prev.x1 + k * curr.x1,
        y1=(1.0 - k) * prev.y1 + k * curr.y1,
        x2=(1.0 - k) * prev.x2 + k * curr.x2,
        y2=(1.0 - k) * prev.y2 + k * curr.y2,
        score=0.5 * prev.score + 0.5 * curr.score,
        vehicle_type=curr.vehicle_type,
    )


def _ego_lane_center_at_z(lanes: list[LaneCurve], z_m: float) -> float:
    left = next((l for l in lanes if l.slot == LaneSlot.EGO_LEFT), None)
    right = next((l for l in lanes if l.slot == LaneSlot.EGO_RIGHT), None)
    if left is not None and right is not None:
        return 0.5 * (left.eval_x(z_m) + right.eval_x(z_m))
    if left is not None:
        return left.eval_x(z_m) + 1.75
    if right is not None:
        return right.eval_x(z_m) - 1.75
    return 0.0


def _ego_lane_yaw_at_z(lanes: list[LaneCurve], z_m: float) -> float:
    ego_lanes = [l for l in lanes if l.slot in (LaneSlot.EGO_LEFT, LaneSlot.EGO_RIGHT)]
    if not ego_lanes:
        return 0.0
    slopes = [l.c1 + 2.0 * l.c2 * z_m for l in ego_lanes]
    return math.atan(sum(slopes) / len(slopes))


def _lane_slots_at_z(
    lanes: list[LaneCurve], z_m: float
) -> list[tuple[int, float, float, float, float]]:
    """Return sorted [(lane_k, left_x, right_x, center_x, width)] at z_m."""
    if not lanes:
        return []
    ordered = sorted(lanes, key=lambda l: l.eval_x(z_m))
    xs = [l.eval_x(z_m) for l in ordered]
    bids = [l.boundary_id if l.boundary_id is not None else idx for idx, l in enumerate(ordered)]
    if len(xs) >= 2:
        widths = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
        valid_w = [w for w in widths if 2.4 <= w <= 4.6]
        def_w = sum(valid_w) / len(valid_w) if valid_w else 3.5
        slots: list[tuple[int, float, float, float, float]] = [
            (bids[0] - 1, xs[0] - def_w, xs[0], xs[0] - 0.5 * def_w, def_w)
        ]
        for i in range(len(xs) - 1):
            w = max(2.6, min(4.5, xs[i + 1] - xs[i]))
            slots.append((bids[i], xs[i], xs[i + 1], 0.5 * (xs[i] + xs[i + 1]), w))
        slots.append((bids[-1], xs[-1], xs[-1] + def_w, xs[-1] + 0.5 * def_w, def_w))
        return slots

    # Single boundary fallback
    x0 = xs[0]
    b0 = bids[0]
    return [
        (b0 - 1, x0 - 3.5, x0, x0 - 1.75, 3.5),
        (b0, x0, x0 + 3.5, x0 + 1.75, 3.5),
    ]


class VehicleTracker:
    """ByteTrack 2-stage 3D Kalman tracker for forward vehicles."""

    MIN_FORWARD_Z_M = 1.8
    MAX_MISSED_FRAMES = 5
    MIN_HITS_TO_CONFIRM = 2
    HIGH_CONF_THRESH = 0.40

    def __init__(self) -> None:
        self._next_id = 1
        self._tracks: list[_KalmanTrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def _kalman_update(
        self,
        tr: _KalmanTrack,
        raw_det: Detection2D,
        meas_x: float,
        meas_z: float,
        projector: CameraProjector,
        dt: float,
    ) -> None:
        sm_box = _smooth_box(tr.box2d, raw_det, projector.config.horizon_ratio)
        sm_pos = projector.estimate_vehicle_position(sm_box)
        mx, mz = sm_pos if sm_pos is not None else (meas_x, meas_z)

        max_dx = max(0.55, 2.5 * dt)
        max_dz = max(2.4, 38.0 * dt)
        mx = float(tr.state[0]) + max(-max_dx, min(max_dx, mx - float(tr.state[0])))
        mz = float(tr.state[1]) + max(-max_dz, min(max_dz, mz - float(tr.state[1])))

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        I4 = np.eye(4, dtype=np.float64)
        r_z = max(0.25, 0.008 * mz * mz * 0.12)
        R = np.diag([0.35, r_z])
        z_vec = np.array([mx, mz], dtype=np.float64)
        y_res = z_vec - (H @ tr.state)
        S = H @ tr.cov @ H.T + R
        K = tr.cov @ H.T @ np.linalg.inv(S)
        tr.state = tr.state + K @ y_res
        tr.cov = (I4 - K @ H) @ tr.cov
        tr.vehicle_type = raw_det.vehicle_type
        tr.confidence = 0.65 * tr.confidence + 0.35 * raw_det.score
        tr.alpha = min(1.0, tr.alpha + 0.35)
        tr.hits += 1
        tr.missed_frames = 0
        tr.box2d = sm_box

    def update(
        self,
        detections: list[Detection2D],
        projector: CameraProjector,
        lanes: list[LaneCurve],
        ego_speed_mps: float,
        dt_s: float = 0.05,
    ) -> tuple[list[TrackedVehicle], float | None, ProximityLevel]:
        dt = max(0.01, min(0.25, dt_s))

        # 1. Predict step
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.85, 0.0],
                [0.0, 0.0, 0.0, 0.96],
            ],
            dtype=np.float64,
        )
        Q = np.diag([0.04, 0.15, 0.50, 4.50]) * dt
        for tr in self._tracks:
            tr.state = F @ tr.state
            tr.cov = F @ tr.cov @ F.T + Q

        # 2. Split into High-conf and Low-conf detections (ByteTrack)
        high_meas: list[tuple[Detection2D, float, float]] = []
        low_meas: list[tuple[Detection2D, float, float]] = []
        for det in detections:
            pos = projector.estimate_vehicle_position(det)
            if pos is None or pos[1] < self.MIN_FORWARD_Z_M:
                continue
            item = (det, pos[0], pos[1])
            if det.score >= self.HIGH_CONF_THRESH:
                high_meas.append(item)
            else:
                low_meas.append(item)

        # Stage 1: Match high-conf detections to all existing tracks
        matched_tr: set[int] = set()
        matched_high: set[int] = set()
        pairs1: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            tx, tz = float(tr.state[0]), float(tr.state[1])
            for di, (det, mx, mz) in enumerate(high_meas):
                dist3d = math.hypot(tx - mx, (tz - mz) * 0.5)
                iou_val = _iou(tr.box2d, det)
                gate = max(3.5, 0.25 * tz)
                if dist3d > gate and iou_val < 0.25:
                    continue
                pairs1.append((dist3d - 3.5 * iou_val, ti, di))

        pairs1.sort(key=lambda p: p[0])
        for _, ti, di in pairs1:
            if ti in matched_tr or di in matched_high:
                continue
            matched_tr.add(ti)
            matched_high.add(di)
            det, mx, mz = high_meas[di]
            self._kalman_update(self._tracks[ti], det, mx, mz, projector, dt)

        # Stage 2: ByteTrack recovery — match low-conf detections ONLY to remaining confirmed tracks
        pairs2: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            if ti in matched_tr or tr.hits < self.MIN_HITS_TO_CONFIRM:
                continue
            for di, (det, mx, mz) in enumerate(low_meas):
                iou_val = _iou(tr.box2d, det)
                if iou_val >= 0.25:
                    pairs2.append((-iou_val, ti, di))

        pairs2.sort(key=lambda p: p[0])
        matched_low: set[int] = set()
        for _, ti, di in pairs2:
            if ti in matched_tr or di in matched_low:
                continue
            matched_tr.add(ti)
            matched_low.add(di)
            det, mx, mz = low_meas[di]
            self._kalman_update(self._tracks[ti], det, mx, mz, projector, dt)

        # 3. Coast unmatched tracks
        surviving: list[_KalmanTrack] = []
        for ti, tr in enumerate(self._tracks):
            if ti not in matched_tr:
                tr.missed_frames += 1
                tr.alpha = max(0.0, tr.alpha - 0.22)
            if tr.missed_frames <= self.MAX_MISSED_FRAMES and tr.state[1] >= self.MIN_FORWARD_Z_M:
                surviving.append(tr)

        # 4. Spawn new tracks ONLY from unmatched high-conf detections
        for di, (det, mx, mz) in enumerate(high_meas):
            if di in matched_high:
                continue
            surviving.append(
                _KalmanTrack(
                    track_id=self._next_id,
                    vehicle_type=det.vehicle_type,
                    state=np.array([mx, mz, 0.0, 0.0], dtype=np.float64),
                    cov=np.diag([0.4, 1.0, 2.0, 36.0]),
                    confidence=det.score,
                    alpha=0.50,
                    hits=1,
                    missed_frames=0,
                    box2d=det,
                )
            )
            self._next_id += 1

        self._tracks = surviving
        confirmed = [t for t in self._tracks if t.hits >= self.MIN_HITS_TO_CONFIRM]

        # 5. Identify In-Path Lead Vehicle, Proximity & Sticky Oncoming orientation
        yellow_lane = next(
            (l for l in lanes if l.color == LaneColor.YELLOW),
            None,
        )
        ego_left_lane = next((l for l in lanes if l.slot == LaneSlot.EGO_LEFT), None)
        lead_track_id: int | None = None
        lead_dist: float | None = None
        for tr in confirmed:
            if tr.vehicle_type == VehicleType.PEDESTRIAN:
                continue
            x_m, z_m = float(tr.state[0]), float(tr.state[1])
            lane_cx = _ego_lane_center_at_z(lanes, z_m)
            if abs(x_m - lane_cx) <= 1.35 and 2.0 <= z_m <= 75.0:
                if lead_dist is None or z_m < lead_dist:
                    lead_dist = z_m
                    lead_track_id = tr.track_id

        overall_prox = ProximityLevel.SAFE
        out_vehicles: list[TrackedVehicle] = []
        for tr in sorted(confirmed, key=lambda t: t.state[1]):
            x_m = float(tr.state[0])
            z_m = max(self.MIN_FORWARD_Z_M, float(tr.state[1]))
            vx = float(tr.state[2])
            vz = float(tr.state[3])
            is_lead = tr.track_id == lead_track_id
            prox = ProximityLevel.SAFE
            if is_lead:
                closing = -vz if vz < -0.5 else 0.0
                ttc = z_m / closing if closing > 0.1 else 99.0
                warn_dist = max(5.5, ego_speed_mps * 0.8)
                caut_dist = max(10.0, ego_speed_mps * 1.45)
                if z_m < warn_dist or ttc < 1.8:
                    prox = ProximityLevel.WARNING
                elif z_m < caut_dist or ttc < 3.2:
                    prox = ProximityLevel.CAUTION
                overall_prox = prox

            left_boundary = ego_left_lane.eval_x(z_m) if ego_left_lane is not None else -1.8
            oncoming_now = False
            force_same_dir = False
            if yellow_lane is not None:
                yellow_x = yellow_lane.eval_x(z_m)
                if x_m < yellow_x - 0.45:
                    oncoming_now = True
                elif x_m >= yellow_x - 0.15:
                    # Strictly on our side of the yellow center line (including Lane 1!)
                    force_same_dir = True
            else:
                v_ground = vz + ego_speed_mps
                if x_m < left_boundary - 0.45 and v_ground < -3.5:
                    oncoming_now = True

            if force_same_dir:
                tr.oncoming_votes = 0
                tr.is_oncoming = False
            elif oncoming_now:
                tr.oncoming_votes += 1
                if yellow_lane is not None and tr.oncoming_votes >= 2:
                    tr.is_oncoming = True
                elif yellow_lane is None and tr.hits >= 5 and tr.oncoming_votes >= 3:
                    tr.is_oncoming = True
            else:
                tr.oncoming_votes = max(0, tr.oncoming_votes - 1)
                if x_m > left_boundary + 0.35 or tr.oncoming_votes == 0:
                    tr.is_oncoming = False

            facing_us = tr.is_oncoming

            # Temporal lane-assignment hysteresis + smooth lateral interpolation
            x_out = x_m
            lane_idx_out: int | None = None
            if tr.vehicle_type != VehicleType.PEDESTRIAN:
                slot_list = _lane_slots_at_z(lanes, z_m)
                if slot_list:
                    cand = min(slot_list, key=lambda s: abs(x_m - s[3]))
                    cand_k = cand[0]
                    if tr.assigned_lane_k is None or not any(s[0] == tr.assigned_lane_k for s in slot_list):
                        tr.assigned_lane_k = cand_k
                        tr.pending_lane_k = None
                        tr.pending_lane_frames = 0
                    elif cand_k != tr.assigned_lane_k:
                        cur_slot = next(s for s in slot_list if s[0] == tr.assigned_lane_k)
                        cross_margin = max(cur_slot[1] - x_m, x_m - cur_slot[2])
                        min_cross = 0.15 if abs(vx) > 0.75 else 0.30
                        if cross_margin >= min_cross:
                            if tr.pending_lane_k == cand_k:
                                tr.pending_lane_frames += 1
                            else:
                                tr.pending_lane_k = cand_k
                                tr.pending_lane_frames = 1
                            req_frames = 2 if abs(vx) > 0.85 else 4
                            if tr.pending_lane_frames >= req_frames:
                                tr.assigned_lane_k = cand_k
                                tr.pending_lane_k = None
                                tr.pending_lane_frames = 0
                        else:
                            tr.pending_lane_k = None
                            tr.pending_lane_frames = 0
                    else:
                        tr.pending_lane_k = None
                        tr.pending_lane_frames = 0

                    active_slot = next(s for s in slot_list if s[0] == tr.assigned_lane_k)
                    lane_cx, lane_w = active_slot[3], active_slot[4]
                    raw_off = x_m - lane_cx
                    is_changing = abs(vx) > 0.65 or tr.pending_lane_frames > 0
                    clamped_off = raw_off if is_changing else max(-0.46 * lane_w, min(0.46 * lane_w, raw_off))
                    if tr.smooth_x_m is None:
                        tr.smooth_lane_offset = clamped_off
                    else:
                        tr.smooth_lane_offset = 0.76 * tr.smooth_lane_offset + 0.24 * clamped_off
                    bias = 1.0 if is_changing else 0.65
                    target_x = lane_cx + bias * tr.smooth_lane_offset
                    if tr.smooth_x_m is None:
                        tr.smooth_x_m = target_x
                    else:
                        tr.smooth_x_m = 0.70 * tr.smooth_x_m + 0.30 * target_x
                    x_out = tr.smooth_x_m
                    lane_idx_out = tr.assigned_lane_k

            out_vehicles.append(
                TrackedVehicle(
                    track_id=tr.track_id,
                    vehicle_type=tr.vehicle_type,
                    x_m=x_out,
                    z_m=z_m,
                    vx_mps=vx,
                    vz_mps=vz,
                    yaw_rad=_ego_lane_yaw_at_z(lanes, z_m),
                    confidence=tr.confidence,
                    alpha=tr.alpha,
                    is_lead=is_lead,
                    proximity=prox,
                    box2d=tr.box2d,
                    facing_us=facing_us,
                    lane_index=lane_idx_out,
                )
            )

        return out_vehicles, lead_dist, overall_prox
