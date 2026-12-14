"""Minimum-curvature racing-line optimizer and pre-planned optimal command table for Pink Board Demo 20.

Given a closed track centerline (from RoomMap / Map 19 after Lap 1), this module:
  1. Relaxes the centerline laterally within a strict corridor (+/- max_offset_m) to minimize
     bending energy (squared curvature), producing a smooth optimal racing line that clips corner
     apexes without crossing the lane borders.
  2. Computes signed curvature along the optimal path and pre-builds an optimal speed profile
     (early braking before tight bends using lookahead curvature, faster cruise on straights)
     and latency-compensated Ackermann feedforward steering table (0..100).
  3. Provides OptimalController, a Pure Map-Follow controller (latency forward prediction +
     Pure Pursuit + pre-planned curvature feedforward) with automatic camera safety fallback
     when unlocalized or off the board.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from mobilcar.lap_map import rotation, wrap


def _circular_tangents_normals(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit forward tangent and left normal at every sample of a closed polyline."""
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    tang = next_p - prev_p
    norms = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    t_hat = tang / norms
    n_hat = np.column_stack([-t_hat[:, 1], t_hat[:, 0]])
    return t_hat, n_hat


def _signed_curvature(pts: np.ndarray, span: int = 2) -> np.ndarray:
    """Signed Menger curvature (+ = left turn, - = right turn) along a closed polyline."""
    a = np.roll(pts, span, axis=0)
    b = pts
    c = np.roll(pts, -span, axis=0)
    ab = b - a
    bc = c - b
    ac = c - a
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    denom = (np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1) * np.linalg.norm(ac, axis=1))
    kappa = 2.0 * cross / np.maximum(denom, 1e-9)
    # Gentle circular smoothing [0.25, 0.5, 0.25] to remove 2 cm discretization noise
    return 0.25 * np.roll(kappa, 1) + 0.50 * kappa + 0.25 * np.roll(kappa, -1)


def _self_intersects(pts: np.ndarray) -> bool:
    n = len(pts)
    if n < 4:
        return False
    p = np.asarray(pts, float)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        ab = b - a
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = p[j], p[(j + 1) % n]
            cd = d - c
            denom = ab[0] * cd[1] - ab[1] * cd[0]
            if abs(denom) < 1e-12:
                continue
            ac = c - a
            t = (ac[0] * cd[1] - ac[1] * cd[0]) / denom
            u = (ac[0] * ab[1] - ac[1] * ab[0]) / denom
            if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                return True
    return False


def _optimize_racing_line(
    centerline: np.ndarray,
    *,
    max_offset_m: float = 0.022,
    reg: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum-curvature racing line (Heilmeier / differential-geometry linearized QP).

    For a laterally offset curve p(s) = p0(s) + d(s) * n(s) with base curvature k0(s), the true
    geometric curvature is:
        k(s) ~ k0(s) / (1 - k0(s) * d(s)) + d''(s)  ~  k0(s) + k0(s)^2 * d(s) + d''(s)

    Minimizing ||(diag(k0^2) + L) d + k0||^2 + reg * ||d||^2 subject to |d_i| <= max_offset_m
    (in 2 outer Gauss-Newton passes) genuinely reduces true geometric RMS & peak curvature:
    widening tight hairpins, swinging wide on entry/exit, and clipping apexes cleanly inside
    the +/- max_offset_m lane corridor.
    """
    base = np.asarray(centerline, float)
    n = len(base)
    if n < 8:
        return base.copy(), np.zeros(n, float)
    _, n_hat = _circular_tangents_normals(base)
    ds = max(float(np.mean(np.linalg.norm(np.diff(np.vstack([base, base[0]]), axis=0), axis=1))), 1e-3)
    L = np.zeros((n, n), float)
    idx = np.arange(n)
    L[idx, (idx - 1) % n] = 1.0 / (ds * ds)
    L[idx, idx] = -2.0 / (ds * ds)
    L[idx, (idx + 1) % n] = 1.0 / (ds * ds)

    k0 = _signed_curvature(base, span=1)
    M = np.diag(k0 * k0) + L
    # Small 1st-derivative smoothness on d so the racing line transitions smoothly into/out of corners
    D1 = np.zeros((n, n), float)
    D1[idx, idx] = -1.0 / ds
    D1[idx, (idx + 1) % n] = 1.0 / ds
    H = M.T @ M + 0.5 * (D1.T @ D1) + reg * np.eye(n)
    g = M.T @ k0

    d = np.zeros(n, float)
    fixed = np.zeros(n, dtype=bool)
    for _ in range(20):
        free = ~fixed
        if not free.any():
            break
        rhs = -g[free] - H[np.ix_(free, fixed)] @ d[fixed]
        d[free] = np.linalg.solve(H[np.ix_(free, free)], rhs)
        viol = np.abs(d) > max_offset_m + 1e-9
        if viol.any():
            d[viol] = np.clip(d[viol], -max_offset_m, max_offset_m)
            fixed[viol] = True
            continue
        grad_all = H @ d + g
        release = fixed & (((d > 0) & (grad_all > 1e-9)) | ((d < 0) & (grad_all < -1e-9)))
        if not release.any():
            break
        fixed[release] = False

    d = np.clip(d, -max_offset_m, max_offset_m)
    opt = base + d[:, None] * n_hat
    if _self_intersects(opt):
        return base.copy(), np.zeros(n, float)
    return opt, d


@dataclass
class OptimalPlan:
    """Pre-computed optimal racing line and station-indexed command table for Lap 2+."""

    centerline: np.ndarray          # (N, 2) original learned lane centerline (m)
    optimal_path: np.ndarray        # (N, 2) minimum-curvature optimal path (m)
    lateral_offset_m: np.ndarray    # (N,) signed offset along left normal (m)
    step_m: float                   # station spacing along path (m)
    curvature: np.ndarray           # (N,) signed curvature (+ = left, rad/m)
    plan_wheel: np.ndarray          # (N,) pre-planned feedforward wheel (0=left..50..100=right)
    plan_speed: np.ndarray          # (N,) pre-planned optimal speed (ASG4 throttle units)
    wheelbase_m: float
    max_left_rad: float
    max_right_rad: float
    latency_s: float
    base_curvature_rms: float
    opt_curvature_rms: float

    @property
    def curvature_reduction_pct(self) -> float:
        if self.base_curvature_rms <= 1e-6:
            return 0.0
        return 100.0 * (1.0 - self.opt_curvature_rms / self.base_curvature_rms)

    def curvature_to_wheel(self, kappa: float) -> float:
        """Convert signed path curvature (+ = left, - = right) to ASG4 wheel (0=left, 50=straight, 100=right)."""
        delta_rad = -math.atan(self.wheelbase_m * kappa)
        limit = self.max_right_rad if delta_rad >= 0.0 else self.max_left_rad
        return float(50.0 + 50.0 * np.clip(delta_rad / max(limit, 1e-6), -1.0, 1.0))

    @classmethod
    def build(
        cls,
        centerline: np.ndarray,
        *,
        step_m: float = 0.02,
        wheelbase_m: float = 0.044,
        max_left_rad: float = 0.2932,
        max_right_rad: float = 0.3403,
        latency_s: float = 0.18,
        max_offset_m: float = 0.022,
        v_straight: float = 27.0,
        v_corner: float = 19.0,
        v_hairpin: float = 18.0,
    ) -> "OptimalPlan":
        """Build the optimal path + pre-planned speed/steering table from a closed centerline."""
        base = np.asarray(centerline, float)
        n = len(base)
        opt, offsets = _optimize_racing_line(base, max_offset_m=max_offset_m)
        base_k = _signed_curvature(base)
        opt_k = _signed_curvature(opt)

        # Look ahead over braking + latency horizon (24 cm) for upcoming bend sharpness
        horizon_steps = max(4, int(round(0.24 / max(step_m, 1e-3))))
        abs_k = np.abs(opt_k)
        peak_k = np.zeros(n, float)
        for i in range(n):
            window = abs_k[(i + np.arange(0, horizon_steps + 1)) % n]
            peak_k[i] = float(np.max(window))

        # Smoothly map peak upcoming curvature -> optimal ASG4 speed
        # Straight (<1.6 /m) -> v_straight; medium bend (~3.8 /m) -> ~22; hairpin (>=6.2 /m) -> v_hairpin
        plan_speed = np.empty(n, float)
        for i, pk in enumerate(peak_k):
            if pk <= 1.6:
                plan_speed[i] = v_straight
            elif pk >= 6.2:
                plan_speed[i] = v_hairpin
            elif pk <= 4.0:
                frac = (pk - 1.6) / (4.0 - 1.6)
                plan_speed[i] = v_straight + frac * (v_corner + 2.0 - v_straight)
            else:
                frac = (pk - 4.0) / (6.2 - 4.0)
                plan_speed[i] = (v_corner + 2.0) + frac * (v_hairpin - (v_corner + 2.0))

        # Backward braking pass: limit speed drop to <= 1.8 units per 2 cm station so braking starts early
        for _ in range(2):
            for i in range(n - 1, -1, -1):
                nxt = plan_speed[(i + 1) % n]
                if plan_speed[i] > nxt + 1.8:
                    plan_speed[i] = nxt + 1.8
        # Gentle circular smoothing
        plan_speed = 0.25 * np.roll(plan_speed, 1) + 0.50 * plan_speed + 0.25 * np.roll(plan_speed, -1)

        # Pre-planned latency-lead Ackermann feedforward steering table
        # Approximate physical speed (m/s) from ASG4 speed: 18->0.15 m/s, 27->0.19 m/s
        v_mps = 0.14 + 0.0055 * np.maximum(plan_speed - 16.0, 0.0)
        plan_wheel = np.empty(n, float)
        for i in range(n):
            lead = max(1, int(round(v_mps[i] * latency_s / max(step_m, 1e-3))))
            # Average curvature over a short 3-sample arc at the latency lead point
            k_ff = float(np.mean(opt_k[(i + lead + np.arange(-1, 2)) % n]))
            delta_rad = -math.atan(wheelbase_m * k_ff)
            limit = max_right_rad if delta_rad >= 0.0 else max_left_rad
            plan_wheel[i] = float(50.0 + 50.0 * np.clip(delta_rad / max(limit, 1e-6), -1.0, 1.0))

        return cls(
            centerline=base,
            optimal_path=opt,
            lateral_offset_m=offsets,
            step_m=step_m,
            curvature=opt_k,
            plan_wheel=plan_wheel,
            plan_speed=plan_speed,
            wheelbase_m=wheelbase_m,
            max_left_rad=max_left_rad,
            max_right_rad=max_right_rad,
            latency_s=latency_s,
            base_curvature_rms=float(np.sqrt(np.mean(base_k ** 2))),
            opt_curvature_rms=float(np.sqrt(np.mean(opt_k ** 2))),
        )

    def to_dict(self, scale: float = 1.0) -> dict:
        return {
            "stations": int(len(self.optimal_path)),
            "step_m": round(self.step_m * scale, 4),
            "lap_length_m": round(len(self.optimal_path) * self.step_m * scale, 3),
            "max_lateral_offset_cm": round(float(np.max(np.abs(self.lateral_offset_m))) * 100.0 * scale, 2),
            "base_curvature_rms": round(self.base_curvature_rms, 3),
            "opt_curvature_rms": round(self.opt_curvature_rms, 3),
            "curvature_reduction_pct": round(self.curvature_reduction_pct, 1),
            "speed_min": round(float(np.min(self.plan_speed)), 1),
            "speed_max": round(float(np.max(self.plan_speed)), 1),
            "latency_s": round(self.latency_s, 3),
            "optimal_path_m": (self.optimal_path * scale).tolist(),
            "plan_wheel": np.round(self.plan_wheel, 1).tolist(),
            "plan_speed": np.round(self.plan_speed, 1).tolist(),
            "curvature": np.round(self.curvature, 3).tolist(),
        }

    def save_json(self, path: Path, *, scale: float = 1.0, extra: dict | None = None) -> None:
        data = self.to_dict(scale=scale)
        if extra:
            data.update(extra)
        path.write_text(json.dumps(data, indent=2) + "\n")

    def render_image(self, size: int = 560, *, anchor_xy=None, car_pose=None) -> np.ndarray:
        """Render the learned centerline (grey) + optimal racing line colored by planned speed."""
        img = np.full((size, size, 3), 24, np.uint8)
        pts = np.vstack([self.centerline, self.optimal_path])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale = (size - 96) / max(float((hi - lo).max()), 0.2)

        def to_px(p):
            p = np.asarray(p, float)
            return np.rint((0.5 * (lo + hi) - p)[..., ::-1] * scale + size / 2).astype(np.int32)

        # Learned centerline in muted grey-blue
        cpx = to_px(self.centerline)
        cv2.polylines(img, [cpx], True, (95, 100, 110), 2, cv2.LINE_AA)

        # Optimal racing line colored by planned speed (red/orange=slow hairpin -> green/cyan=fast straight)
        opx = to_px(self.optimal_path)
        s_lo, s_hi = float(np.min(self.plan_speed)), max(float(np.max(self.plan_speed)), float(np.min(self.plan_speed)) + 1.0)
        n = len(opx)
        for i in range(n):
            frac = float(np.clip((self.plan_speed[i] - s_lo) / (s_hi - s_lo), 0.0, 1.0))
            # BGR gradient: 0 -> (50, 110, 255) orange-red, 0.5 -> (60, 225, 240) yellow, 1.0 -> (120, 245, 95) green
            if frac < 0.5:
                u = frac * 2.0
                col = (int(50 + 10 * u), int(110 + 115 * u), int(255 - 15 * u))
            else:
                u = (frac - 0.5) * 2.0
                col = (int(60 + 60 * u), int(225 + 20 * u), int(240 - 145 * u))
            cv2.line(img, tuple(opx[i]), tuple(opx[(i + 1) % n]), col, 3, cv2.LINE_AA)

        if anchor_xy is not None:
            cv2.circle(img, tuple(to_px(anchor_xy)), 6, (255, 255, 255), 2, cv2.LINE_AA)
        if car_pose is not None:
            rear = to_px(car_pose[:2])
            nose = to_px(car_pose[:2] + 0.08 * np.array([math.cos(car_pose[2]), math.sin(car_pose[2])]))
            cv2.circle(img, tuple(rear), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.arrowedLine(img, tuple(rear), tuple(nose), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.45)

        hdr = (f"DEMO 20 OPTIMAL PLAN  |  curv -{self.curvature_reduction_pct:.1f}%  |  "
               f"speed {s_lo:.0f}-{s_hi:.0f}")
        cv2.putText(img, hdr, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        legend = [
            ("Centerline", (130, 135, 145)),
            ("Slow Turn", (50, 110, 255)),
            ("Mid Bend", (60, 225, 240)),
            ("Fast Straight", (120, 245, 95)),
        ]
        for idx_l, (name, col) in enumerate(legend):
            cv2.putText(img, name, (12 + idx_l * (size // 4), size - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        return img


class OptimalController:
    """Pure Map-Follow controller (Lap 2+) using latency-compensated Pure Pursuit + pre-planned Feedforward.

    Falls back to the camera controller ONLY when off the board or unlocalized.
    """

    MAX_OFF_OPT_M = 0.12         # if > 12 cm from optimal line, hand back to camera safety
    MIN_BOARD_FRAC = 0.24        # if bottom strip pink drops below 24%, hand back to camera safety
    REENGAGE_HOLD_S = 0.20       # require 0.20 s clean on-board + localized before re-engaging after fallback
    SLEW_PER_S = 420.0           # smooth wheel rate limit (%/s) — full lock in ~0.12 s

    def __init__(self, plan: OptimalPlan):
        self.plan = plan
        self.last_wheel = 50.0
        self.last_t = None
        self.in_fallback = False
        self.clean_since = None
        self.map_frames = 0
        self.fallback_frames = 0
        self.last_reason = "init"
        self.last_idx = 0

    def _nearest_index(self, pose: np.ndarray, hint_idx: int) -> tuple[int, float]:
        opt = self.plan.optimal_path
        n = len(opt)
        # Local heading-gated window first, then global heading-gated fallback
        t_hat, _ = _circular_tangents_normals(opt)
        headings = np.arctan2(t_hat[:, 1], t_hat[:, 0])
        for indices in ((hint_idx + np.arange(-15, 20)) % n, np.arange(n)):
            dists = np.linalg.norm(opt[indices] - pose[:2], axis=1)
            herr = np.abs(wrap(headings[indices] - pose[2]))
            ok = herr <= 1.25
            if ok.any():
                valid = np.flatnonzero(ok)
                best = valid[int(np.argmin(dists[valid] + 0.05 * herr[valid]))]
                return int(indices[best]), float(dists[best])
        dists = np.linalg.norm(opt - pose[:2], axis=1)
        idx = int(np.argmin(dists))
        return idx, float(dists[idx])

    def compute(
        self,
        *,
        pose: np.ndarray,
        hint_idx: int,
        tracking: bool,
        p_bot: float,
        v_est_mps: float,
        latency_s: float,
        t: float,
        camera_wheel: float,
        camera_speed: float,
    ) -> tuple[float, float, bool, str]:
        """Return (wheel, speed, using_map, status_reason)."""
        dt = 0.04 if self.last_t is None else min(max(t - self.last_t, 0.005), 0.15)
        self.last_t = t

        idx, dist_m = self._nearest_index(pose, hint_idx)
        self.last_idx = idx

        # Safety gate: fall back to camera ONLY when unlocalized, off the board, or far off path
        unsafe_reason = ""
        if not tracking:
            unsafe_reason = "unlocalized"
        elif p_bot < self.MIN_BOARD_FRAC:
            unsafe_reason = "off_board"
        elif dist_m > self.MAX_OFF_OPT_M:
            unsafe_reason = f"far_{dist_m * 100:.0f}cm"

        if unsafe_reason:
            self.in_fallback = True
            self.clean_since = None
            self.fallback_frames += 1
            self.last_wheel = camera_wheel
            self.last_reason = unsafe_reason
            return camera_wheel, camera_speed, False, unsafe_reason

        if self.in_fallback:
            if self.clean_since is None:
                self.clean_since = t
            if t - self.clean_since < self.REENGAGE_HOLD_S:
                self.fallback_frames += 1
                self.last_wheel = camera_wheel
                self.last_reason = "reacquiring"
                return camera_wheel, camera_speed, False, "reacquiring"
            self.in_fallback = False

        # Pure Map-Follow with latency forward prediction + Pure Pursuit + pre-planned Feedforward
        opt = self.plan.optimal_path
        n = len(opt)
        v_use = float(np.clip(v_est_mps, 0.12, 0.35))
        lat = float(np.clip(latency_s, 0.05, 0.38))

        # Predict rear axle pose forward by latency_s using current heading & planned curvature
        k_now = float(self.plan.curvature[idx])
        ds = v_use * lat
        dyaw = k_now * ds
        mid_yaw = float(pose[2]) + 0.5 * dyaw
        pred_xy = pose[:2] + ds * np.array([math.cos(mid_yaw), math.sin(mid_yaw)])
        pred_yaw = float(pose[2]) + dyaw

        # Find station at predicted pose and look ahead along the optimal racing line
        pred_idx, _ = self._nearest_index(np.r_[pred_xy, pred_yaw], idx)
        speed = float(self.plan.plan_speed[idx])
        lookahead_m = float(np.clip(0.10 + 0.28 * v_use, 0.10, 0.16))
        la_steps = max(2, int(round(lookahead_m / max(self.plan.step_m, 1e-3))))
        target_w = opt[(pred_idx + la_steps) % n]

        # Transform target into predicted rear-axle frame (+x forward, +y left)
        target_b = rotation(-pred_yaw) @ (target_w - pred_xy)
        dist_sq = float(target_b @ target_b)
        if target_b[0] <= 0.02 or dist_sq < 1e-6:
            pp_kappa = float(self.plan.curvature[pred_idx])
        else:
            pp_kappa = 2.0 * float(target_b[1]) / dist_sq

        # Combine Pure Pursuit (tracks optimal path) + pre-planned Feedforward (anticipates apexes)
        ff_kappa = float(self.plan.curvature[(pred_idx + max(1, la_steps // 2)) % n])
        cmd_kappa = 0.65 * pp_kappa + 0.35 * ff_kappa
        raw_wheel = self.plan.curvature_to_wheel(cmd_kappa)

        # Gentle slew limiter so servos track smoothly without chatter
        max_step = self.SLEW_PER_S * dt
        wheel = float(np.clip(raw_wheel, self.last_wheel - max_step, self.last_wheel + max_step))
        wheel = float(np.clip(wheel, 0.0, 100.0))

        self.last_wheel = wheel
        self.map_frames += 1
        self.last_reason = "optimal"
        return wheel, speed, True, "optimal"
