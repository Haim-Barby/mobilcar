"""Lap controller (v1.0): one steering law, in metres, for the real car's limits.

Why it replaces the old Controller on the real car (2026-12-08, see docs/ALGORITHM.md):
- The bird's-eye picture is NOT isotropic. Measured on ASG4_OOP's calibrated camera of
  this car: 1100 px/m sideways (matches "10 cm road = 107 px" on the real board) but
  1590 px/m forward, and the bottom row is 4.4 cm ahead of the rear axle. The old code
  treated one pixel as the same length both ways, so its 0.55 s delay prediction moved
  the car ~1.5x too little: every turn started late, and the car ran wide (run 19:16,
  S entry, 2/2 laps).
- The board's bends are tighter (centre radius 5-9 cm) than the car can turn (left lock
  ~15 cm radius). Keeping the line under the car there is physically impossible; the
  car must start the turn early and use the lane. Pure pursuit + patches cannot plan
  that; a short look-ahead search over the car's own motion does.

Each frame:
  1. the detected line (bird px) -> metres in the car frame (rear axle origin, x forward, y left)
     through the measured fisheye mapping (lap.ground_fwd / ground_left, tools/bird_ground_fit.py).
     The dashed centre line is used only for its first `dash_trust_m`; past that the centre comes
     from the edge lines shifted half a lane in metres (far dashes are faint, and the detector
     mixes edge pieces into them). One edge seen: the centre = that edge shifted half a lane.
  2. a line that does not continue the remembered one (at the start: a straight line under the
     car) is re-read from the edge lines (left / right edge, shifted either way); a line still
     too far from the memory is refused (the other leg of a U).
  3. the lines of the last `robust_s` seconds that agree near the car (odometry frame): the
     longest one that the others confirm gives the reach, every point is the median of the
     lines that cover it (one bad frame is outvoted).
  4. where the car will be when this command acts: the commands of the last `latency_s`
     played forward on a bicycle model (measured steer curve, wheelbase, speed in m/s).
  5. rollouts from that pose: a wheel angle per stage (`stage_s`), every combination of the
     stage grids; cost = each wheel's distance past the edge line (squared, summed over the
     steps along the seen length) + the worst moment (`peak_weight`) + a little for changing
     the wheel. The planner counts on `plan_lock_scale` of each lock (the locks are known to
     +-0.5 deg); its full lock is sent as the full lock.
  6. the best first angle -> Wheel % through the measured steer curve.
  Line lost: the last seen line is kept in the odometry frame and followed for `memory_s`,
  then Speed 0 until the line is seen again (REQ-10/11/22/26).

Simulator (tools/sim_matrix.py: ASG4_OOP twin of the car, home board, 0.53 s, measured speed):
24/24 seeds drive the first lap clean, 21/24 two laps (2026-12-08).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config, LapConfig
from .controller import CURVE_LEFT, CURVE_RIGHT, LOST, STOPPED, STRAIGHT, TRACKING, Command, Plan
from .lane_detector import CENTER, EDGES, ONE_EDGE, Detection

DT = 0.04          # rollout step, s


@dataclass
class _Mem:
    pts: np.ndarray       # centre line in the odometry frame, metres
    t: float


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class LapController:
    """Drop-in for Controller (update / reset / last_speed) when lap.enabled."""

    def __init__(self, cfg: Config, bird_width: int, bird_height: int):
        self.full = cfg
        self.cfg: LapConfig = cfg.lap
        self.ccfg = cfg.controller           # steer_curve lives there (measured)
        self.w = bird_width
        self.h = bird_height
        curve = self.ccfg.steer_curve or [[0.0, -16.3], [50.0, 0.0], [100.0, 20.1]]
        self._cw = np.array([float(p[0]) for p in curve])
        self._ca = np.array([float(p[1]) for p in curve])
        self.cmd_left_lock = float(-self._ca[0])
        self.cmd_right_lock = float(self._ca[-1])
        k = float(self.cfg.plan_lock_scale)
        f = float(self.cfg.max_lock_frac)
        self.no_full_lock = f < 1.0
        if self.no_full_lock:                            # never at the lock: plan and send at most f of it
            k = min(k, f)
        self.left_lock = self.cmd_left_lock * k          # what the planner counts on
        self.right_lock = self.cmd_right_lock * k
        n = max(3, int(self.cfg.angle_steps))
        self.grid_deg = np.unique(np.concatenate([
            np.linspace(-self.left_lock, 0.0, n // 2 + 1), np.linspace(0.0, self.right_lock, n // 2 + 1)]))

        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.last_wheel = 50.0
        self.last_speed = 0.0
        self.last_angle = 0.0
        self.last_t: float | None = None
        self.side = 0                   # held turn side: -1 left, +1 right, 0 none
        self.side_count = 0             # frames the release / switch condition has held
        self.plan_v: float | None = None
        self.want_angle = 0.0
        self.cmd_hist: list[tuple[float, float, float]] = []    # (t, angle deg, v m/s)
        self.odo = np.zeros(3)          # x, y, heading of the car NOW (commands acted so far)
        self.odo_t: float | None = None
        self.mem: _Mem | None = None
        self.lost_since: float | None = None
        self.stopped = False
        self.good = 0
        self.t_start: float | None = None
        self.jumps = 0
        self.half_lane_m = float(self.cfg.half_lane_m)
        self.motion_sample = None
        self.speed_samples = []
        self.measured_speed = None
        self.last_path: np.ndarray | None = None
        self.hist: list[tuple[float, np.ndarray]] = []      # (t, seen line in the odo frame)

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _cubic(a: np.ndarray, b: np.ndarray, coef) -> np.ndarray:
        terms = [a ** i * b ** j for i in range(4) for j in range(4) if i + j <= 3]
        return np.asarray(coef, float) @ np.vstack(terms)

    def bird_to_car(self, pts: np.ndarray) -> np.ndarray:
        """Bird px (x right, y down; car at the bottom middle) -> metres (x fwd, y left) from the rear axle.
        With lap.ground_fwd / ground_left (tools/bird_ground_fit.py): the measured fisheye mapping;
        else the linear scales."""
        c = self.cfg
        p = np.asarray(pts, float).reshape(-1, 2)
        if c.ground_fwd and c.ground_left:
            a, b = p[:, 0] / self.w - 0.5, 1.0 - p[:, 1] / self.h
            return np.column_stack([self._cubic(a, b, c.ground_fwd), self._cubic(a, b, c.ground_left)])
        fwd = (self.h - p[:, 1]) / c.px_per_m_fwd + c.bottom_ahead_m
        left = -(p[:, 0] - self.w / 2.0) / c.px_per_m_side
        return np.column_stack([fwd, left])

    def car_to_bird(self, pts: np.ndarray) -> np.ndarray:
        c = self.cfg
        p = np.asarray(pts, float).reshape(-1, 2)
        if c.bird_x and c.bird_y:
            a, b = p[:, 0] / 0.5, p[:, 1] / 0.2
            return np.column_stack([self._cubic(a, b, c.bird_x), self._cubic(a, b, c.bird_y)])
        x = self.w / 2.0 - p[:, 1] * c.px_per_m_side
        y = self.h - (p[:, 0] - c.bottom_ahead_m) * c.px_per_m_fwd
        return np.column_stack([x, y])

    def angle_to_wheel(self, deg: float) -> float:
        """Planned wheel angle -> Wheel %: the planner's locks map to the full locks."""
        deg = float(np.clip(deg, -self.left_lock, self.right_lock))
        if self.no_full_lock:
            return float(np.interp(deg, self._ca, self._cw))
        if deg < 0.0:
            deg *= self.cmd_left_lock / max(self.left_lock, 1e-6)
        else:
            deg *= self.cmd_right_lock / max(self.right_lock, 1e-6)
        return float(np.interp(deg, self._ca, self._cw))

    def speed_mps(self, speed_pct: float) -> float:
        c = self.cfg
        if speed_pct <= c.dead_pct:
            return 0.0
        base = c.mps_at_speed if self.measured_speed is None else self.measured_speed
        return base * min(1.5, (speed_pct - c.dead_pct) / max(c.speed - c.dead_pct, 1e-6))

    def observe_ground_motion(self, motion, t):
        self.motion_sample = None
        self.speed_samples = [(ti, v) for ti, v in self.speed_samples if t - ti <= 0.45]
        if motion is not None and self.odo_t is not None:
            dx, dy, yaw, dt = motion
            if abs(t - self.odo_t - dt) < 1e-4:
                self.motion_sample = (t, dx, dy, yaw)
                if self.last_speed > self.cfg.dead_pct:
                    self.speed_samples.append((t, dx / dt))
        self.measured_speed = None
        if len(self.speed_samples) >= 4:
            nominal = self.cfg.mps_at_speed
            v = np.median([sample for _, sample in self.speed_samples])
            self.measured_speed = float(np.clip(v, 0.45 * nominal, 1.6 * nominal))

    def observe_speed(self, v_px, t) -> None:
        """Pipeline hook (controller.measure_speed): not used here. The camera speed meter reads
        0.03-0.11 m/s for a true 0.10 in the sim's bends, too rough for the delay prediction."""

    # ------------------------------------------------------------------ motion
    @staticmethod
    def _step(pose: np.ndarray, deg: float, v: float, dt: float, wb: float) -> np.ndarray:
        x, y, th = pose
        dth = -v * math.tan(math.radians(deg)) / wb * dt       # + deg = right = clockwise
        thm = th + 0.5 * dth
        return np.array([x + v * dt * math.cos(thm), y + v * dt * math.sin(thm), th + dth])

    def _advance_odo(self, t: float) -> None:
        """Move the odometry pose to time t with the commands that have ACTED by then
        (a command issued at ti acts from ti + latency_s)."""
        c = self.cfg
        if self.odo_t is None:
            self.odo_t = t
            return
        t0, t1 = self.odo_t, t
        if t1 <= t0:
            return
        if self.motion_sample is not None and self.motion_sample[0] == t:
            _, dx, dy, yaw = self.motion_sample
            self.odo[:2] = self._from_frame([[dx, dy]], self.odo)[0]
            self.odo[2] += yaw
            self.odo_t = t
            return
        acts = [(ti + c.latency_s, a, v) for ti, a, v in self.cmd_hist]
        cur_a, cur_v = 0.0, 0.0
        for ta, a, v in acts:
            if ta <= t0:
                cur_a, cur_v = a, v
        bounds = [t0] + [ta for ta, _, _ in acts if t0 < ta < t1] + [t1]
        k = 0
        for a0, b0 in zip(bounds[:-1], bounds[1:]):
            for ta, a, v in acts:
                if ta <= a0:
                    cur_a, cur_v = a, v
            n = max(1, int(math.ceil((b0 - a0) / 0.02)))
            for _ in range(n):
                self.odo = self._step(self.odo, cur_a, cur_v, (b0 - a0) / n, c.wheelbase_m)
            k += 1
        self.odo_t = t1

    def _predict(self, t: float) -> np.ndarray:
        """Pose (in the frame of the car NOW = the camera's view) when a command sent now acts:
        the commands still in flight are played forward."""
        c = self.cfg
        pose = np.zeros(3)
        t_end = t + c.latency_s
        acts = [(ti + c.latency_s, a, v) for ti, a, v in self.cmd_hist]
        cur_a, cur_v = 0.0, 0.0
        for ta, a, v in acts:
            if ta <= t:
                cur_a, cur_v = a, v
        bounds = [t] + [ta for ta, _, _ in acts if t < ta < t_end] + [t_end]
        for a0, b0 in zip(bounds[:-1], bounds[1:]):
            for ta, a, v in acts:
                if ta <= a0:
                    cur_a, cur_v = a, v
            n = max(1, int(math.ceil((b0 - a0) / 0.02)))
            for _ in range(n):
                pose = self._step(pose, cur_a, cur_v, (b0 - a0) / n, c.wheelbase_m)
        return pose

    @staticmethod
    def _to_frame(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """Points in a frame -> the frame of a car at `pose` in it."""
        x, y, th = pose
        d = np.asarray(pts, float) - np.array([x, y])
        ct, st = math.cos(th), math.sin(th)
        return np.column_stack([d[:, 0] * ct + d[:, 1] * st, -d[:, 0] * st + d[:, 1] * ct])

    @staticmethod
    def _from_frame(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
        x, y, th = pose
        p = np.asarray(pts, float)
        ct, st = math.cos(th), math.sin(th)
        return np.column_stack([x + p[:, 0] * ct - p[:, 1] * st, y + p[:, 0] * st + p[:, 1] * ct])

    # ------------------------------------------------------------------ planning
    @staticmethod
    def _extend_arc(pts: np.ndarray, length: float, k_max: float, tail: float = 0.06) -> np.ndarray:
        """Continue a line past its end with the curvature of its last `tail` metres
        (|k| <= k_max; k_max 0 = straight): a bend that leaves the picture goes on bending."""
        d = np.diff(pts, axis=0)
        L = np.hypot(d[:, 0], d[:, 1])
        s = np.concatenate([[0.0], np.cumsum(L)])
        if s[-1] < 0.01:
            return pts
        s0 = max(0.0, s[-1] - tail)
        i0 = int(np.searchsorted(s, s0))
        i0 = min(i0, len(pts) - 2)
        hd = np.unwrap(np.arctan2(d[i0:, 1], d[i0:, 0]))
        span = s[-1] - s[i0]
        k = float((hd[-1] - hd[0]) / span) if (len(hd) >= 2 and span > 0.02) else 0.0
        k = float(np.clip(k, -k_max, k_max)) if k_max > 0.0 else 0.0
        th = float(hd[-1])
        out = [pts[-1]]
        step = 0.01
        x, y = pts[-1]
        for _ in range(int(length / step)):
            th += k * step
            x, y = x + step * math.cos(th), y + step * math.sin(th)
            out.append((x, y))
        return np.vstack([pts, np.array(out[1:])])

    @staticmethod
    def _densify(pts: np.ndarray, step: float = 0.005, extend: float = 0.0, k_max: float = 0.0) -> np.ndarray:
        d = np.diff(pts, axis=0)
        L = np.hypot(d[:, 0], d[:, 1])
        keep = np.concatenate([[True], L > 1e-4])
        pts = pts[keep]
        if len(pts) < 2:
            return pts
        if extend > 0.0:
            pts = LapController._extend_arc(pts, extend, k_max)
        d = np.diff(pts, axis=0)
        L = np.hypot(d[:, 0], d[:, 1])
        s = np.concatenate([[0.0], np.cumsum(L)])
        ss = np.arange(0.0, s[-1] + 1e-9, step)
        if s[-1] - ss[-1] > 0.2 * step:
            ss = np.append(ss, s[-1])          # keep the true end (a memory must not shrink frame by frame)
        return np.column_stack([np.interp(ss, s, pts[:, 0]), np.interp(ss, s, pts[:, 1])])

    def _clip_from_car(self, path: np.ndarray) -> np.ndarray:
        """The part of the line from the point nearest to the car onwards (the car's own
        stretch: a line that folds back near the car is not followed backwards)."""
        d = np.hypot(path[:, 0], path[:, 1])
        near = np.flatnonzero(d < 0.12)
        i0 = int(near[np.argmin(d[near])]) if len(near) else int(np.argmin(d))
        return path[i0:]

    # distance map of the centre line: car frame x -0.10 .. 0.70 m, y -0.40 .. 0.40 m
    GRID_RES = 0.0025
    GRID_X0, GRID_Y0 = -0.10, -0.40
    GRID_NX, GRID_NY = 320, 320

    def _distance_map(self, dense: np.ndarray) -> np.ndarray:
        r = self.GRID_RES
        img = np.full((self.GRID_NY, self.GRID_NX), 255, np.uint8)
        px = np.round((dense[:, 0] - self.GRID_X0) / r).astype(np.int32)
        py = np.round((dense[:, 1] - self.GRID_Y0) / r).astype(np.int32)
        cv2.polylines(img, [np.column_stack([px, py]).reshape(-1, 1, 2)], False, 0, 1)
        return cv2.distanceTransform(img, cv2.DIST_L2, 5) * r

    def _lookup(self, dmap: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance to the line at car-frame points (any shape); 0.2 m outside the map."""
        r = self.GRID_RES
        shp = np.shape(x)
        mx = ((np.asarray(x, np.float32) - self.GRID_X0) / r).reshape(-1, shp[-1] if len(shp) else 1)
        my = ((np.asarray(y, np.float32) - self.GRID_Y0) / r).reshape(mx.shape)
        out = cv2.remap(dmap.astype(np.float32, copy=False), mx, my, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.2)
        return out.reshape(shp).astype(float)

    def _stage_grids(self) -> list[np.ndarray]:
        """Wheel-angle grids of the rollout stages (coarser later)."""
        out = []
        for n in [self.cfg.angle_steps] + [int(v) for v in self.cfg.stage_steps]:
            n = max(3, int(n))
            out.append(np.unique(np.concatenate([np.linspace(-self.left_lock, 0.0, n // 2 + 1),
                                                 np.linspace(0.0, self.right_lock, n // 2 + 1)])))
        return out

    def plan(self, path: np.ndarray) -> tuple[float, np.ndarray]:
        """Best wheel angle (deg) now for a centre line in the frame of the car at the moment the
        command acts; and the best rollout (car frame) for drawing.
        Rollouts: a wheel angle per stage (lap.stage_s boundaries), every combination of the stage grids.
        Cost per step: center_weight * (car middle off the line)^2 + edge_weight * (each wheel past
        half_lane - wheel_margin_m from the line)^2, counted only while the car is still on the part
        of the line that was seen (the extension past its end only guides, with extend_weight)."""
        c = self.cfg
        known = float(np.sum(np.hypot(*np.diff(path, axis=0).T))) if len(path) >= 2 else 0.0
        dense = self._densify(path, extend=c.extend_m, k_max=c.extend_k_max)
        if len(dense) < 2:
            return self.last_angle, np.zeros((0, 2))
        dmap = self._distance_map(dense)
        v = max(self.plan_v if self.plan_v is not None else self.speed_mps(c.speed), 0.03)
        n = int(round(c.horizon_s / DT))
        bounds = [int(round(b / DT)) for b in c.stage_s if 0.0 < b < c.horizon_s] + [n]
        grids = self._stage_grids()[:len(bounds)]
        mesh = np.meshgrid(*grids, indexing="ij")
        angs = [g.ravel() for g in mesh]
        m = len(angs[0])
        ks = [-np.tan(np.radians(a)) / c.wheelbase_m for a in angs]
        wb, ht = c.wheelbase_m, 0.5 * c.track_m
        lim = max(self.half_lane_m - c.wheel_margin_m, 0.005)
        # all rollouts first (cheap), then one distance lookup for every counted step
        kstep = np.empty((n, m))
        stage = 0
        for i in range(n):
            while i >= bounds[stage]:
                stage += 1
            kstep[i] = ks[stage]
        dth = kstep * v * DT
        th = np.cumsum(dth, axis=0)
        thm = th - 0.5 * dth
        x = np.cumsum(v * DT * np.cos(thm), axis=0)
        y = np.cumsum(v * DT * np.sin(thm), axis=0)
        ct, st = np.cos(th), np.sin(th)
        mid = wb * c.eval_point_frac
        xs, ys = x + mid * ct, y + mid * st
        w = np.where(v * DT * (np.arange(n) + 1) <= known, 1.0, c.extend_weight)
        use = np.flatnonzero(w > 0.0)
        cost = np.zeros(m)
        peak = np.zeros(m)
        wsum = float(w[use].sum())
        if len(use):
            xu, yu, cu, su, wu = x[use], y[use], ct[use], st[use], w[use][:, None]
            px = [xs[use]]
            py = [ys[use]]
            for fa in (0.0, wb):
                for sd in (-ht, ht):
                    px.append(xu + fa * cu - sd * su)
                    py.append(yu + fa * su + sd * cu)
            d = self._lookup(dmap, np.stack(px), np.stack(py))          # (5, steps, rollouts)
            pen = np.maximum(d[1:] - lim, 0.0)
            step = c.center_weight * d[0] ** 2 + c.edge_weight * (pen ** 2).sum(axis=0)
            cost = (wu * step).sum(axis=0)
            peak = pen.max(axis=(0, 1))
        cost /= max(wsum, 1e-9)
        cost += c.peak_weight * peak ** 2
        cost += c.change_weight * ((angs[0] - self.last_angle) / 20.0) ** 2 * 1e-4
        for a0, a1 in zip(angs[:-1], angs[1:]):
            cost += c.second_change_weight * ((a1 - a0) / 20.0) ** 2 * 1e-4
        j = int(np.argmin(cost))
        self.want_angle = float(angs[0][j])          # the planner's own choice, before the direction hold
        if self.cfg.turn_hold:
            self._update_side(self.want_angle)
            if self.side != 0:                       # held turn: the wheel now stays on that side (or straight)
                cm = np.where(angs[0] * self.side >= 0.0, cost, np.inf)
                j = int(np.argmin(cm))
        best = np.column_stack([xs[:, j], ys[:, j]])
        return float(angs[0][j]), best

    @staticmethod
    def _offset_left(pts: np.ndarray, d: float) -> np.ndarray:
        """Shift a polyline (car frame, metres) by d to its left (d < 0: right), along its normals."""
        q = np.asarray(pts, float)
        if len(q) < 2:
            return q
        tng = np.gradient(q, axis=0)
        n = np.hypot(tng[:, 0], tng[:, 1])
        n[n < 1e-9] = 1.0
        nrm = np.column_stack([-tng[:, 1], tng[:, 0]]) / n[:, None]
        return q + d * nrm

    def _centre_from_one_edge(self, det: Detection, mem_now: np.ndarray | None = None) -> np.ndarray | None:
        """ONE_EDGE: the centre line from the one line seen, shifted by the half lane in METRES
        (the detector shifts it by pixels in the stretched, fisheye bird view: up to 2 cm off in a bend).
        The detector may have taken the dashed centre line, or the other edge, for this edge: with a
        remembered line, the reading (left edge / right edge / centre itself) that continues it best wins."""
        if det.left_measured and det.left_pts is not None and len(det.left_pts) >= 2:
            edge, side = self.bird_to_car(np.asarray(det.left_pts, float)), -1.0     # centre is to its right
        elif det.right_measured and det.right_pts is not None and len(det.right_pts) >= 2:
            edge, side = self.bird_to_car(np.asarray(det.right_pts, float)), 1.0     # centre is to its left
        else:
            return None
        if edge[-1, 0] < edge[0, 0]:
            edge = edge[::-1]
        e = self._densify(edge, step=0.01)
        if len(e) < 2:
            return None
        hl = self.half_lane_m
        cands = [self._offset_left(e, side * hl)]
        if mem_now is not None and self.cfg.edge_reinterpret:
            cands += [self._offset_left(e, -side * hl), e]
            scores = [self._mismatch(q, mem_now) for q in cands]
            return cands[int(np.argmin(scores))]
        return cands[0]

    def _extend_with_edges(self, centre: np.ndarray, det: Detection) -> np.ndarray:
        """A bend's centre line often ends in the picture before its outer edge line does: continue
        the centre with that edge (shifted half a lane, metres) if the two meet at the centre's end."""
        c = self.cfg
        cen = self._densify(centre, step=0.01)
        if len(cen) < 2:
            return centre
        best = cen
        for pts, measured, side in ((det.left_pts, det.left_measured, -1.0), (det.right_pts, det.right_measured, 1.0)):
            if not measured or pts is None or len(pts) < 2:
                continue
            e = self.bird_to_car(np.asarray(pts, float))
            if e[-1, 0] < e[0, 0]:
                e = e[::-1]
            e = self._densify(e, step=0.01)
            if len(e) < 3:
                continue
            q = self._offset_left(e, side * self.half_lane_m)
            d = np.hypot(q[:, 0] - cen[-1, 0], q[:, 1] - cen[-1, 1])
            j = int(np.argmin(d))
            if d[j] > c.edge_join_m or j >= len(q) - 2:
                continue
            ext = np.vstack([cen, q[j + 1:]])
            if len(ext) > len(best):
                best = ext
        return best

    def _edge_centres(self, det: Detection) -> list[np.ndarray]:
        """Centre-line candidates from each measured edge line (metres, offset half a lane inwards)."""
        out = []
        for pts, measured, side in ((det.left_pts, det.left_measured, -1.0), (det.right_pts, det.right_measured, 1.0)):
            if not measured or pts is None or len(pts) < 2:
                continue
            e = self.bird_to_car(np.asarray(pts, float))
            if e[-1, 0] < e[0, 0]:
                e = e[::-1]
            e = self._densify(e, step=0.01)
            if len(e) >= 3:
                out.append(self._offset_left(e, side * self.half_lane_m))
        return out

    def _trust_near_dashes(self, centre: np.ndarray, det: Detection) -> np.ndarray:
        """The detected centre line up to dash_trust_m, then the edge-derived centre (the one that reaches
        farthest; where both edges give one, their mean). No edge line joins: the whole line is kept."""
        c = self.cfg
        cen = self._densify(centre, step=0.01)
        cands = self._edge_centres(det)
        if len(cen) < 2 or not cands:
            return centre
        L = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(cen, axis=0).T))])
        near = cen[L <= c.dash_trust_m]
        if len(near) < 2:
            near = cen[:2]
        best, best_len = None, 0.0
        for q in cands:
            d = np.hypot(q[:, 0] - near[-1, 0], q[:, 1] - near[-1, 1])
            j = int(np.argmin(d))
            if d[j] > c.edge_join_m or j >= len(q) - 2:
                continue
            tail = q[j + 1:]
            if len(tail) * 0.01 > best_len:
                best, best_len = tail, len(tail) * 0.01
        if best is None:
            return centre
        if len(cands) == 2:
            other = cands[0] if best is not cands[0][-len(best):] else cands[1]
            for q in cands:
                dd = np.sqrt(((best[:, None, :] - q[None, :, :]) ** 2).sum(-1))
                jj = dd.argmin(axis=1)
                dmin = dd[np.arange(len(best)), jj]
                if np.all(dmin < 1e-9):
                    continue                      # the same candidate
                use = dmin < 0.015
                best = best.copy()
                best[use] = 0.5 * (best[use] + q[jj[use]])
        return np.vstack([near, best])

    def _near_mismatch(self, a: np.ndarray, b: np.ndarray, near_m: float = 0.10) -> float:
        L = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
        q = a[L <= near_m]
        if len(q) == 0:
            return 1.0
        d = np.sqrt(((q[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(axis=1)
        return float(np.median(d))

    def _robust_line(self, seen: np.ndarray, pose_now: np.ndarray, t: float) -> np.ndarray:
        """Median of the recent lines (odo frame) that agree with this frame's line near the car."""
        c = self.cfg
        cur = self._densify(seen, step=0.01)
        if len(cur) < 2:
            return seen
        cur_o = self._from_frame(cur, pose_now)
        self.hist = [(ti, q) for ti, q in self.hist if t - ti <= c.robust_s]
        self.hist.append((t, cur_o))
        lines = [q for _, q in self.hist if len(q) >= 2 and self._near_mismatch(cur_o, q) <= c.robust_gate_m]
        if len(lines) <= 1:
            return seen
        # base = the longest line (the reach) among those at least half of whose points another recent
        # line confirms (a bad frame's long, bent tail is not confirmed)
        tol = 2.0 * c.robust_gate_m + 0.01
        cands = []
        for q in lines:
            ok = np.zeros(len(q), bool)
            for o in lines:
                if o is not q:
                    ok |= np.sqrt(((q[:, None, :] - o[None, :, :]) ** 2).sum(-1)).min(axis=1) <= tol
            if ok.mean() >= 0.5:
                cands.append(q)
        base = max(cands or lines, key=len)
        # trust the part of the base that at least one other line (or this frame) also covers... and its reach
        out = base.copy()
        stacks = [[p] for p in base]
        for q in lines:
            if q is base:
                continue
            d = np.sqrt(((base[:, None, :] - q[None, :, :]) ** 2).sum(-1))
            j = d.argmin(axis=1)
            dm = d[np.arange(len(base)), j]
            inside = (j > 0) & (j < len(q) - 1) & (dm <= 2.0 * c.robust_gate_m + 0.01)
            for i in np.flatnonzero(inside):
                stacks[i].append(q[j[i]])
        for i, st in enumerate(stacks):
            if len(st) >= 2:
                out[i] = np.median(np.array(st), axis=0)
        return self._to_frame(out, pose_now)

    def _learn_half_lane(self, det: Detection, centre: np.ndarray) -> None:
        """Both edge lines seen: the half lane in metres (slowly, within limits)."""
        c = self.cfg
        ds = []
        for pts in (det.left_pts, det.right_pts):
            if pts is None or len(pts) < 2:
                return
            e = self.bird_to_car(np.asarray(pts, float))
            e = e[e[:, 0] < 0.30]
            if len(e) == 0:
                return
            d = np.sqrt(((e[:, None, :] - self._densify(centre)[None, :, :]) ** 2).sum(-1)).min(axis=1)
            ds.append(float(np.median(d)))
        hw = 0.5 * (ds[0] + ds[1])
        if 0.03 <= hw <= 0.07:
            self.half_lane_m += 0.1 * (hw - self.half_lane_m)

    def _join_memory(self, seen: np.ndarray, mem: np.ndarray) -> np.ndarray:
        """Keep the remembered line past the end of the newly seen one (the camera saw it a moment
        ago and now looks elsewhere, as in a bend). The new line is trusted as far as it agrees with
        the memory (within accumulate_join_m); where it leaves the memory while the memory goes on
        further (a short, bent tail seen at the picture's side), the memory's continuation wins."""
        c = self.cfg
        q = self._densify(seen, step=0.01)
        m = self._densify(mem, step=0.01)
        if len(q) < 2 or len(m) < 3:
            return seen
        d = np.sqrt(((q[:, None, :] - m[None, :, :]) ** 2).sum(-1))
        jn = d.argmin(axis=1)
        dn = d[np.arange(len(q)), jn]
        ok = dn <= c.accumulate_join_m
        if not ok[0]:
            return seen
        k = len(q) - 1 if ok.all() else int(np.argmin(ok)) - 1      # last agreeing point of the prefix
        jk = int(jn[k])
        if jk >= len(m) - 2:
            return seen                                              # the new line goes past the memory
        new_tail = (len(q) - 1 - k) * 0.01
        mem_tail = (len(m) - 1 - jk) * 0.01
        if k < len(q) - 1 and mem_tail <= new_tail:
            return seen                                              # it disagrees but sees further: new line
        out = np.vstack([q[:k + 1], m[jk + 1:]])
        s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(out, axis=0).T))])
        return out[s_ <= c.accumulate_max_m]

    def _mismatch(self, seen: np.ndarray, mem: np.ndarray) -> float:
        """Median distance of the near part of a seen line from the remembered line (metres)."""
        c = self.cfg
        m = self._clip_from_car(self._densify(mem, extend=0.15))
        if len(m) < 2:
            return 0.0
        q = self._densify(seen)
        if len(q) == 0:
            return 0.0
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        q = q[s <= c.jump_check_m]
        d = np.sqrt(((q[:, None, :] - m[None, :, :]) ** 2).sum(-1)).min(axis=1)
        return float(np.median(d))

    def _continues(self, seen: np.ndarray, mem: np.ndarray) -> bool:
        return self._mismatch(seen, mem) <= self.cfg.jump_m

    def _measured_line(self, det: Detection) -> np.ndarray | None:
        """Measured dashes own their full visible arc. Only extend beyond their last point."""
        if det.source == CENTER:
            pts = det.dash_pts if det.dash_pts is not None else det.path_pts
            if pts is not None and len(pts) >= 2:
                centre = self.bird_to_car(pts)
                return self._extend_with_edges(centre, det)
        if det.source == EDGES and det.left_measured and det.right_measured:
            if det.path_pts is not None and len(det.path_pts) >= 2:
                centre = self.bird_to_car(det.path_pts)
                self._learn_half_lane(det, centre)
                return centre
        if det.source == ONE_EDGE and det.left_measured != det.right_measured:
            return self._centre_from_one_edge(det)
        return None

    def _filtered_line(self, det, mem_now, pose_now, t):
        c = self.cfg
        seen = None
        if det.found and det.source == ONE_EDGE and c.metric_edge_offset:
            seen = self._centre_from_one_edge(det, mem_now)
        if seen is not None:
            pass
        elif det.found and det.path_pts is not None and len(det.path_pts) >= 2:
            seen = self.bird_to_car(np.asarray(det.path_pts, float))
            if det.source == EDGES:
                self._learn_half_lane(det, seen)
        elif det.found and det.poly is not None:
            ys = np.linspace(float(max(det.visible_top, det.support_top)), float(self.h - 1), 24)
            seen = self.bird_to_car(np.column_stack([np.polyval(det.poly, ys), ys]))
        alt = False
        if seen is not None and c.edge_alternatives:
            ref = mem_now if mem_now is not None else np.column_stack([np.linspace(0.0, 0.15, 16), np.zeros(16)])
            if not self._continues(seen, ref):
                best, best_d = None, c.jump_m
                for pts, measured in ((det.left_pts, det.left_measured), (det.right_pts, det.right_measured)):
                    if not measured or pts is None or len(pts) < 2:
                        continue
                    e = self.bird_to_car(np.asarray(pts, float))
                    if e[-1, 0] < e[0, 0]:
                        e = e[::-1]
                    e = self._densify(e, step=0.01)
                    if len(e) < 3:
                        continue
                    for sd in (-1.0, 1.0):
                        q = self._offset_left(e, sd * self.half_lane_m)
                        d = self._mismatch(q, ref)
                        if d <= best_d:
                            best, best_d = q, d
                if best is not None:
                    seen, alt = best, True
        if alt:
            pass
        elif seen is not None and c.dash_trust_m > 0.0 and det.source in (CENTER, EDGES):
            seen = self._trust_near_dashes(seen, det)
        elif seen is not None and c.edge_extend and det.source in (CENTER, EDGES):
            seen = self._extend_with_edges(seen, det)
        if seen is not None and c.robust_s > 0.0:
            seen = self._robust_line(seen, pose_now, t)
        if seen is not None and mem_now is not None and not self._continues(seen, mem_now):
            self.jumps += 1
            seen = None                      # a different line (other leg of a U, a far line)
        return seen

    # ------------------------------------------------------------------ main step
    def update(self, det: Detection, t: float, obstacles=None) -> Command:
        c = self.cfg
        if self.t_start is None:
            self.t_start = t
        self._advance_odo(t)
        pose_now = self.odo.copy()
        path_now = None
        state = TRACKING
        seen = None
        mem_now = None
        if self.mem is not None and t - self.mem.t <= c.memory_s:
            mem_now = self._to_frame(self.mem.pts, pose_now)
        if c.measured_cue_priority:
            seen = self._measured_line(det)
        else:
            seen = self._filtered_line(det, mem_now, pose_now, t)
        if seen is not None:
            if c.accumulate and not c.measured_cue_priority and mem_now is not None:
                seen = self._join_memory(seen, mem_now)
            path_now = seen
            self.mem = _Mem(self._from_frame(seen, pose_now), t)
            self.lost_since = None
        else:
            if self.lost_since is None:
                self.lost_since = t
            if mem_now is not None:
                path_now = mem_now
                state = LOST
            else:
                self.stopped = True

        self.last_path = path_now

        if self.stopped:
            if path_now is not None and det.found:
                self.good += 1
                if self.good >= c.resume_frames:
                    self.stopped = False
                    self.good = 0
            if self.stopped:
                return self._emit(t, self.last_angle, 0.0, STOPPED, det, None, None, None)

        speed, self.plan_v = self._speed_now(t)
        pose = self._predict(t)
        path = self._to_frame(path_now, pose)
        path = self._clip_from_car(path)
        angle, roll = self.plan(path)
        look_bird = None
        roll_bird = None
        if len(roll):
            roll_now = self._from_frame(roll, pose)              # car-now frame
            roll_bird = self.car_to_bird(roll_now)
            look_bird = tuple(roll_bird[min(len(roll_bird) - 1, len(roll_bird) // 2)])
        plan = self._plan_info(path_now)
        return self._emit(t, angle, speed, state, det, plan, look_bird, roll_bird)

    def _update_side(self, want: float) -> None:
        """Turn direction hold, on the planner's own choice `want` (deg, + = right):
        enter when it turns at least turn_hold_enter_deg to a side; switch sides only when it wants the
        other side (that much) turn_hold_frames frames in a row; release when it wants about straight
        (under turn_hold_straight_deg) that long. Short left-right flips are ignored."""
        c = self.cfg
        n = max(1, int(c.turn_hold_frames))
        if self.side == 0:
            if abs(want) >= c.turn_hold_enter_deg:
                self.side = 1 if want > 0 else -1
            self.side_count = 0
            return
        other = want * self.side <= -c.turn_hold_enter_deg
        straight = abs(want) < c.turn_hold_straight_deg
        if other or straight:
            self.side_count += 1
            if self.side_count >= n:
                self.side = (1 if want > 0 else -1) if other else 0
                self.side_count = 0
        else:
            self.side_count = 0

    def _speed_now(self, t: float) -> tuple[float, float]:
        """Speed % to send now and the speed (m/s) the planner counts on."""
        c = self.cfg
        if not (c.corner_slow and abs(self.last_angle) >= c.corner_slow_deg):
            return float(c.speed), self.speed_mps(c.speed)
        v = self.speed_mps(c.corner_speed)
        duty = float(np.clip(c.corner_duty, 0.0, 1.0))
        if c.corner_mps > 0.0:                    # measured speed in the slow turn
            v, duty_v = c.corner_mps, 1.0
        else:
            duty_v = duty
        if duty >= 1.0:
            return float(c.corner_speed), v
        period = max(c.pulse_period_s, 0.04)
        on = (t % period) < duty * period
        return (float(c.corner_speed) if on else 0.0), v * duty_v

    def _plan_info(self, path: np.ndarray | None) -> Plan | None:
        """Heading change of the seen line within 0.3 m (for the overlay text only)."""
        if path is None or len(path) < 3:
            return None
        d = self._densify(path)
        if len(d) < 3:
            return None
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(d, axis=0).T))])
        hd = np.unwrap(np.arctan2(np.diff(d[:, 1]), np.diff(d[:, 0])))
        k = int(np.searchsorted(s, min(0.30, s[-1]))) - 1
        k = max(1, min(k, len(hd) - 1))
        curve = -math.degrees(float(hd[k] - hd[0]))          # + = right
        sev = float(np.clip((abs(curve) - 7.0) / 21.0, 0.0, 1.0))
        ahead = STRAIGHT if sev == 0.0 else (CURVE_RIGHT if curve > 0 else CURVE_LEFT)
        return Plan(curve, ahead, sev)

    def _emit(self, t, angle, speed, state, det, plan, look, roll) -> Command:
        c = self.cfg
        angle = float(np.clip(angle, -self.left_lock, self.right_lock))
        if c.wheel_rate_deg_s > 0.0 and self.last_t is not None:
            step = c.wheel_rate_deg_s * max(t - self.last_t, 0.0)
            angle = float(np.clip(angle, self.last_angle - step, self.last_angle + step))
        self.last_t = t
        wheel = self.angle_to_wheel(angle)
        self.last_angle = angle
        self.last_wheel, self.last_speed = wheel, speed
        v_hist = self.speed_mps(speed)
        if self.plan_v is not None and state != STOPPED and c.corner_slow and abs(self.last_angle) >= c.corner_slow_deg:
            v_hist = self.plan_v              # pulsing: the car moves at the average speed
        self.cmd_hist.append((t, self.last_angle, v_hist))
        keep = t - c.latency_s - 1.0
        while len(self.cmd_hist) > 2 and self.cmd_hist[1][0] < keep:
            self.cmd_hist.pop(0)
        return Command(wheel, speed, state, look, plan, None, "NONE", roll)
