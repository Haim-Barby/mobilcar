"""Control: single-point Pure Pursuit + gentle PD, look-ahead speed planning,
simple line-lost / turn continuation, and obstacle avoidance within lane bounds.

REQ-07 Wheel 0-100 (50 = straight, >50 = right) for every processed frame.
REQ-08 Speed 0-100, forward only.
REQ-10 line lost -> Speed = 50% of pre-loss Speed (or slow creep when turning).
REQ-22 line lost -> keep the last Wheel (last known direction).
REQ-11 line lost longer than timeout -> Speed 0.
REQ-26 after a stop, drive again only after resume_frames consecutive frames
       with a confident cue (center line or both edge lines).
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .config import ControllerConfig
from .lane_detector import (
    CENTER,
    EDGES,
    ONE_EDGE,
    MEMORY,
    Detection,
    closest_on_polyline,
    poly_to_polyline,
    polyline_arc_lengths,
    polyline_at_car_dist,
    polyline_offset,
    polyline_sample_at_arc,
)

if TYPE_CHECKING:
    from .obstacle_detector import Obstacle

TRACKING, LOST, STOPPED = "tracking", "lost", "stopped"
STRAIGHT, CURVE_LEFT, CURVE_RIGHT = "STRAIGHT", "CURVE L", "CURVE R"
AVOID_NONE, AVOID_LEFT, AVOID_RIGHT, AVOID_RETURN, AVOID_STOP = (
    "NONE", "PASS_LEFT", "PASS_RIGHT", "RETURN", "OBSTACLE_STOP",
)


@dataclass
class Plan:
    """What the controller sees ahead (far zone)."""
    curve_deg: float = 0.0          # heading change ahead (+ = right)
    ahead: str = STRAIGHT           # STRAIGHT, CURVE L, or CURVE R
    severity: float = 0.0           # 0 = straight .. 1 = sharp curve
    curve_dist_frac: float = 1.0    # distance to where bend starts (/ bird height)
    visible_frac: float = 1.0       # visible road fraction (0..1)
    far_y: float = 0.0              # bird's-eye row of far point
    speed_plan: float = 0.0         # speed allowed by look-ahead
    far_pt: tuple[float, float] | None = None


@dataclass
class Command:
    wheel: float                 # 0..100, 50 = straight
    speed: float                 # 0..100, forward only
    state: str                   # TRACKING, LOST, or STOPPED
    lookahead: tuple[float, float] | None = None
    plan: Plan | None = None
    target_poly: np.ndarray | None = None
    avoid_state: str = AVOID_NONE
    target_pts: np.ndarray | None = None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lost_timeout(cfg: ControllerConfig, speed: float) -> float:
    """REQ-11 timeout in seconds for a given Speed (%)."""
    if speed <= 0:
        return cfg.lost_timeout_max_s
    t = cfg.lost_timeout_base_s * (cfg.lost_timeout_ref_speed / speed)
    return clamp(t, cfg.lost_timeout_min_s, cfg.lost_timeout_max_s)


def planned_speed(c: ControllerConfig, severity: float, dist_frac: float, visible_frac: float) -> float:
    """Unified look-ahead speed law: full speed on a long visible straight,
    braking smoothly before a sharp or close curve."""
    top = c.speed_curve_min + (c.speed_straight_max - c.speed_curve_min) * \
        clamp(visible_frac / max(c.min_visible_frac, 1e-6), 0.0, 1.0)
    closeness = 1.0 - 0.6 * clamp(dist_frac / max(c.brake_distance_frac, 1e-6), 0.0, 1.0)
    return top - (top - c.speed_curve_min) * severity * closeness


def heading_deg(poly: np.ndarray, y: float) -> float:
    """Direction of polynomial x = f(y) at row y, degrees from straight ahead (+ = right)."""
    a, b, _ = poly
    return math.degrees(math.atan(-(2.0 * a * y + b)))


class Controller:
    def __init__(self, cfg: ControllerConfig, bird_width: int, bird_height: int):
        self.cfg = cfg
        self.w = bird_width
        self.h = bird_height
        self.reset()

    def reset(self) -> None:
        self.last_wheel: float = 50.0
        self.last_speed: float = 0.0
        self.prev_offset: float | None = None
        self.d_offset_ema: float = 0.0
        self.prev_t: float | None = None
        self.t_start: float | None = None
        self.ever_tracked: bool = False
        self.curve_ema: float | None = None
        # Single clean line-lost state
        self.lost_since: float | None = None
        self.lost_ref_speed: float = 0.0
        self.lost_in_turn: bool = False
        self.last_turn_dir: int = 0     # -1 left, +1 right, 0 straight (from last seen line/turn)
        # corner hold (v0.7d): last sharp curve seen on the center line, and the hold itself
        self._sharp_seen: tuple[int, float, float] | None = None   # (dir, deg, t)
        self._hold: dict | None = None
        self._exit_frames = 0
        self._lost_turn_dir: int = 0
        # v0.8 S-switch: recent qualifying frames (dir per frame, 0 = none) and the switch itself
        self.pp_offset: float = 0.0
        self.pp_lat: float = 0.0        # v0.11: line x at the car's nearest point - car x
        self.pp_heading: float = 0.0    # v0.11: line heading over the next 60 px, deg (+ = right)
        self._lk_released: dict[int, bool] = {-1: False, 1: False}
        self._lk_count: dict[int, int] = {-1: 0, 1: 0}
        self._last_pause_t: float | None = None
        self._s_hits: list[int] = []
        self._s_switch: dict | None = None
        self._s_curves: list[tuple[float, float]] = []  # (t, curve deg) of recent center-line frames
        self._s_close_run: tuple[int, int] = (0, 0)  # (dir, frames in a row) of a close sharp curve
        self._s_pause_until: float | None = None   # v0.9: Speed 0 until then (s_switch_pause_s)
        self._hold_arm: tuple[int, int] = (0, 0)   # (dir, consecutive frames) for corner_hold_arm_frames
        self._pp_src: str = CENTER        # v0.14: source of the detection Pure Pursuit is steering on
        self.inside_commit: float = 0.0    # v0.14: lock fraction forced this frame (0 = none)
        # v0.15 S-exit slow: the current hold at a lock, and the pulse window
        self._sx_hold: tuple[int, float, float] = (0, 0.0, 0.0)   # (dir, since, last seen)
        self._sx: dict | None = None    # {"dir", "start", "until", "turned"}
        self.s_exit_pulsing: bool = False
        self._plans: list[Plan] = []     # v0.16: the last plans (plan_median_frames)
        self.ff_info: dict = {}          # v2.0 ff_steer: the last frame's terms (debug / overlay)
        self._ff_straight_since: float | None = None
        self._ff_slow_t0: float | None = None
        self._ff_slow_last: float | None = None
        self._ff_hits: int = 0
        self._ff_turn: tuple[float, float] | None = None   # (k_up, t) of the last turn seen
        self._ff_edge: bool = False      # near the lane's edge (ff_inside_max_m, with hysteresis)
        self.ff_slowing: bool = False
        self.stopped: bool = False
        self.good_frames: int = 0
        # Latency compensation / dead reckoning (v0.7)
        self.cmd_hist: list[tuple[float, float, float]] = []   # (t issued, wheel, speed)
        self.motion_scale = 1.0          # measured / modelled speed (measure_speed)
        self.trim = 0.0                  # learned steering trim, linear wheel % (trim_rate)
        self.measured_speed: float | None = None
        self._scale_t: float | None = None
        self.mem_pts: np.ndarray | None = None   # last seen path (bird frame of the camera at mem_t)
        self.mem_t: float = 0.0
        # Obstacle avoidance state
        self.avoid_side: int = 0
        self.avoid_shift: float = 0.0
        self.avoid_last_obs_t: float = -1e9
        self.avoid_state: str = AVOID_NONE

    # ---------------------------------------------------------- motion model (v0.7)
    def _speed_px_s(self, speed: float) -> float:
        c = self.cfg
        return self.motion_scale * c.motion_px_s_per_pct * max(0.0, speed - c.motion_dead_pct)

    def observe_speed(self, v_meas: float | None, t: float) -> None:
        """Measured speed (bird px/s) of the car seen in the frame of time t: scale the
        motion model so it drives as fast as the real car (measure_speed)."""
        c = self.cfg
        self.measured_speed = v_meas
        if v_meas is None or not self.cmd_hist:
            return
        t_act = t - c.latency_s
        times = [h[0] for h in self.cmd_hist]
        k = bisect.bisect_right(times, t_act) - 1
        if k < 0:
            return
        recent = [h[2] for h in self.cmd_hist if t_act - 0.8 <= h[0] <= t_act]
        if not recent or max(recent) - min(recent) > 6.0:      # still speeding up / braking
            return
        v_model = c.motion_px_s_per_pct * max(0.0, self.cmd_hist[k][2] - c.motion_dead_pct)
        if v_model < 12.0:
            return
        ratio = min(max(v_meas / v_model, 0.4), 3.0)
        dt = max(t - self._scale_t, 0.0) if self._scale_t is not None else 0.04
        self._scale_t = t
        a = min(1.0, dt / max(c.measure_speed_tau_s, 1e-3))
        self.motion_scale += a * (ratio - self.motion_scale)

    def _lock_deg(self, side: float) -> float:
        """Real steering angle at full lock on that side (side < 0: left)."""
        c = self.cfg
        return c.max_steer_deg * (c.steer_left_scale if side < 0.0 else c.steer_right_scale)

    def _locks_deg(self) -> tuple[float, float]:
        """(left, right) real full-lock angles, both positive."""
        c = self.cfg
        if c.steer_curve:
            return max(-float(c.steer_curve[0][1]), 1.0), max(float(c.steer_curve[-1][1]), 1.0)
        return self._lock_deg(-1.0), self._lock_deg(1.0)

    def _lin_to_wheel(self, w_lin: float) -> float:
        """Linear wheel (50 = straight, 0 / 100 = real lock) -> Wheel % to send, through
        the measured steer_curve. Without a curve: unchanged."""
        c = self.cfg
        if not c.steer_curve:
            return w_lin
        left, right = self._locks_deg()
        ang = (w_lin - 50.0) / 50.0 * (left if w_lin < 50.0 else right)
        cw = [float(p[0]) for p in c.steer_curve]
        ca = [float(p[1]) for p in c.steer_curve]
        return clamp(float(np.interp(ang, ca, cw)), 0.0, 100.0)

    def _wheel_to_lin(self, wheel: float) -> float:
        """Inverse of _lin_to_wheel."""
        c = self.cfg
        if not c.steer_curve:
            return wheel
        left, right = self._locks_deg()
        ang = self._wheel_angle_deg(wheel)
        return 50.0 + 50.0 * ang / (left if ang < 0.0 else right)

    def _wheel_angle_deg(self, wheel: float) -> float:
        """Real wheel angle for a Wheel %: from steer_curve, else steer_center_deg at 50
        and the side's lock at 0 / 100."""
        c = self.cfg
        if c.steer_curve:
            return float(np.interp(wheel, [float(p[0]) for p in c.steer_curve],
                                   [float(p[1]) for p in c.steer_curve]))
        lock = self._lock_deg(wheel - 50.0)
        edge = -lock if wheel < 50.0 else lock
        return c.steer_center_deg + (edge - c.steer_center_deg) * abs(wheel - 50.0) / 50.0

    def _wheel_for_angle(self, delta_deg: float) -> float:
        """Inverse of _wheel_angle_deg (unclamped beyond full lock)."""
        c = self.cfg
        d = delta_deg - c.steer_center_deg
        if d < 0.0:
            span = max(c.max_steer_deg * c.steer_left_scale + c.steer_center_deg, 1.0)
        else:
            span = max(c.max_steer_deg * c.steer_right_scale - c.steer_center_deg, 1.0)
        return 50.0 + 50.0 * d / span

    def _record_cmd(self, t: float, wheel: float, speed: float) -> None:
        self.cmd_hist.append((t, wheel, speed))
        keep = t - (self.cfg.latency_s + max(self.cfg.lost_turn_timeout_s, self.cfg.lost_timeout_max_s) + 1.5)
        while len(self.cmd_hist) > 2 and self.cmd_hist[1][0] < keep:
            self.cmd_hist.pop(0)

    def _cmd_pose(self, t0: float, t1: float) -> tuple[float, float, float]:
        """Motion (dx, dy, dheading_rad) of the car between t0 and t1, in the bird
        frame of t0 (x right, y down, heading 0 = up, + = right), from the commands
        issued in that interval (each one holds until the next). Bicycle model."""
        c = self.cfg
        x = y = th = 0.0
        if t1 <= t0 or not self.cmd_hist:
            return x, y, th
        times = [h[0] for h in self.cmd_hist]
        bounds = [t0] + [ti for ti in times if t0 < ti < t1] + [t1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            k = bisect.bisect_right(times, a) - 1
            if k < 0:
                continue                                  # before the first command: standing still
            _, wheel, speed = self.cmd_hist[k]
            v = self._speed_px_s(speed)
            if v <= 0.0:
                continue
            kappa = math.tan(math.radians(self._wheel_angle_deg(wheel))) / max(c.wheelbase_px, 1.0)
            n = max(1, int(math.ceil((b - a) / 0.02)))
            dt = (b - a) / n
            for _ in range(n):
                dth = kappa * v * dt
                th_mid = th + 0.5 * dth
                x += v * dt * math.sin(th_mid)
                y -= v * dt * math.cos(th_mid)
                th += dth
        return x, y, th

    def _to_pose_frame(self, pts: np.ndarray, pose: tuple[float, float, float]) -> np.ndarray:
        """Bird-frame points -> bird frame of the car at `pose` (car again at (w/2, h), heading up)."""
        x, y, th = pose
        cx, cy = self.w / 2.0, float(self.h)
        rel = np.asarray(pts, float) - np.array([cx + x, cy + y])
        lx = rel[:, 0] * math.cos(th) + rel[:, 1] * math.sin(th)
        fw = rel[:, 0] * math.sin(th) - rel[:, 1] * math.cos(th)
        return np.column_stack([cx + lx, cy - fw])

    def _from_pose_frame(self, pt: tuple[float, float], pose: tuple[float, float, float]) -> tuple[float, float]:
        x, y, th = pose
        cx, cy = self.w / 2.0, float(self.h)
        lx, fw = pt[0] - cx, cy - pt[1]
        return (cx + x + lx * math.cos(th) + fw * math.sin(th),
                cy + y + lx * math.sin(th) - fw * math.cos(th))

    @staticmethod
    def _extend_straight(pts: np.ndarray, length: float) -> np.ndarray:
        """Append a straight piece along the path's last direction."""
        if len(pts) < 2 or length <= 0.0:
            return pts
        end = pts[-1]
        for j in range(len(pts) - 2, -1, -1):
            d = end - pts[j]
            n = float(np.hypot(d[0], d[1]))
            if n >= 8.0:
                u = d / n
                steps = np.arange(1, int(length // 20.0) + 1)[:, None] * 20.0
                return np.vstack([pts, end + steps * u])
        return pts

    # ---------------------------------------------------------- path helpers
    def _path_pts_from(self, det: Detection) -> np.ndarray:
        """Return ordered near->far polyline from Detection (uses path_pts or samples poly)."""
        if det.path_pts is not None and len(det.path_pts) >= 2:
            pts = np.asarray(det.path_pts, dtype=float)
            return self._trim_far_jog(pts) if self.cfg.far_jog_trim else pts
        y_top = float(max(det.visible_top, det.support_top))
        if y_top >= self.h - 20:
            y_top = float(det.visible_top)
        return poly_to_polyline(det.poly, y_top, float(self.h - 1), step_px=18.0)

    def _trim_far_jog(self, pts: np.ndarray) -> np.ndarray:
        """v0.8: cut a straight center line before a sideways jog at its far end: the
        heading leaves the straight by far_jog_min..max_deg and then comes back to within
        far_jog_return_deg of it, or swings past it, within far_jog_max_len, in the last
        far_jog_tail_px of the path (a seam, a far piece joined on). A real curve only
        turns one way and keeps (or eases off to) its new heading, so it is never cut."""
        c = self.cfg
        d = np.diff(pts, axis=0)
        lens = np.hypot(d[:, 0], d[:, 1])
        keep = np.flatnonzero(lens >= 3.0)
        if len(keep) < 4:
            return pts
        ang = np.degrees(np.unwrap(np.arctan2(d[keep, 0], -d[keep, 1])))
        s_all = np.concatenate([[0.0], np.cumsum(lens)])
        s0 = s_all[keep]                                          # arc length where each segment starts
        for j in range(3, len(keep)):
            if s0[j] < c.far_jog_min_s or s_all[-1] - s0[j] > c.far_jog_tail_px:
                continue                                          # too near, or good path goes on after it
            base = ang[j - 1]
            if float(np.ptp(ang[j - 3:j])) > c.far_jog_straight_deg:
                continue                                          # not a straight before it (a curve)
            peak, side = 0.0, 0.0
            for k in range(j, len(keep)):
                if s0[k] - s0[j] > c.far_jog_max_len:
                    break
                dev = float(ang[k] - base)
                if side == 0.0:
                    if abs(dev) >= c.far_jog_min_deg:
                        side = math.copysign(1.0, dev)
                    else:
                        continue
                if dev * side > peak:
                    peak = dev * side
                elif dev * side <= c.far_jog_return_deg:      # back to the old heading, or past it
                    if peak <= c.far_jog_max_deg:
                        return pts[:int(keep[j]) + 1]
                    break
        return pts

    @staticmethod
    def _forward_turn_path(pts: np.ndarray) -> np.ndarray:
        """Keep the entry leg of a folded 180-deg curve so a nearby return leg
        never hijacks the Pure Pursuit lookahead point."""
        if len(pts) < 3:
            return pts
        delta = np.diff(pts, axis=0)
        seg_lens = np.hypot(delta[:, 0], delta[:, 1])
        valid = np.flatnonzero(seg_lens >= 4.0)
        if len(valid) < 2:
            return pts
        angles = np.degrees(np.unwrap(np.arctan2(delta[valid, 0], -delta[valid, 1])))
        turns = np.flatnonzero(np.abs(angles - angles[0]) >= 85.0)
        if len(turns):
            cut = int(valid[int(turns[0])]) + 1
            return pts[:max(2, cut)]
        return pts

    # ---------------------------------------------------------- far zone planning
    def plan_ahead(self, det: Detection, pts: np.ndarray | None = None) -> Plan:
        """Measure the first upcoming bend along the path and compute planned speed."""
        c = self.cfg
        h = self.h
        if pts is None:
            pts = self._path_pts_from(det)
        s_vals = polyline_arc_lengths(pts)
        total_s = float(s_vals[-1])
        s_far_cfg = c.lookahead_far_frac * h
        s_far = min(total_s, s_far_cfg)
        reach = s_far + max(0.0, float(h) - float(pts[0, 1])) + 0.1 * h
        visible_frac = clamp(reach / max(s_far_cfg, 1.0), 0.0, 1.0)

        s_grid = np.linspace(0.0, max(s_far, 1.0), 16)
        angs = np.degrees(np.unwrap(np.radians([polyline_sample_at_arc(pts, float(sv))[2] for sv in s_grid])))
        h_near = float(angs[0])

        # Stop at the first pronounced bend so an S-curve return leg cannot cancel it out
        end = len(angs) - 1
        peak = 0
        for i, angle in enumerate(angs):
            excursion = float(angs[peak] - h_near)
            if (abs(excursion) >= c.curve_straight_deg
                    and (angs[peak] - angle) * np.sign(excursion) >= 2.0 * c.curve_straight_deg):
                end = peak
                break
            if abs(angle - h_near) > abs(excursion):
                peak = i

        h_far = float(angs[end])
        s_far = float(s_grid[end])
        bend = h_far - h_near
        curve = h_far if abs(h_far) >= 25.0 and abs(h_far) > abs(bend) else bend
        if self.curve_ema is not None:
            curve = c.plan_smoothing * self.curve_ema + (1.0 - c.plan_smoothing) * curve
        self.curve_ema = curve

        sev = clamp((abs(curve) - c.curve_straight_deg) / max(c.curve_sharp_deg - c.curve_straight_deg, 1e-6), 0.0, 1.0)
        ahead = STRAIGHT if sev == 0.0 else (CURVE_RIGHT if curve > 0 else CURVE_LEFT)

        dist_frac = 1.0
        if sev > 0.0:
            if abs(h_near) >= 25.0:
                dist_frac = clamp(c.lookahead_near_frac, 0.0, 1.0)
            else:
                for sv, ang in zip(s_grid, angs):
                    if abs(float(ang) - h_near) > c.curve_straight_deg:
                        dist_frac = clamp(float(sv) / h, 0.0, 1.0)
                        break

        fx, fy, _ = polyline_sample_at_arc(pts, s_far)
        speed_plan = planned_speed(c, sev, dist_frac, visible_frac)
        return Plan(curve, ahead, sev, dist_frac, visible_frac, fy, speed_plan, far_pt=(fx, fy))

    # ---------------------------------------------------------- obstacle avoidance
    def _half_envelope(self) -> float:
        return 0.5 * self.cfg.vehicle_width_px + self.cfg.obstacle_safety_margin_px

    def _lane_bounds_at(self, det: Detection, y: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        xc = np.polyval(det.poly, y)
        xl = np.polyval(det.left_poly, y) if det.left_poly is not None else (xc - det.half_lane)
        xr = np.polyval(det.right_poly, y) if det.right_poly is not None else (xc + det.half_lane)
        return xl, xr

    def _blocking_obstacles(self, det: Detection, obstacles: list[Obstacle]) -> list[Obstacle]:
        c = self.cfg
        half_env = self._half_envelope()
        blocking: list[Obstacle] = []
        for obs in obstacles:
            dist_ahead = float(self.h) - obs.bird_y
            if dist_ahead < 0.0 or dist_ahead > c.avoid_detect_dist_px:
                continue
            xc = float(np.polyval(det.poly, obs.bird_y))
            xl, xr = self._lane_bounds_at(det, obs.bird_y)
            if obs.right_x < float(xl) or obs.left_x > float(xr):
                continue
            if obs.right_x >= (xc - half_env) and obs.left_x <= (xc + half_env):
                blocking.append(obs)
        blocking.sort(key=lambda o: -o.bird_y)
        return blocking

    def _evaluate_pass_side(
        self,
        det: Detection,
        obstacles: list[Obstacle],
        primary: Obstacle,
        side: int,
        allow_adjacent: bool,
    ) -> tuple[float, float] | None:
        c = self.cfg
        half_env = self._half_envelope()
        y_obs = primary.bird_y
        dist_ahead = max(1.0, float(self.h) - y_obs)

        y_start = max(float(det.visible_top), y_obs - 0.5 * c.vehicle_length_px)
        ys = np.linspace(y_start, float(self.h - 1), 25)
        xc_ys = np.polyval(det.poly, ys)
        lane_l_ys, lane_r_ys = self._lane_bounds_at(det, ys)

        if allow_adjacent:
            if side < 0:
                if det.outer_left_poly is None:
                    return None
                road_l_ys, road_r_ys = np.polyval(det.outer_left_poly, ys), lane_r_ys
            else:
                if det.outer_right_poly is None:
                    return None
                road_l_ys, road_r_ys = lane_l_ys, np.polyval(det.outer_right_poly, ys)
        else:
            road_l_ys, road_r_ys = lane_l_ys, lane_r_ys

        xc_obs = float(np.polyval(det.poly, y_obs))
        road_l_obs = float(np.interp(y_obs, ys, road_l_ys))
        road_r_obs = float(np.interp(y_obs, ys, road_r_ys))

        if side < 0:
            x_min, x_max = road_l_obs + half_env, primary.left_x - half_env
        else:
            x_min, x_max = primary.right_x + half_env, road_r_obs - half_env
        margin = x_max - x_min
        if margin < 0.0:
            return None

        x_pass = 0.5 * (x_min + x_max)
        shift = x_pass - xc_obs

        lat_needed = abs(x_pass - self.w / 2.0)
        if self.avoid_side != side and lat_needed > 15.0 and (lat_needed / dist_ahead) > c.avoid_max_lateral_slope:
            return None

        path_ys = xc_ys + shift
        if np.any(path_ys - half_env < road_l_ys - 2.0) or np.any(path_ys + half_env > road_r_ys + 2.0):
            return None

        for obs in obstacles:
            if obs.bird_y < y_start or obs.bird_y >= self.h:
                continue
            xp = float(np.polyval(det.poly, obs.bird_y)) + shift
            if not (xp + half_env <= obs.left_x + 1.0 or xp - half_env >= obs.right_x - 1.0):
                return None

        return shift, margin

    def _plan_avoidance(
        self, det: Detection, obstacles: list[Obstacle], t: float
    ) -> tuple[str, float, float | None]:
        """Returns (avoid_state, lateral_shift_px, speed_cap_or_None)."""
        c = self.cfg
        if not c.avoidance_enabled:
            return AVOID_NONE, 0.0, None

        if not det.found or det.poly is None or det.source == MEMORY:
            for obs in obstacles:
                dist_ahead = float(self.h) - obs.bird_y
                if 0.0 <= dist_ahead <= c.avoid_detect_dist_px and (
                    obs.in_path or abs(obs.bird_x - self.w / 2.0) <= self._half_envelope() + 0.5 * obs.width_px
                ):
                    self.avoid_state = AVOID_STOP
                    return AVOID_STOP, 0.0, 0.0
            return AVOID_NONE, 0.0, None

        blocking = self._blocking_obstacles(det, obstacles)
        if blocking:
            primary = blocking[0]
            cand_l = self._evaluate_pass_side(det, obstacles, primary, -1, allow_adjacent=False)
            cand_r = self._evaluate_pass_side(det, obstacles, primary, +1, allow_adjacent=False)
            if cand_l is None and cand_r is None:
                cand_l = self._evaluate_pass_side(det, obstacles, primary, -1, allow_adjacent=True)
                cand_r = self._evaluate_pass_side(det, obstacles, primary, +1, allow_adjacent=True)

            if cand_l is not None and cand_r is not None:
                if self.avoid_side == -1:
                    chosen_side, chosen_shift = -1, cand_l[0]
                elif self.avoid_side == +1:
                    chosen_side, chosen_shift = +1, cand_r[0]
                elif cand_l[1] >= cand_r[1]:
                    chosen_side, chosen_shift = -1, cand_l[0]
                else:
                    chosen_side, chosen_shift = +1, cand_r[0]
            elif cand_l is not None:
                chosen_side, chosen_shift = -1, cand_l[0]
            elif cand_r is not None:
                chosen_side, chosen_shift = +1, cand_r[0]
            else:
                self.avoid_state = AVOID_STOP
                return AVOID_STOP, 0.0, 0.0

            self.avoid_side = chosen_side
            self.avoid_shift = chosen_shift
            self.avoid_last_obs_t = t
            self.avoid_state = AVOID_LEFT if chosen_side < 0 else AVOID_RIGHT
            return self.avoid_state, chosen_shift, c.avoid_speed_max

        if self.avoid_side != 0:
            elapsed = t - self.avoid_last_obs_t
            if elapsed < c.avoid_rear_clear_s:
                state = AVOID_LEFT if self.avoid_side < 0 else AVOID_RIGHT
                self.avoid_state = state
                return state, self.avoid_shift, c.avoid_speed_max
            if elapsed < c.avoid_rear_clear_s + c.avoid_return_s:
                frac = 1.0 - (elapsed - c.avoid_rear_clear_s) / max(c.avoid_return_s, 1e-3)
                self.avoid_state = AVOID_RETURN
                return AVOID_RETURN, self.avoid_shift * clamp(frac, 0.0, 1.0), c.avoid_speed_max
            self.avoid_side = 0
            self.avoid_shift = 0.0
            self.avoid_state = AVOID_NONE

        return AVOID_NONE, 0.0, None

    # ---------------------------------------------------------- steering (near-focused Pure Pursuit + screen-center PD)
    def pure_pursuit(
        self, pts: np.ndarray, dt: float, plan: Plan | None = None
    ) -> tuple[float, tuple[float, float]]:
        """Latest-frame, near-focused Pure Pursuit + screen-center PD.
        Aims to keep the near dashed center line in the middle of the screen (w/2),
        shortens lookahead in curves using the current frame's near bend, modulates
        steering smoothly with speed, and never locks full wheel on straight exits."""
        c = self.cfg
        pts = self._forward_turn_path(pts)
        car_x, car_y = self.w / 2.0, float(self.h)
        s_vals = polyline_arc_lengths(pts)
        total_s = float(s_vals[-1])

        # Nearest waypoint on the latest frame's polyline
        _, _, s_near_arr = closest_on_polyline(np.array([[car_x, car_y]]), pts)
        s_near = float(s_near_arr[0])
        _, _, ang0 = polyline_sample_at_arc(pts, s_near)

        # Latest-frame near curvature (ZERO EMA lag!) over the next ~180 px ahead
        s_check = min(total_s, s_near + 180.0)
        near_angs = [polyline_sample_at_arc(pts, float(sv))[2] for sv in np.linspace(s_near, s_check, 5)]
        near_bend = max(abs((a - ang0 + 180.0) % 360.0 - 180.0) for a in near_angs)
        near_sev = clamp((max(near_bend, abs(ang0)) - c.curve_straight_deg)
                         / max(c.curve_sharp_deg - c.curve_straight_deg, 1e-6), 0.0, 1.0)

        # Speed-coupled lookahead:
        #   - Long enough (~120-145 px) to stay calm on straights and SEE upcoming bends
        #     early enough to overcome RTSP+servo latency
        #   - Gently shorter in curves to stay glued to the dashed center line
        base_ld = c.lookahead_near_frac * self.h
        speed_span = max(c.speed_straight_max - c.speed_curve_min, 1.0)
        speed_frac = clamp((self.last_speed - c.speed_curve_min) / speed_span, 0.0, 1.0)
        ld = base_ld * (0.92 + 0.16 * speed_frac)
        plan_near = 0.0
        if plan is not None and plan.severity > 0.0:
            near_w = clamp(1.0 - max(0.0, plan.curve_dist_frac - 0.12) / 0.35, 0.0, 1.0)
            plan_near = plan.severity * near_w
        curve_k = max(near_sev, plan_near)       # 0 = straight here, 1 = in / at a sharp curve
        if c.curve_lookahead_reduction > 0.0:
            ld *= (1.0 - c.curve_lookahead_reduction * curve_k)
        ld = max(92.0, ld)
        # v0.8 calm straights: look farther on a straight (blends back as a curve nears)
        if c.straight_lookahead_px > 0.0 and plan is not None:
            ld = max(ld, c.straight_lookahead_px - (c.straight_lookahead_px - ld) * curve_k)
        if c.lookahead_time_s > 0.0:
            ld = max(ld, min(self._speed_px_s(self.last_speed) * c.lookahead_time_s, 0.45 * self.h))

        # Pure Pursuit target along the near curve.
        # Ensure we advance meaningfully along the road past s_near even when the first
        # visible dash starts away from the bottom bumper.
        px, py, ang_look = polyline_at_car_dist(pts, car_x, car_y, ld, s_start=s_near)
        if math.hypot(px - pts[0, 0], py - pts[0, 1]) < 0.60 * ld and total_s > s_near + 10.0:
            px, py, ang_look = polyline_sample_at_arc(pts, min(total_s, s_near + 0.75 * ld))
        dx = px - car_x
        dy = max(car_y - py, 24.0)
        ld_act = math.hypot(dx, dy)
        alpha = math.atan2(dx, dy)
        speed_steer_scale = 1.0 - 0.15 * speed_frac * (1.0 - near_sev)
        delta_deg = math.degrees(math.atan2(2.0 * c.wheelbase_px * math.sin(alpha), ld_act)) * c.steer_gain * speed_steer_scale
        if c.steer_curve:
            left, right = self._locks_deg()
            wheel = 50.0 + 50.0 * delta_deg / (left if delta_deg < 0.0 else right)
        elif c.steer_map_real_lock:
            wheel = self._wheel_for_angle(delta_deg)
        else:
            wheel = 50.0 + 50.0 * delta_deg / max(c.max_steer_deg, 1.0)

        # Early curve turn-in & steep heading alignment (zero effect on straights):
        # starts turning just before the apex (dist <= 0.30) to cancel camera/servo
        # latency without cutting corners early on straights.
        turn_in = 0.0
        if abs(ang_look) > 16.0:
            turn_in += math.copysign(0.55 * (abs(ang_look) - 16.0), ang_look)
        if plan is not None and plan.severity > 0.0 and plan.curve_dist_frac <= 0.30:
            closeness = clamp(1.0 - plan.curve_dist_frac / 0.30, 0.0, 1.0)
            turn_in += clamp(0.32 * plan.curve_deg * closeness, -16.0, 16.0)

        # Screen-center error: keep the near dashed line at screen center (x = w/2),
        # while never letting a lateral offset fight an imminent sharp curve.
        x_ctr, _, _ = polyline_sample_at_arc(pts, min(total_s, s_near + min(35.0, 0.30 * ld)))
        offset = clamp(x_ctr - car_x, -65.0, 65.0)
        if self.prev_offset is not None and dt > 0.0:
            raw_d = clamp((offset - self.prev_offset) / dt, -160.0, 160.0)
            self.d_offset_ema = 0.5 * self.d_offset_ema + 0.5 * raw_d
        else:
            self.d_offset_ema = 0.0
        self.prev_offset = offset
        self.pp_offset = offset
        x0, y0, _ = polyline_sample_at_arc(pts, s_near)
        x1, y1, _ = polyline_sample_at_arc(pts, min(total_s, s_near + 60.0))
        self.pp_lat = x0 - car_x
        self.pp_heading = math.degrees(math.atan2(x1 - x0, max(y0 - y1, 1e-6))) if total_s > s_near + 5.0 else 0.0
        self._lane_keep_track()

        bend_dir = ang_look if abs(ang_look) >= 18.0 else (plan.curve_deg if (plan is not None and plan.severity >= 0.4 and plan.curve_dist_frac <= 0.30) else 0.0)
        offset_eff = 0.0 if (abs(bend_dir) >= 18.0 and offset * bend_dir < 0.0) else offset
        commit = self._inside_commit_frac(plan, offset)
        self.inside_commit = commit
        if commit > 0.0:
            offset_eff = 0.0                     # v0.14: the car is inside: no pull out to the line
        tol = c.lane_keep_tol_px
        if tol > 0.0 and abs(offset) > tol and commit == 0.0:
            # v0.10: the line is too far off: it pulls the car back, curve or not
            offset_eff = offset
            if turn_in * offset < 0.0:
                turn_in = 0.0                    # no turning further in, away from the line
            wheel += c.lane_keep_gain * (offset - math.copysign(tol, offset))
        wheel += turn_in
        wheel += c.kp_offset * offset_eff + c.kd_offset * self.d_offset_ema + c.steering_trim

        # v0.7b learned trim: a constant offset from the line on straights (servo not centered)
        if c.trim_rate > 0.0 and dt > 0.0:
            if near_sev == 0.0 and (plan is None or plan.severity == 0.0) and abs(offset) < 40.0:
                self.trim = clamp(self.trim + c.trim_rate * offset * dt, -c.trim_max, c.trim_max)
            wheel += self.trim

        # v0.8 calm straights: a straight never asks for more than 50 +- straight_wheel_cap,
        # so the car comes back to the line at a shallow angle and does not overshoot it in
        # the 0.55 s delay; the cap opens up as a curve nears (curve_k)
        if c.straight_wheel_cap > 0.0 and plan is not None:
            cap = c.straight_wheel_cap + (50.0 - c.straight_wheel_cap) * curve_k
            wheel = clamp(wheel, 50.0 - cap, 50.0 + cap)

        # v0.7b sharp turn: while a curve sharper than sharp_commit_frac of the lock is
        # within reach, never steer toward its outside (run 2026-12-08 00:40, frame 816:
        # Wheel 59 % right in the middle of a 112 deg left turn, because the car was on the
        # inside and the near center line was to its right). The steering toward the
        # inside stays as Pure Pursuit gives it - up to full lock. A minimum steering from
        # the curve alone was tried: it ignores where the car is in the lane and cut corners.
        if c.sharp_commit_frac > 0.0:
            w_req = self._sharp_turn_wheel(pts, s_near, total_s)
            if w_req is not None:
                wheel = min(wheel, w_req) if w_req < 50.0 else max(wheel, w_req)

        # v0.14 inside_commit: at least this much lock the curve's way, never toward its outside
        if commit > 0.0:
            d = -1.0 if plan.curve_deg < 0.0 else 1.0
            floor = 50.0 + d * 50.0 * commit
            wheel = min(wheel, floor) if d < 0.0 else max(wheel, floor)

        return clamp(wheel, 0.0, 100.0), (px, py)

    # ---------------------------------------------------------- v2.0 ff_steer (run 23:20)
    # Car frame in metres: f = forward, r = right, origin at the rear axle; headings and
    # curvatures + = right.
    @staticmethod
    def _cubic(a: np.ndarray, b: np.ndarray, coef) -> np.ndarray:
        terms = [a ** i * b ** j for i in range(4) for j in range(4) if i + j <= 3]
        return np.asarray(coef, float) @ np.vstack(terms)

    def _bird_to_ground(self, pts: np.ndarray) -> np.ndarray:
        """Bird px -> (f, r) metres from the rear axle (measured fisheye mapping if given)."""
        c = self.cfg
        p = np.asarray(pts, float).reshape(-1, 2)
        if c.ff_ground_fwd and c.ff_ground_left:
            a, b = p[:, 0] / self.w - 0.5, 1.0 - p[:, 1] / self.h
            return np.column_stack([self._cubic(a, b, c.ff_ground_fwd), -self._cubic(a, b, c.ff_ground_left)])
        return np.column_stack([(self.h - p[:, 1]) / c.ff_px_per_m_fwd + c.ff_bottom_ahead_m,
                                (p[:, 0] - self.w / 2.0) / c.ff_px_per_m_side])

    def _ff_lock_deg(self, side: float) -> float:
        return self.cfg.ff_lock_left_deg if side < 0.0 else self.cfg.ff_lock_right_deg

    def _kappa_lock(self, side: float) -> float:
        """Curvature (1/m) the car drives at full lock on that side (side < 0: left)."""
        return math.tan(math.radians(self._ff_lock_deg(side))) / max(self.cfg.ff_wheelbase_m, 1e-3)

    def _ff_mps(self, speed: float) -> float:
        c = self.cfg
        if speed <= c.ff_dead_pct:
            return 0.0
        return c.ff_mps_at_50 * min(1.6, (speed - c.ff_dead_pct) / max(50.0 - c.ff_dead_pct, 1e-6))

    def _ff_angle_of_wheel(self, wheel: float) -> float:
        """Real wheel angle (deg, + = right) of a sent Wheel %: through the linear wheel, a share of
        the measured lock on that side."""
        lin = self._wheel_to_lin(wheel) - self.trim
        frac = clamp((lin - 50.0) / 50.0, -1.0, 1.0)
        return frac * self._ff_lock_deg(frac)

    def _ff_pose(self, t0: float, t1: float) -> tuple[float, float, float]:
        """Motion (df, dr, dheading rad) of the car between t0 and t1 from the sent commands
        (bicycle model in metres, measured locks and pace)."""
        c = self.cfg
        f = r = h = 0.0
        if t1 <= t0 or not self.cmd_hist:
            return f, r, h
        times = [x[0] for x in self.cmd_hist]
        bounds = [t0] + [ti for ti in times if t0 < ti < t1] + [t1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            k = bisect.bisect_right(times, a) - 1
            if k < 0:
                continue
            _, wheel, speed = self.cmd_hist[k]
            v = self._ff_mps(speed)
            if v <= 0.0:
                continue
            kap = math.tan(math.radians(self._ff_angle_of_wheel(wheel))) / max(c.ff_wheelbase_m, 1e-3)
            n = max(1, int(math.ceil((b - a) / 0.02)))
            dt = (b - a) / n
            for _ in range(n):
                hm = h + 0.5 * kap * v * dt
                f += v * dt * math.cos(hm)
                r += v * dt * math.sin(hm)
                h += kap * v * dt
        return f, r, h

    @staticmethod
    def _kappa_between(s: np.ndarray, th: np.ndarray, s1: float, s2: float) -> float:
        """Mean curvature (+ = right) of the line between arc s1 and s2."""
        s1, s2 = max(s1, 0.0), min(s2, float(s[-1]))
        if s2 - s1 < 0.6 * 0.02:
            return 0.0
        return float((np.interp(s2, s, th) - np.interp(s1, s, th)) / (s2 - s1))

    def _ff_steer(self, pts: np.ndarray, dt: float, t_frame: float, t: float,
                  extend_m: float = 0.0) -> tuple[float, tuple[float, float]]:
        """Linear wheel for the line `pts` (bird px of the frame of time t_frame), and the bird
        point aimed at (drawn on the picture). The line goes to ground metres and into the frame of
        the car now (motion since the frame from the sent commands); then pursuit of the point
        ff_pursuit_m / ff_pursuit_long_m along the line. It never steers to the outside of a turn coming within
        ff_turn_ahead_m (unless the car is leaving the lane on the inside). Also measures the line's
        curvature ahead for the speed (ff_info). Nothing here knows the track."""
        c = self.cfg
        bird = np.asarray(pts, float)
        if len(bird) < 2:
            return self.last_wheel, (self.w / 2.0, self.h - 100.0)
        g = self._bird_to_ground(bird)
        df, dr, dh = self._ff_pose(t_frame - c.latency_s, t) if c.latency_s > 0.0 else (0.0, 0.0, 0.0)
        rel = g - np.array([df, dr])
        g = np.column_stack([rel[:, 0] * math.cos(dh) + rel[:, 1] * math.sin(dh),
                             -rel[:, 0] * math.sin(dh) + rel[:, 1] * math.cos(dh)])
        # resample along the line every 5 mm (bird points follow for drawing)
        seg = np.hypot(*np.diff(g, axis=0).T)
        keep = np.concatenate([[True], seg > 1e-5])
        g, bird = g[keep], bird[keep]
        if len(g) < 2:
            return self.last_wheel, (self.w / 2.0, self.h - 100.0)
        s_raw = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(g, axis=0).T))])
        if s_raw[-1] < 0.02:
            return self.last_wheel, (self.w / 2.0, self.h - 100.0)
        # straight back to behind the rear axle along the first piece, and on past the end if asked
        j = int(np.searchsorted(s_raw, min(0.02, s_raw[-1])))
        u0 = (g[j] - g[0]) / max(s_raw[j], 1e-6)
        back = max(0.0, float(g[0] @ u0) + 0.03)
        step = 0.005
        s = np.arange(-back, float(s_raw[-1]) + extend_m + 1e-9, step)
        xy = np.column_stack([np.interp(s, s_raw, g[:, 0]), np.interp(s, s_raw, g[:, 1])])
        lo, hi = s < 0.0, s > s_raw[-1]
        xy[lo] = g[0] + s[lo, None] * u0
        if hi.any():
            u1 = (g[-1] - g[int(np.searchsorted(s_raw, max(s_raw[-1] - 0.02, 0.0)))])
            u1 = u1 / max(float(np.hypot(*u1)), 1e-6)
            xy[hi] = g[-1] + (s[hi, None] - s_raw[-1]) * u1
        bxy = np.column_stack([np.interp(s, s_raw, bird[:, 0]), np.interp(s, s_raw, bird[:, 1])])
        d = np.diff(xy, axis=0)
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        th = np.concatenate([th, th[-1:]])
        n = max(1, int(round(c.ff_heading_smooth_m / step)))
        if n > 1 and len(th) > n:
            pad = np.concatenate([np.full(n // 2, th[0]), th, np.full(n - 1 - n // 2, th[-1])])
            th = np.convolve(pad, np.ones(n) / n, mode="valid")[:len(s)]

        # the car's nearest point, searched only on the first 15 cm (a U's return leg can be near);
        # everything measured ahead starts at the first SEEN point (s >= 0): the piece added behind
        # it is only a straight guess (wrong by cm when the seen line already bends)
        near = np.flatnonzero(s <= 0.15) if (s <= 0.15).any() else np.arange(len(s))
        i0 = int(near[np.argmin(np.hypot(xy[near, 0], xy[near, 1]))])
        s0 = max(float(s[i0]), 0.0)
        ahead = np.flatnonzero(s >= s0)
        dist = np.hypot(xy[ahead, 0], xy[ahead, 1])

        def at_dist(L: float) -> int:
            """Index of the first seen point ahead at least L from the rear axle (else the last)."""
            j = np.flatnonzero(dist >= L)
            return int(ahead[j[0]] if len(j) else ahead[-1])

        iv = int(ahead[0])
        th0 = float(th[iv])
        e = float(xy[iv, 1])                       # + = the seen line starts to the right of the car
        psi = th0                                  # its heading vs the car (+ = right)

        # pursuit in ground metres: the arc from the rear axle to the line L away, for a short and a
        # long L (short holds a tight turn to its end, long starts it early and is calm)
        def pursuit(L: float) -> tuple[float, float]:
            i = at_dist(L)
            tx, ty = float(xy[i, 0]), float(xy[i, 1])
            return 2.0 * ty / max(tx * tx + ty * ty, 1e-4), float(s[i])
        k_short, st_short = pursuit(c.ff_pursuit_m)
        k_long, st_long = pursuit(max(c.ff_pursuit_long_m, c.ff_pursuit_m))
        v = self._ff_mps(max(self.last_speed, c.speed_curve_min))

        # the line ahead: the sharpest turn (as a fraction of its lock) within ff_turn_ahead_m
        # (signed) and within ff_sharp_reach_s of driving, the sharpest anywhere in view
        frac = lambda kk: abs(kk) / self._kappa_lock(kk)
        turn_reach = s0 + max(c.ff_turn_ahead_m, c.ff_window_m)
        slow_reach = s0 + max(v * c.ff_sharp_reach_s, c.ff_window_m)
        s_end = float(s_raw[-1])
        k_up, k_near, near_max, any_max = 0.0, 0.0, 0.0, 0.0
        for sv in np.arange(s0, s_end - c.ff_window_m + 1e-9, 0.01):
            kk = self._kappa_between(s, th, float(sv), float(sv) + c.ff_window_m)
            f = frac(kk)
            any_max = max(any_max, f)
            if sv + c.ff_window_m <= s0 + c.ff_pursuit_m and f > frac(k_near):
                k_near = kk                        # the sharpest bend on the first ff_pursuit_m seen
            if sv + c.ff_window_m <= slow_reach:
                near_max = max(near_max, f)
            if sv + c.ff_window_m <= turn_reach and f > frac(k_up):
                k_up = kk

        # never steer to the outside of a turn that is coming (the wrong-way turn-in of runs
        # 12:01-23:20), unless the car is about to leave the lane on the inside. Pursuit = the
        # curve the line makes where the car is (always followed, also the first half of an S)
        # + a pull back to the line; only that pull is dropped when it points out of the turn.
        k_here = self._kappa_between(s, th, s0, s0 + c.ff_window_m)
        turn = frac(k_up) >= c.ff_turn_frac
        # a turn seen stays a turn for ff_turn_hold_s (the far end of the line flickers: one frame
        # without it would switch to the straight-road aim and swing the wheel to the other lock)
        if turn:
            self._ff_turn = (k_up, t)
        elif self._ff_turn is not None and t - self._ff_turn[1] <= c.ff_turn_hold_s:
            k_up, turn = self._ff_turn[0], True
        # "leaving the lane" = the seen line is more than ff_inside_max_m to the side where it starts,
        # or ff_inside_check_m from the car if the car goes on straight (a heading error counts too)
        y_chk = float(xy[at_dist(c.ff_inside_check_m), 1])
        lim = c.ff_inside_max_m - (c.ff_inside_hyst_m if self._ff_edge else 0.0)   # hysteresis
        inside = abs(e) <= lim and abs(y_chk) <= lim
        self._ff_edge = not inside
        if not turn:                               # on a straight: the calm one
            k_pp, st = k_long, st_long
        elif not inside:                           # near the lane's edge: firmly back to the line
            k_pp, st = k_short, st_short
        else:
            # the one that turns most toward the turn: the long aim starts it early, the short one
            # and the bend just ahead (a turn tighter than the lock: chords under-turn) hold it
            cands = [(k_short, st_short), (k_long, st_long)]
            if k_near * k_up > 0.0:
                cands.append((k_near, st_short))
            k_pp, st = max(cands, key=lambda kc: kc[0] * k_up)
        k = k_pp
        if turn and (k_pp - k_here) * k_up < 0.0 and inside:
            k = k_here

        # learned trim on straights (servo not centered), same rule as pure pursuit (per px)
        if c.trim_rate > 0.0 and dt > 0.0 and any_max < c.ff_straight_kappa_frac and abs(e) < 0.035 and abs(psi) < 0.25:
            self.trim = clamp(self.trim + c.trim_rate * e * c.ff_px_per_m_side * dt, -c.trim_max, c.trim_max)

        delta = math.degrees(math.atan(c.ff_wheelbase_m * k))
        wheel = 50.0 + 50.0 * delta / self._ff_lock_deg(delta) + self.trim

        self._ff_dbg = (s, xy, s0)
        self.pp_offset = self.pp_lat = e * c.ff_px_per_m_side
        self.pp_heading = math.degrees(psi)
        self.ff_info = dict(k_pp=k_pp, k_short=k_short, k_long=k_long, k_near=k_near, k_here=k_here, k=k, k_up=k_up, turn=turn, e=e, psi=math.degrees(psi),
                            k_max_frac=near_max, k_any_frac=any_max, ahead_m=s_end - s0,
                            pose=(df, dr, math.degrees(dh)))
        il = int(np.clip(np.searchsorted(s, st), 0, len(s) - 1))
        return clamp(wheel, 0.0, 100.0), (float(bxy[il, 0]), float(bxy[il, 1]))

    def _ff_speed(self, t: float, dt: float, wheel: float, det: Detection) -> tuple[float, float]:
        """(nominal speed, speed to send). Never faster than speed_curve_min until the line ahead
        is seen straight for ff_straight_confirm_s; throttle pulses below it while a sharp turn
        (>= ff_sharp_kappa_frac of the lock) is within ff_sharp_reach_s or the wheel is at the lock."""
        c = self.cfg
        info = getattr(self, "ff_info", None) or {}
        straight = (info.get("k_any_frac", 1.0) < c.ff_straight_kappa_frac
                    and info.get("ahead_m", 0.0) >= c.ff_straight_min_m
                    and abs(wheel - 50.0) < 20.0 and det.source in (CENTER, EDGES))
        if straight:
            if self._ff_straight_since is None:
                self._ff_straight_since = t
        else:
            self._ff_straight_since = None
        ok = self._ff_straight_since is not None and t - self._ff_straight_since >= c.ff_straight_confirm_s
        target = c.speed_straight_max if ok else c.speed_curve_min
        nominal = self.rate_limit(target, dt)
        hit = info.get("k_max_frac", 0.0) >= c.ff_sharp_kappa_frac or abs(wheel - 50.0) >= 47.0
        self._ff_hits = (self._ff_hits + 1) if hit else 0
        if self._ff_hits >= 2:                     # two frames in a row: not a single bad far end
            self._ff_slow_last = t
        sharp = self._ff_slow_last is not None and t - self._ff_slow_last <= c.ff_slow_hold_s
        if sharp:
            if self._ff_slow_t0 is None:
                self._ff_slow_t0 = t
            nominal = min(nominal, c.speed_curve_min)
        else:
            self._ff_slow_t0 = None
        self.ff_slowing = sharp
        send = nominal
        if sharp and c.ff_slow_duty < 1.0:
            period = max(c.ff_slow_period_s, 0.04)
            if ((t - self._ff_slow_t0) % period) >= c.ff_slow_duty * period:
                send = 0.0
        return nominal, send

    def _inside_commit_frac(self, plan: Plan | None, offset: float) -> float:
        """v0.14 (see ControllerConfig.inside_commit_min_deg): 0 = off, else the lock fraction."""
        c = self.cfg
        if (c.inside_commit_min_deg <= 0.0 or plan is None or self._pp_src != CENTER
                or plan.severity < 0.8 or abs(plan.curve_deg) < c.inside_commit_min_deg
                or plan.curve_dist_frac > c.inside_commit_dist):
            return 0.0
        d = -1.0 if plan.curve_deg < 0.0 else 1.0
        if offset * d > -c.inside_commit_min_inside_px:   # offset > 0 = line right; left curve: outside = right
            return 0.0
        # more lock the sharper the curve and the closer it starts: full at full_deg and full_dist
        span = max(c.inside_commit_full_deg - c.inside_commit_min_deg, 1e-6)
        k_ang = clamp((abs(plan.curve_deg) - c.inside_commit_min_deg) / span, 0.0, 1.0)
        span_d = max(c.inside_commit_dist - c.inside_commit_full_dist, 1e-6)
        k_dist = clamp((c.inside_commit_dist - plan.curve_dist_frac) / span_d, 0.0, 1.0)
        return c.inside_commit_lock_min + (1.0 - c.inside_commit_lock_min) * min(k_ang, k_dist)

    def _sharp_turn_wheel(self, pts: np.ndarray, s_near: float, total_s: float) -> float | None:
        """Linear wheel the first sharp stretch of the path within reach needs, or None.
        Sharp = its curvature needs more than sharp_commit_frac of the real lock."""
        c = self.cfg
        v = max(self._speed_px_s(max(self.last_speed, c.speed_curve_min)), 30.0)
        reach = 60.0 + v * c.sharp_reach_s
        s_end = min(total_s, s_near + reach + 60.0)
        if s_end - s_near < 70.0:
            return None
        ss = np.arange(s_near, s_end, 10.0)
        ang = np.unwrap(np.radians([polyline_sample_at_arc(pts, float(sv))[2] for sv in ss]))
        left, right = self._locks_deg()
        win = 6                                            # 60 px stretches
        side = 0.0
        best = 0.0
        for j in range(0, len(ss) - win):
            if ss[j] - s_near > reach:
                break
            kappa = (ang[j + win] - ang[j]) / (ss[j + win] - ss[j])
            need = math.degrees(math.atan(c.wheelbase_px * kappa))
            lock = left if need < 0.0 else right
            if side == 0.0:
                if abs(need) >= c.sharp_commit_frac * lock:
                    side, best = math.copysign(1.0, need), abs(need) / lock
            elif need * side > 0.0:                      # the sharpest part of that turn
                best = max(best, abs(need) / lock)
            else:
                break                                    # the next turn (S): not this one
        if side == 0.0:
            return None
        return 50.0 + side * 50.0 * min(best, 1.0)

    def smooth_wheel(self, raw_wheel: float, dt: float, sharp_turn: bool = False) -> float:
        """Instant unwinding toward 50% on turn exits; light deadband & smoothing when turning in."""
        c = self.cfg
        w = float(raw_wheel)
        if c.wheel_deadband > 0.0:
            diff = w - 50.0
            if abs(diff) <= c.wheel_deadband:
                w = 50.0
            else:
                scale = 50.0 / max(50.0 - c.wheel_deadband, 1.0)
                w = 50.0 + math.copysign((abs(diff) - c.wheel_deadband) * scale, diff)

        # Unwinding back toward straight (50%) or reversing out of a turn: ZERO EMA lag,
        # fast clean release so wheels never stay stuck locked on turn exit.
        unwinding = abs(w - 50.0) < abs(self.last_wheel - 50.0) or ((w - 50.0) * (self.last_wheel - 50.0) < 0.0)
        if unwinding:
            if c.max_wheel_rate_per_s > 0.0 and dt > 0.0:
                max_step = max(c.max_wheel_rate_per_s, 360.0) * dt
                w = clamp(w, self.last_wheel - max_step, self.last_wheel + max_step)
            return clamp(w, 0.0, 100.0)

        if c.wheel_smoothing > 0.0:
            alpha = c.wheel_smoothing * (0.35 if (sharp_turn or abs(w - self.last_wheel) > 15.0) else 1.0)
            w = alpha * self.last_wheel + (1.0 - alpha) * w
        if c.max_wheel_rate_per_s > 0.0 and dt > 0.0:
            max_step = c.max_wheel_rate_per_s * dt
            w = clamp(w, self.last_wheel - max_step, self.last_wheel + max_step)
        return clamp(w, 0.0, 100.0)

    # ---------------------------------------------------------- speed (coupled with steering + look-ahead)
    def speed_for(self, wheel: float, raw_wheel: float | None = None) -> float:
        """Speed limit tightly coupled to steering angle (instant drop when turning,
        full straight speed within the small straight band)."""
        c = self.cfg
        dev = abs(wheel - 50.0) if raw_wheel is None else max(abs(wheel - 50.0), abs(raw_wheel - 50.0))
        eff_turn = clamp((dev / 50.0 - 0.06) / 0.94, 0.0, 1.0)
        return clamp(c.speed_straight_max * (1.0 - c.slow_down * (eff_turn ** 0.75)),
                     c.speed_curve_min, c.speed_straight_max)

    def rate_limit(self, target: float, dt: float) -> float:
        """Smooth Speed changes: accelerate smoothly, brake quickly."""
        c = self.cfg
        if dt <= 0.0:
            return min(target, self.last_speed)
        return clamp(target, self.last_speed - c.decel_per_s * dt, self.last_speed + c.accel_per_s * dt)

    # ---------------------------------------------------------- main step
    def update(self, det: Detection, t: float, obstacles: list[Obstacle] | None = None) -> Command:
        cmd = self._update(det, t, obstacles)
        c = self.cfg
        if c.corner_hold:
            cmd = self._corner_hold(det, cmd, t)
        if c.steer_curve:
            # the control works in the linear wheel; the car gets its own Wheel %, and the
            # wheel rate limit holds for that one (the curve is steeper on one side)
            cmd.wheel = self._lin_to_wheel(cmd.wheel)
            if c.max_wheel_rate_per_s > 0.0 and self.cmd_hist and not self._snapping():
                t_last, w_last, _ = self.cmd_hist[-1]
                step = c.max_wheel_rate_per_s * max(t - t_last, 0.0)
                cmd.wheel = clamp(cmd.wheel, w_last - step, w_last + step)
        if c.s_exit_slow:
            cmd = self._s_exit_slow(cmd, t)
        self._record_cmd(t, cmd.wheel, cmd.speed)
        return cmd

    def _median_plan(self, plan: Plan) -> Plan:
        """v0.16 (run 23:01): the far end of the line flickers from frame to frame (a far dash
        seen / not seen, the border extension near the horizon pointing right, then left),
        so the curve ahead read +36, -9, +25, -9 deg in a row and armed the corner hold the
        wrong way. Use the median of the last plan_median_frames plans: the whole plan of the
        frame whose curve is the median, so its fields stay consistent."""
        self._plans.append(plan)
        del self._plans[:-self.cfg.plan_median_frames]
        ranked = sorted(self._plans, key=lambda p: p.curve_deg)
        return ranked[(len(ranked) - 1) // 2] if len(ranked) % 2 else \
            min(ranked[len(ranked) // 2 - 1: len(ranked) // 2 + 1], key=lambda p: abs(p.curve_deg))

    def _s_exit_slow(self, cmd: Command, t: float) -> Command:
        """v0.15: pulse the throttle from the end of a long hold at one lock until the
        opposite sharp turn is over (the U after the S)."""
        c = self.cfg
        dev = cmd.wheel - 50.0
        d = (1 if dev > 0 else -1) if abs(dev) >= c.s_exit_strong_dev else 0
        hd, since, seen = self._sx_hold
        if d != 0 and d == hd:
            self._sx_hold = (hd, since, t)
        else:
            if hd != 0 and seen - since >= c.s_exit_min_hold_s and c.s_exit_from_dir in (0, hd):
                # a long hold just ended: arm (or re-arm) for the turn the other way
                self._sx = {"dir": -hd, "start": t, "until": t + c.s_exit_window_s, "turned": False}
            self._sx_hold = (d, t, t) if d != 0 else (0, 0.0, 0.0)
        sx = self._sx
        self.s_exit_pulsing = False
        if sx is None:
            return cmd
        if d == sx["dir"]:
            sx["turned"] = True
            sx["until"] = max(sx["until"], t + c.s_exit_tail_s)
        elif sx["turned"]:
            sx["until"] = min(sx["until"], t + c.s_exit_tail_s)
        if t >= sx["until"] or t - sx["start"] >= c.s_exit_max_s:
            self._sx = None
            return cmd
        if cmd.speed <= 0.0 or cmd.avoid_state != AVOID_NONE:
            return cmd
        self.s_exit_pulsing = True
        period = max(c.s_exit_period_s, 0.04)
        if ((t - sx["start"]) % period) >= c.s_exit_duty * period:
            # only the command is 0: last_speed stays, so the ramp and the lost-line creep
            # go on from Speed, and the next "on" frame is at Speed at once (no dead zone)
            cmd.speed = 0.0
        return cmd

    def _off_line_outside(self, d: int) -> bool:
        """v0.10: the line is beyond lane_keep_force_tol_px on the outside of a turn in direction d
        (pp_offset > 0 = line to the right; a left turn's outside is right)."""
        c = self.cfg
        if c.lane_keep_tol_px <= 0.0:
            return False
        if self._lk_hysteresis():
            return self._lk_released[d]
        return self.pp_offset * d < -self._lk_force_tol()

    def _lk_force_tol(self) -> float:
        c = self.cfg
        return c.lane_keep_force_tol_px if c.lane_keep_force_tol_px > 0.0 else c.lane_keep_tol_px

    def _lk_hysteresis(self) -> bool:
        c = self.cfg
        return c.lane_keep_release_frames > 1 or c.lane_keep_reengage_px > 0.0

    def _lane_keep_track(self) -> None:
        """v0.11 (2): the released / held state per turn direction, once per measured frame."""
        c = self.cfg
        if c.lane_keep_tol_px <= 0.0 or not self._lk_hysteresis():
            return
        tol = self._lk_force_tol()
        back = c.lane_keep_reengage_px if c.lane_keep_reengage_px > 0.0 else tol
        need = max(c.lane_keep_release_frames, 1)
        for d in (-1, 1):
            out = self.pp_offset * d                      # < 0: the line is on this turn's outside
            moving = out > -back if self._lk_released[d] else out < -tol
            self._lk_count[d] = self._lk_count[d] + 1 if moving else 0
            if self._lk_count[d] >= need:
                self._lk_released[d] = not self._lk_released[d]
                self._lk_count[d] = 0

    def _into_turn(self, d: int) -> bool:
        """v0.11 (1): the car has turned into the turn d ahead of the line: the line is near the
        car and heads to the turn's outside (run 14:36 U: lat +12..+33, heading +28..+51)."""
        c = self.cfg
        return (c.lane_keep_into_deg > 0.0 and self.pp_lat * d >= -c.lane_keep_into_lat_px
                and self.pp_heading * d <= -c.lane_keep_into_deg)

    def _eased_lock(self, wheel: float, d: int) -> float:
        """v0.11 (1): released inside a turn the car is already in: ease the lock, never reverse."""
        keep = 50.0 + d * 50.0 * self.cfg.lane_keep_into_min_lock
        return min(wheel, keep) if d < 0 else max(wheel, keep)

    def _snapping(self) -> bool:
        """v0.9 s_switch_snap: an S-switch is on, so the wheel goes to its lock unlimited."""
        sw = self._s_switch
        return (sw is not None and sw.get("snap", False) and not self._off_line_outside(sw["dir"])
                and not sw.get("was_released", False))

    def _s_switch_wheel(self, wheel: float, plan: Plan, det: Detection, t: float, avoid_state: str) -> float:
        """v0.8 S-switch (see ControllerConfig.s_switch). Works on the linear wheel."""
        c = self.cfg
        d = -1 if plan.curve_deg < 0 else 1
        curve_close = (det.source == CENTER and plan.severity >= c.s_switch_min_sev
                       and abs(plan.curve_deg) >= c.s_switch_min_deg
                       and plan.curve_dist_frac <= c.s_switch_max_dist)
        close_far = curve_close and plan.curve_dist_frac >= c.s_switch_min_dist
        if det.source == CENTER:
            self._s_curves.append((t, plan.curve_deg))
        self._s_curves = [x for x in self._s_curves if t - x[0] <= c.s_switch_snap_veto_s]
        run = self._s_close_run[1] + 1 if (close_far and self._s_close_run[0] == d) else (1 if close_far else 0)
        self._s_close_run = (d if close_far else 0, run)
        sw = self._s_switch
        if sw is not None:
            if curve_close and d == sw["dir"]:
                sw["last"] = t
            # a sharp curve the old way again: the trigger was noise (run 12:01, 17.9 s)
            reverse = (det.source == CENTER and d != sw["dir"] and plan.severity >= c.s_switch_min_sev
                       and abs(plan.curve_deg) >= c.s_switch_min_deg)
            if reverse or avoid_state != AVOID_NONE or t - sw["last"] > c.s_switch_release_s \
                    or t - sw["t0"] > c.s_switch_max_s:
                self._s_switch = None
                sw = None
        else:
            dev = self.last_wheel - 50.0
            # the car is on the inside of the coming curve when the line is on the curve's
            # outside of it (offset > 0 = line to the right; a left curve's inside is left)
            inside = self.pp_offset * d <= c.s_switch_inside_tol_px
            turned = c.s_switch_need_heading_deg <= 0.0 or self.pp_heading * d <= -c.s_switch_need_heading_deg
            hit = d if (close_far and dev * d < 0.0 and abs(dev) >= c.s_switch_min_dev
                        and inside and turned) else 0
            # a sharp curve the way the wheel already turns, seen in the window, vetoes it
            if not hit and det.source == CENTER and dev * plan.curve_deg > 0.0 \
                    and plan.severity >= c.s_switch_min_sev and abs(plan.curve_deg) >= c.s_switch_min_deg:
                hit = 9
            self._s_hits = (self._s_hits + [hit])[-max(c.s_switch_window, 1):]
            if hit in (-1, 1) and avoid_state == AVOID_NONE and 9 not in self._s_hits \
                    and self._s_hits.count(hit) >= c.s_switch_hits:
                sw = self._s_switch = dict(dir=d, t0=t, last=t, snap=False)
                self._s_hits = []
        # v0.9: snap (and pause) once the new curve is close, at the trigger or later
        if sw is not None and c.s_switch_snap and not sw["snap"] and curve_close and d == sw["dir"] \
                and plan.curve_dist_frac <= c.s_switch_snap_max_dist \
                and self._s_close_run == (d, self._s_close_run[1]) and self._s_close_run[1] >= c.s_switch_snap_frames \
                and all(-d * a < c.s_switch_snap_veto_deg for _, a in self._s_curves) \
                and (not self._off_line_outside(d) or self._into_turn(d)):
            sw["snap"] = True
            # v0.11 (3): one pause per cooldown, and none when the wheels are already at the new
            # lock (run 14:36 replay, 19.71 s: a late snap mid-lobe would stop the car for nothing)
            swung = c.s_switch_pause_cooldown_s > 0.0 and (self.last_wheel - 50.0) * d >= 40.0
            if c.s_switch_pause_s > 0.0 and not swung and (self._last_pause_t is None
                                                           or t - self._last_pause_t >= c.s_switch_pause_cooldown_s):
                self._s_pause_until = t + c.s_switch_pause_s
                self._last_pause_t = t
        if sw is None:
            return wheel
        if self._off_line_outside(sw["dir"]):
            if not c.s_switch_resnap_unlimited:
                sw["was_released"] = True
            if self._into_turn(sw["dir"]):
                return self._eased_lock(wheel, sw["dir"])  # v0.11: ease, never reverse
            return wheel                                 # v0.10: the car is inside; follow the line
        target = 50.0 + sw["dir"] * 50.0 * c.s_switch_lock_frac
        return min(wheel, target) if sw["dir"] < 0 else max(wheel, target)

    def _corner_hold(self, det: Detection, cmd: Command, t: float) -> Command:
        """v0.7d: keep full lock through a sharp corner once the car is in it (see
        ControllerConfig.corner_hold). Works on the linear wheel (0 / 100 = real lock)."""
        c = self.cfg
        plan = cmd.plan
        if det.source in (CENTER, EDGES) and plan is not None and plan.severity >= 0.8 \
                and abs(plan.curve_deg) >= c.corner_hold_min_deg:
            d_seen = 1 if plan.curve_deg > 0 else -1
            n = self._hold_arm[1] + 1 if self._hold_arm[0] == d_seen else 1
            self._hold_arm = (d_seen, n)
            if n >= c.corner_hold_arm_frames:
                self._sharp_seen = (d_seen, abs(plan.curve_deg), t)
        else:
            self._hold_arm = (0, 0)
        if self._s_switch is not None and self._hold is not None and self._hold["dir"] != self._s_switch["dir"]:
            self._hold = None                            # v0.8: the S-switch ended the old corner
            return cmd
        if cmd.state == STOPPED or cmd.avoid_state != AVOID_NONE:
            self._hold = None
            return cmd
        lock_w = lambda d: 100.0 if d > 0 else 0.0
        near_lock = lambda w, d: (w - 50.0) * d >= 50.0 * c.corner_hold_lock_frac

        if self._hold is None:
            seen = self._sharp_seen
            if seen is None or t - seen[2] > 1.0 or not near_lock(cmd.wheel, seen[0]):
                return cmd
            self._hold = dict(dir=seen[0], t0=t, target=min(seen[1], c.corner_hold_max_deg))
            self._exit_frames = 0
        keep = self._hold_sharp_ahead(det, plan, self._hold["dir"])
        if c.corner_exit_confirm_frames > 0:
            self._exit_frames = (self._exit_frames + 1
                                 if (not keep and self._straight_corner_exit(det, cmd)) else 0)
            if self._exit_frames >= c.corner_exit_confirm_frames:
                self._hold = self._sharp_seen = None
                self._hold_arm = (0, 0)
                self._exit_frames = 0
                return cmd
        hd = self._hold
        d = hd["dir"]
        turned = d * math.degrees(self._cmd_pose(hd["t0"], t)[2])
        if det.source == CENTER and plan is not None and plan.curve_deg * d > 0:
            # the center line still shows turning ahead: the corner is longer than thought
            hd["target"] = min(max(hd["target"], turned + abs(plan.curve_deg)), c.corner_hold_max_deg)
        max_deg, max_s = ((c.corner_hold_keep_max_deg, c.corner_hold_keep_max_s) if keep
                          else (c.corner_hold_max_deg, c.corner_hold_max_s))
        if turned >= max_deg or t - hd["t0"] > max_s:
            self._hold = None
            return cmd
        # The next bend of an S, sharp and the other way: the corner is over (run 11:50:
        # holding the right lock through the dip into the left lobe threw the car off).
        # The false cues past a corner's edge were all < 35 deg (run 11:39).
        if det.source in (CENTER, ONE_EDGE, EDGES) and plan is not None and plan.severity >= 0.8 \
                and plan.curve_deg * d <= -c.corner_hold_reverse_deg:
            self._hold = None
            return cmd
        # The camera sees only part of a corner, so past the angle it saw the hold goes on
        # until a trustworthy center line is back: several dashes, near the car.
        if keep:                                         # v0.13: still a sharp curve this way ahead
            cmd.wheel = lock_w(d)
            self.last_wheel = cmd.wheel
            return cmd
        if turned >= hd["target"] and self._center_trustworthy(det):
            self._hold = None
            return cmd
        if det.source == CENTER and (cmd.wheel - 50.0) * d > 0.0:
            return cmd                                   # a center line that turns this way: follow it
        if self._off_line_outside(d) and det.found:
            if self._into_turn(d):
                cmd.wheel = self._eased_lock(cmd.wheel, d)   # v0.11: ease, never reverse
                self.last_wheel = cmd.wheel
            return cmd                                   # v0.10: the car is inside; the line pulls it back
        cmd.wheel = lock_w(d)
        self.last_wheel = cmd.wheel
        return cmd

    def _hold_sharp_ahead(self, det: Detection, plan, d: int) -> bool:
        """v0.13 corner_hold_keep_sharp: the planner sees a sharp curve the hold's way
        (severity, angle as for arming the hold) starting close ahead, on a measured line."""
        c = self.cfg
        return (c.corner_hold_keep_sharp and plan is not None and det.source in (CENTER, EDGES, ONE_EDGE)
                and plan.severity >= 0.8 and plan.curve_deg * d >= c.corner_hold_min_deg
                and plan.curve_dist_frac <= c.corner_hold_keep_dist)

    def _center_trustworthy(self, det: Detection) -> bool:
        """A center line of at least 3 dashes."""
        return det.source == CENTER and det.poly is not None and det.dash_count >= 3

    def _straight_corner_exit(self, det: Detection, cmd: Command) -> bool:
        # Require the measured center near the car. A straight-looking far leg,
        # a single edge, or a memorized path must not cancel a blind turn.
        pts = det.path_pts
        if (not self._center_trustworthy(det) or pts is None or len(pts) < 2
                or abs(cmd.wheel - 50.0) > 12.0 or abs(self.pp_offset) > 0.5 * det.half_lane):
            return False
        car = np.array([self.w / 2.0, self.h])
        if np.linalg.norm(pts[0] - car) > det.half_lane:
            return False
        reach = self.cfg.lookahead_near_frac * self.h
        if polyline_arc_lengths(pts)[-1] < reach:
            return False
        return all(abs(polyline_sample_at_arc(pts, s)[2]) <= 12.0 for s in (0.0, reach / 2.0, reach))

    def _ahead_of_car(self, pts: np.ndarray) -> np.ndarray | None:
        """Drop the part of a (moved) path that is already behind the car."""
        keep = np.flatnonzero(pts[:, 1] <= self.h)
        if len(keep) < 2:
            return None
        return pts[int(keep[0]):]

    def _update(self, det: Detection, t: float, obstacles: list[Obstacle] | None = None) -> Command:
        dt = 0.0 if self.prev_t is None else t - self.prev_t
        self.prev_t = t
        if self.t_start is None:
            self.t_start = t
        obs_list = obstacles or []

        # 1. Obstacle avoidance / stop has top priority
        avoid_state, avoid_shift, avoid_speed_cap = self._plan_avoidance(det, obs_list, t)
        if avoid_state == AVOID_STOP:
            self.good_frames = 0
            self.last_speed = 0.0
            plan = self.plan_ahead(det) if (det.found and det.poly is not None) else None
            return Command(self.last_wheel, 0.0, STOPPED, None, plan, None, AVOID_STOP)

        # 2. Optional start creep before first line is ever seen
        if det.found:
            self.ever_tracked = True
        elif (not self.ever_tracked and self.cfg.start_creep_speed > 0.0
              and t - self.t_start <= self.cfg.start_creep_s):
            self.last_speed = self.cfg.start_creep_speed
            return Command(50.0, self.cfg.start_creep_speed, LOST, None, None, None, AVOID_NONE)

        # 3. Line found (TRACKING or waiting to resume after full stop)
        if det.found:
            base_pts = self._path_pts_from(det)
            # v0.7: steer from where the car will be when this command acts
            pose = self._cmd_pose(t - self.cfg.latency_s, t) if self.cfg.latency_s > 0.0 else None
            plan = self.plan_ahead(det, self._ahead_of_car(self._to_pose_frame(base_pts, pose)) if pose else None)
            if self.cfg.plan_median_frames > 1 and det.source != MEMORY:
                plan = self._median_plan(plan)
            if avoid_state != AVOID_NONE:
                steer_pts = polyline_offset(base_pts, avoid_shift)
                target_poly = np.asarray(det.poly, float) + np.array([0.0, 0.0, avoid_shift])
            else:
                k_hug = self.cfg.inner_hug_offset * plan.severity
                if k_hug > 0.0:
                    side = 1.0 if plan.curve_deg > 0 else -1.0
                    steer_pts = polyline_offset(base_pts, side * k_hug * det.half_lane)
                    target_poly = np.asarray(det.poly, float) + np.array([0.0, 0.0, side * k_hug * det.half_lane])
                else:
                    steer_pts = base_pts
                    target_poly = np.asarray(det.poly, float)

            pred_pts = self._to_pose_frame(steer_pts, pose) if pose is not None else steer_pts
            self._pp_src = det.source if avoid_state == AVOID_NONE else "avoid"
            if self.cfg.ff_steer:
                raw_wheel, look_cam = self._ff_steer(steer_pts, dt, t, t)
            else:
                raw_wheel, look_p = self.pure_pursuit(pred_pts, dt, plan=plan)
            if self.cfg.s_switch:
                raw_wheel = self._s_switch_wheel(raw_wheel, plan, det, t, avoid_state)
            if self.cfg.ff_steer:
                look = look_cam
            else:
                look = self._from_pose_frame(look_p, pose) if pose is not None else look_p   # drawn on the camera picture
            sharp = plan.severity >= 0.45 or abs(raw_wheel - 50.0) >= 28.0
            wheel = self.smooth_wheel(raw_wheel, dt, sharp_turn=sharp)
            if self._snapping():
                wheel = raw_wheel                        # v0.9: straight to the new lock

            # REQ-26: after a full line-lost stop, require resume_frames confident frames before moving
            if self.stopped:
                self.good_frames = self.good_frames + 1 if det.source in (CENTER, EDGES) else 0
                if self.good_frames < self.cfg.resume_frames:
                    self.last_wheel, self.last_speed = wheel, 0.0
                    return Command(wheel, 0.0, STOPPED, look, plan, target_poly, avoid_state, steer_pts)
                self.stopped = False
                self.good_frames = 0

            # Unified speed: min of look-ahead curve plan, steering-coupled limit, and avoidance cap
            speed_target = min(plan.speed_plan, self.speed_for(wheel, raw_wheel))
            if avoid_speed_cap is not None:
                speed_target = min(speed_target, avoid_speed_cap)
            speed = self.rate_limit(speed_target, dt)
            nominal_speed = None
            if self.cfg.ff_steer and self.cfg.ff_speed:
                nominal_speed, speed = self._ff_speed(t, dt, wheel, det)
                if avoid_speed_cap is not None:
                    nominal_speed, speed = min(nominal_speed, avoid_speed_cap), min(speed, avoid_speed_cap)
            if self._s_pause_until is not None:
                if avoid_state != AVOID_NONE:
                    self._s_pause_until = None
                elif t < self._s_pause_until:
                    speed = 0.0                          # v0.9: stand while the wheels swing over
                else:
                    # resume at once: a ramp from 0 would sit in the dead zone (< ~45 %)
                    self._s_pause_until = None
                    speed = speed_target

            # Remember the direction of the last seen curve/turn from the visible path + steering
            if det.source != MEMORY:
                self._update_last_turn_dir(steer_pts, plan, wheel)
                self.mem_pts, self.mem_t = steer_pts, t

            self.lost_since = None
            self.lost_in_turn = False
            # v2.0: the pulses' zeros are not the car's pace (ramps / lost creep start from nominal)
            self.last_wheel, self.last_speed = wheel, (speed if nominal_speed is None else nominal_speed)
            return Command(wheel, speed, TRACKING, look, plan, target_poly, avoid_state, steer_pts)

        # 4. Line lost: ONE simple, predictable mechanism (REQ-10, REQ-11, REQ-22)
        return self._lost_command(t)

    def _update_last_turn_dir(self, pts: np.ndarray, plan: Plan, wheel: float) -> None:
        """Record which direction (-1 left, +1 right, 0 straight) the road was going
        on the latest measured frame, so if the curve exits the camera we steer hard into it."""
        c = self.cfg
        fwd = self._forward_turn_path(pts)
        s_vals = polyline_arc_lengths(fwd)
        total_s = float(s_vals[-1])
        x_end, _, ang_far = polyline_sample_at_arc(fwd, min(total_s, 200.0))
        _, _, ang_near = polyline_sample_at_arc(fwd, 0.0)
        x_exit = x_end - self.w / 2.0
        dev = wheel - 50.0

        # Priority 1: clear curve or exit direction of the visible dashed line
        if plan.curve_deg >= 14.0 or ang_far >= 16.0 or ang_near >= 16.0 or (x_exit >= 38.0 and dev >= 4.0):
            self.last_turn_dir = 1
        elif plan.curve_deg <= -14.0 or ang_far <= -16.0 or ang_near <= -16.0 or (x_exit <= -38.0 and dev <= -4.0):
            self.last_turn_dir = -1
        # Priority 2: strong steering wheel turn
        elif abs(dev) >= c.lost_turn_min_dev:
            self.last_turn_dir = 1 if dev > 0.0 else -1
        # Clear to straight only when both road and wheel are clearly straight
        elif abs(plan.curve_deg) <= c.curve_straight_deg and abs(ang_near) <= 10.0 and abs(dev) <= 8.0:
            self.last_turn_dir = 0

    def _lost_command(self, t: float) -> Command:
        """When lost in a curve, turn full lock into the last seen direction at slow
        creep speed so the camera finds the continuing dashes (up to timeout -> STOP).
        When lost on a straight, keep last wheel at 50% speed and stop at REQ-11 timeout.
        Immediately resumes normal tracking the instant a lane cue returns."""
        c = self.cfg
        self.prev_offset = None
        self.d_offset_ema = 0.0
        self.good_frames = 0

        if self.lost_since is None:
            self.lost_since = t
            self.lost_ref_speed = self.last_speed
            if self.last_turn_dir != 0:
                self.lost_in_turn = True
                self._lost_turn_dir = self.last_turn_dir
            elif abs(self.last_wheel - 50.0) >= c.lost_turn_min_dev:
                self.lost_in_turn = True
                self._lost_turn_dir = 1 if self.last_wheel > 50.0 else -1
            else:
                self.lost_in_turn = False
                self._lost_turn_dir = 0

        elapsed = t - self.lost_since
        timeout = (
            c.lost_turn_timeout_s
            if (self.lost_in_turn and c.lost_turn_timeout_s > 0.0)
            else lost_timeout(c, self.lost_ref_speed)
        )

        look = None
        follow = c.lost_follow_path and self.mem_pts is not None
        if follow:
            # v0.7: dead reckoning on the last seen path: drive the rest of the turn the
            # camera saw, then leave it STRAIGHT along the path's last direction.
            pose = self._cmd_pose(self.mem_t - c.latency_s, t)
            pts = self._to_pose_frame(self._forward_turn_path(self.mem_pts), pose)
            pts = self._extend_straight(pts, c.lost_path_extend_px)
            if c.ff_steer:
                wheel, look = self._ff_steer(self.mem_pts, 0.0, self.mem_t, t,
                                             extend_m=c.lost_path_extend_px / c.ff_px_per_m_fwd)
            else:
                wheel, look_p = self.pure_pursuit(pts, 0.0)
                look = self._from_pose_frame(look_p, pose)
            self.prev_offset = None
            if c.max_wheel_rate_per_s > 0.0 and self.cmd_hist:      # same rate limit as tracking
                step = c.max_wheel_rate_per_s * max(t - self.cmd_hist[-1][0], 0.0)
                wheel = clamp(wheel, self.last_wheel - step, self.last_wheel + step)
        # In a curve loss with turn-continuation enabled: turn ALL THE WAY (0% or 100%)
        # into the last seen direction so the camera swings back onto the dashed line!
        elif self.lost_in_turn and c.lost_turn_timeout_s > 0.0 and self._lost_turn_dir != 0:
            wheel = 100.0 if self._lost_turn_dir > 0 else 0.0
        else:
            wheel = self.last_wheel  # REQ-22: keep last steering direction

        if self.stopped or elapsed > timeout:
            self.stopped = True
            speed, state = 0.0, STOPPED
        else:
            if self.lost_in_turn and c.lost_turn_speed > 0.0 and self.lost_ref_speed > 0.0:
                speed = c.lost_turn_speed
            else:
                speed = self.lost_ref_speed * c.lost_speed_factor
            state = LOST

        self.last_wheel, self.last_speed = wheel, speed
        return Command(wheel, speed, state, None if state == STOPPED else look, None, None, AVOID_NONE)
