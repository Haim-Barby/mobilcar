"""Control: Pure Pursuit + small PD term, look-ahead speed planning, inner-line
hugging in curves, obstacle avoidance within road boundaries, and line-lost safety.

REQ-07 Wheel 0-100 (50 = straight, >50 = right) for every processed frame.
REQ-08 Speed 0-100, forward only.
REQ-10 line lost -> Speed = 50% of the Speed at the moment it was lost.
REQ-22 line lost -> keep the last Wheel (last known direction).
REQ-11 line lost longer than timeout -> Speed 0,
       timeout = 0.5 s x (50 / Speed) clamped to 0.25..1.0 s, 1.0 s when Speed = 0.
REQ-26 after such a stop, drive again only after resume_frames consecutive
       frames with a confident cue (center line or both edge lines).

Geometry (bird's-eye pixels): the car is at the bottom-center of the bird's-eye
image, (bird_width / 2, bird_height), looking "up" (toward y = 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .config import ControllerConfig
from .lane_detector import CENTER, EDGES, MEMORY, Detection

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
    curve_deg: float = 0.0          # heading change from the car to the far point (+ = right)
    ahead: str = STRAIGHT           # STRAIGHT, CURVE L or CURVE R
    severity: float = 0.0           # 0 = straight .. 1 = sharp curve
    curve_dist_frac: float = 1.0    # distance to where the bend starts (x bird height)
    visible_frac: float = 1.0       # how much of the road ahead is visible (0..1)
    far_y: float = 0.0              # bird's-eye row of the far point
    speed_plan: float = 0.0         # Speed the look-ahead allows


@dataclass
class Command:
    wheel: float                 # 0..100, 50 = straight
    speed: float                 # 0..100, forward only
    state: str                   # TRACKING, LOST or STOPPED
    lookahead: tuple[float, float] | None = None  # bird's-eye point the car aims at
    plan: Plan | None = None
    target_poly: np.ndarray | None = None          # path the car steers on (after hugging / avoidance)
    avoid_state: str = AVOID_NONE                  # obstacle avoidance state


def lost_timeout(cfg: ControllerConfig, speed: float) -> float:
    """REQ-11 timeout in seconds for a given Speed (%)."""
    if speed <= 0:
        return cfg.lost_timeout_max_s
    t = cfg.lost_timeout_base_s * (cfg.lost_timeout_ref_speed / speed)
    return min(max(t, cfg.lost_timeout_min_s), cfg.lost_timeout_max_s)


def planned_speed(c: ControllerConfig, severity: float, dist_frac: float, visible_frac: float) -> float:
    """Speed from the look-ahead. Full speed only on a long, fully visible
    straight; before a curve, slower for a sharper (severity 0..1) and closer
    (dist_frac = distance to the bend / bird height) curve."""
    top = c.speed_curve_min + (c.speed_straight_max - c.speed_curve_min) * \
        clamp(visible_frac / c.min_visible_frac, 0.0, 1.0)
    closeness = 1.0 - 0.6 * clamp(dist_frac / c.brake_distance_frac, 0.0, 1.0)  # 0.4 far .. 1 near
    return top - (top - c.speed_curve_min) * severity * closeness


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def heading_deg(poly: np.ndarray, y: float) -> float:
    """Direction of the path at row y, degrees from straight ahead (+ = right).
    Going up the image (y decreasing), x changes by -dx/dy."""
    a, b, _ = poly
    return math.degrees(math.atan(-(2.0 * a * y + b)))


class Controller:
    def __init__(self, cfg: ControllerConfig, bird_width: int, bird_height: int):
        self.cfg = cfg
        self.w = bird_width
        self.h = bird_height
        self.reset()

    def reset(self) -> None:
        self.last_wheel = 50.0
        self.last_speed = 0.0
        self.prev_offset: float | None = None
        self.prev_t: float | None = None
        self.lost_since: float | None = None
        self.lost_ref_speed = 0.0
        self.curve_ema: float | None = None
        self.stopped = False        # REQ-11 stop happened; cleared by REQ-26
        self.good_frames = 0        # consecutive confident frames while stopped
        self.t_start: float | None = None
        self.ever_tracked = False   # a line was seen since the start (ends the start creep)
        # Obstacle avoidance state (keeps original lane identity and prevents side-flipping)
        self.avoid_side: int = 0            # -1 = left, +1 = right, 0 = none
        self.avoid_shift: float = 0.0       # lateral shift (bird px) relative to original lane center
        self.avoid_last_obs_t: float = -1e9
        self.avoid_state: str = AVOID_NONE
        self.last_outer_left_t: float = -1e9  # last time adjacent left lane's outer boundary was seen
        self.curve_lane_shift_active: bool = False  # True while executing a left-curve lane shift

    # ---------------------------------------------------------- far zone
    def plan_ahead(self, det: Detection) -> Plan:
        """Measure the bend of the path between the near point and the far point."""
        c = self.cfg
        h = self.h
        y_near = h * (1.0 - c.lookahead_near_frac)
        poly, support = np.asarray(det.poly, float), det.support_top
        for p, top in ((det.left_poly, det.left_top), (det.right_poly, det.right_top)):
            if p is not None and top < support:
                poly, support = np.asarray(p, float), top
        y_far_cfg = h * (1.0 - c.lookahead_far_frac)
        y_far = max(y_far_cfg, float(det.visible_top), float(support) - 0.1 * h)
        y_far = min(y_far, y_near - 1.0)
        visible_frac = clamp((h - y_far) / (h - y_far_cfg), 0.0, 1.0)

        h_near = heading_deg(poly, y_near)
        h_far = heading_deg(poly, y_far)
        bend = h_far - h_near
        # When only a slanted far segment is visible (degree-1 fit, a ≈ 0), bend is 0
        # even in a sharp turn; use the far heading angle so the car still slows down
        # and hugs the inside of the curve.
        curve = h_far if (abs(poly[0]) < 1e-6 and abs(h_far) > abs(bend)) else bend
        if self.curve_ema is not None:
            curve = c.plan_smoothing * self.curve_ema + (1.0 - c.plan_smoothing) * curve
        self.curve_ema = curve
        sev = clamp((abs(curve) - c.curve_straight_deg) / (c.curve_sharp_deg - c.curve_straight_deg), 0.0, 1.0)
        ahead = STRAIGHT if sev == 0.0 else (CURVE_RIGHT if curve > 0 else CURVE_LEFT)

        dist_frac = 1.0
        if sev > 0.0:
            if abs(poly[0]) < 1e-6:
                dist_frac = clamp((h - y_near) / h, 0.0, 1.0)
            else:
                for y in np.linspace(y_near, y_far, 40):
                    if abs(heading_deg(poly, y) - h_near) > c.curve_straight_deg:
                        dist_frac = (h - y) / h
                        break

        speed_plan = planned_speed(c, sev, dist_frac, visible_frac)
        return Plan(curve, ahead, sev, dist_frac, visible_frac, y_far, speed_plan)

    def target_path(self, det: Detection, plan: Plan) -> np.ndarray:
        """In a curve, move the target from the center line toward the inner
        solid line (inner = the side the road turns to). When curve_use_inner_lane
        is enabled and the road turns left with the adjacent left lane's outer
        boundary visible, shift into the left (inner) lane for a sharper turn."""
        c = self.cfg
        poly = np.asarray(det.poly, float)
        k = c.inner_hug_offset * plan.severity
        if k <= 0.0:
            self.curve_lane_shift_active = False
            return poly
        side = 1.0 if plan.curve_deg > 0 else -1.0
        # On a left turn (while driving in the right lane), move into the adjacent left
        # lane ONLY while still straight (40 <= wheel <= 60) — once already turning
        # (wheel outside 40..60), do not cross into another lane.
        now_t = self.prev_t if self.prev_t is not None else 0.0
        has_outer_left = det.outer_left_poly is not None or (now_t - self.last_outer_left_t <= 2.0)
        in_straight_band = 40.0 <= self.last_wheel <= 60.0
        if side < 0 and c.curve_use_inner_lane and has_outer_left and in_straight_band:
            self.curve_lane_shift_active = True
            ys = np.linspace(det.visible_top, self.h, 20)
            center_ys = np.polyval(poly, ys)
            left_div_ys = np.polyval(det.left_poly, ys) if det.left_poly is not None else (center_ys - det.half_lane)
            outer_l_ys = (
                np.polyval(det.outer_left_poly, ys)
                if det.outer_left_poly is not None
                else (left_div_ys - 2.0 * det.half_lane)
            )
            half_env = self._half_envelope()
            left_lane_center = np.maximum(0.5 * (outer_l_ys + left_div_ys), outer_l_ys + half_env)
            blend = clamp(plan.severity * 1.4, 0.0, 1.0)
            target_ys = center_ys + blend * (left_lane_center - center_ys)
            return np.polyfit(ys, target_ys, 2)
        self.curve_lane_shift_active = False
        inner = det.right_poly if side > 0 else det.left_poly
        max_shift = k * det.half_lane
        if inner is None:
            return poly + np.array([0.0, 0.0, side * max_shift])
        ys = np.linspace(det.visible_top, self.h, 20)
        gap = (np.polyval(inner, ys) - np.polyval(poly, ys)) * side
        shift = np.clip(k * gap, 0.0, max_shift) * side
        return np.polyfit(ys, np.polyval(poly, ys) + shift, 2)

    # ---------------------------------------------------------- obstacle avoidance
    def _half_envelope(self) -> float:
        return 0.5 * self.cfg.vehicle_width_px + self.cfg.obstacle_safety_margin_px

    def _lane_bounds_at(self, det: Detection, y: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        xc = np.polyval(det.poly, y)
        xl = np.polyval(det.left_poly, y) if det.left_poly is not None else (xc - det.half_lane)
        xr = np.polyval(det.right_poly, y) if det.right_poly is not None else (xc + det.half_lane)
        return xl, xr

    def _blocking_obstacles(self, det: Detection, obstacles: list[Obstacle]) -> list[Obstacle]:
        """Confirmed obstacles within reaction range that overlap the current lane & driving corridor."""
        c = self.cfg
        half_env = self._half_envelope()
        blocking: list[Obstacle] = []
        for obs in obstacles:
            dist_ahead = float(self.h) - obs.bird_y
            if dist_ahead < 0.0 or dist_ahead > c.avoid_detect_dist_px:
                continue
            xc = float(np.polyval(det.poly, obs.bird_y))
            xl, xr = self._lane_bounds_at(det, obs.bird_y)
            # Must be on the current lane (ignore cones outside the road edge)
            if obs.right_x < float(xl) or obs.left_x > float(xr):
                continue
            if obs.right_x >= (xc - half_env) and obs.left_x <= (xc + half_env):
                blocking.append(obs)
        blocking.sort(key=lambda o: -o.bird_y)  # nearest first
        return blocking

    def _evaluate_pass_side(
        self,
        det: Detection,
        obstacles: list[Obstacle],
        primary: Obstacle,
        side: int,
        allow_adjacent: bool,
    ) -> tuple[float, float] | None:
        """Check whether passing on `side` (-1 left, +1 right) is feasible for the
        entire maneuver (entry, pass beside obstacle, return).
        Returns (shift_px, clearance_margin_px) or None if infeasible."""
        c = self.cfg
        half_env = self._half_envelope()
        y_obs = primary.bird_y
        dist_ahead = max(1.0, float(self.h) - y_obs)

        # Determine road boundaries along the maneuver (entry -> pass -> return).
        y_start = max(float(det.visible_top), y_obs - 0.5 * c.vehicle_length_px)
        ys = np.linspace(y_start, float(self.h - 1), 25)
        xc_ys = np.polyval(det.poly, ys)
        lane_l_ys, lane_r_ys = self._lane_bounds_at(det, ys)

        if allow_adjacent:
            now_t = self.prev_t if self.prev_t is not None else 0.0
            if side < 0:
                if det.outer_left_poly is not None:
                    road_l_ys = np.polyval(det.outer_left_poly, ys)
                elif (now_t - self.last_outer_left_t) <= 2.0:
                    road_l_ys = lane_l_ys - 2.0 * det.half_lane
                else:
                    return None
                road_r_ys = lane_r_ys
            else:
                if det.outer_right_poly is None:
                    return None
                road_l_ys = lane_l_ys
                road_r_ys = np.polyval(det.outer_right_poly, ys)
        else:
            road_l_ys = lane_l_ys
            road_r_ys = lane_r_ys

        # Road bounds at the obstacle's longitudinal position.
        xc_obs = float(np.polyval(det.poly, y_obs))
        road_l_obs = float(np.interp(y_obs, ys, road_l_ys))
        road_r_obs = float(np.interp(y_obs, ys, road_r_ys))

        if side < 0:
            x_min = road_l_obs + half_env
            x_max = primary.left_x - half_env
        else:
            x_min = primary.right_x + half_env
            x_max = road_r_obs - half_env

        margin = x_max - x_min
        if margin < 0.0:
            return None

        # Choose the center of the feasible passing corridor for maximum clearance.
        x_pass = 0.5 * (x_min + x_max)
        shift = x_pass - xc_obs

        # Verify steerability: can the car complete the lateral shift in the remaining distance?
        # Once already committed to this side and passing beside the obstacle (dist_ahead small),
        # do not abort mid-pass unless the obstacle is still squarely blocking the car's bumper.
        car_x = self.w / 2.0
        lat_needed = abs(x_pass - car_x)
        already_passing = self.avoid_side == side
        if not already_passing and lat_needed > 15.0 and (lat_needed / dist_ahead) > c.avoid_max_lateral_slope:
            return None

        # Verify the shifted path stays within [road_l + half_env, road_r - half_env]
        # across the entire maneuver (entry, pass, and return).
        path_ys = xc_ys + shift
        if np.any(path_ys - half_env < road_l_ys - 2.0) or np.any(path_ys + half_env > road_r_ys + 2.0):
            return None

        # Verify clearance against ALL confirmed obstacles (handles dual-blocked roads).
        for obs in obstacles:
            if obs.bird_y < y_start or obs.bird_y >= self.h:
                continue
            xp = float(np.polyval(det.poly, obs.bird_y)) + shift
            if not (xp + half_env <= obs.left_x + 1.0 or xp - half_env >= obs.right_x - 1.0):
                return None

        return shift, margin

    def _plan_avoidance(
        self,
        det: Detection,
        obstacles: list[Obstacle],
        t: float,
    ) -> tuple[str, np.ndarray | None, float | None]:
        """Decide avoidance action:
        Returns (avoid_state, target_poly_or_None, speed_cap_or_None).
        When avoid_state == AVOID_STOP, the controller MUST stop immediately.
        When avoid_state == AVOID_NONE, normal lane following runs."""
        c = self.cfg
        if not c.avoidance_enabled:
            return AVOID_NONE, None, None

        # If road boundaries are lost while a confirmed obstacle is ahead, STOP.
        if not det.found or det.poly is None or det.source == MEMORY:
            for obs in obstacles:
                dist_ahead = float(self.h) - obs.bird_y
                if 0.0 <= dist_ahead <= c.avoid_detect_dist_px and (
                    obs.in_path or abs(obs.bird_x - self.w / 2.0) <= self._half_envelope() + obs.width_px * 0.5
                ):
                    self.avoid_state = AVOID_STOP
                    return AVOID_STOP, None, 0.0
            return AVOID_NONE, None, None

        blocking = self._blocking_obstacles(det, obstacles)
        if blocking:
            primary = blocking[0]
            # Prefer passing within the current lane; fall back to adjacent lane only
            # if its outer road boundary is detected.
            cand_left = self._evaluate_pass_side(det, obstacles, primary, -1, allow_adjacent=False)
            cand_right = self._evaluate_pass_side(det, obstacles, primary, +1, allow_adjacent=False)
            if cand_left is None and cand_right is None:
                cand_left = self._evaluate_pass_side(det, obstacles, primary, -1, allow_adjacent=True)
                cand_right = self._evaluate_pass_side(det, obstacles, primary, +1, allow_adjacent=True)

            chosen_side = 0
            chosen_shift = 0.0
            if cand_left is not None and cand_right is not None:
                # Hysteresis: keep committed side if still feasible.
                if self.avoid_side == -1:
                    chosen_side, chosen_shift = -1, cand_left[0]
                elif self.avoid_side == +1:
                    chosen_side, chosen_shift = +1, cand_right[0]
                elif cand_left[1] >= cand_right[1]:
                    chosen_side, chosen_shift = -1, cand_left[0]
                else:
                    chosen_side, chosen_shift = +1, cand_right[0]
            elif cand_left is not None:
                chosen_side, chosen_shift = -1, cand_left[0]
            elif cand_right is not None:
                chosen_side, chosen_shift = +1, cand_right[0]
            else:
                # Blocked on both sides or too close to steer around -> STOP.
                self.avoid_state = AVOID_STOP
                return AVOID_STOP, None, 0.0

            self.avoid_side = chosen_side
            self.avoid_shift = chosen_shift
            self.avoid_last_obs_t = t
            self.avoid_state = AVOID_LEFT if chosen_side < 0 else AVOID_RIGHT
            avoid_poly = np.asarray(det.poly, float) + np.array([0.0, 0.0, chosen_shift])
            return self.avoid_state, avoid_poly, c.avoid_speed_max

        # No blocking obstacle currently visible: check if completing an active maneuver.
        if self.avoid_side != 0:
            elapsed = t - self.avoid_last_obs_t
            if elapsed < c.avoid_rear_clear_s:
                # Hold offset until rear of vehicle clears the obstacle.
                state = AVOID_LEFT if self.avoid_side < 0 else AVOID_RIGHT
                self.avoid_state = state
                avoid_poly = np.asarray(det.poly, float) + np.array([0.0, 0.0, self.avoid_shift])
                return state, avoid_poly, c.avoid_speed_max
            if elapsed < c.avoid_rear_clear_s + c.avoid_return_s:
                # Gradual return to the original lane center.
                frac = 1.0 - (elapsed - c.avoid_rear_clear_s) / max(c.avoid_return_s, 1e-3)
                cur_shift = self.avoid_shift * clamp(frac, 0.0, 1.0)
                self.avoid_state = AVOID_RETURN
                avoid_poly = np.asarray(det.poly, float) + np.array([0.0, 0.0, cur_shift])
                return AVOID_RETURN, avoid_poly, c.avoid_speed_max
            self.avoid_side = 0
            self.avoid_shift = 0.0
            self.avoid_state = AVOID_NONE

        return AVOID_NONE, None, None

    # ---------------------------------------------------------- near zone
    def pure_pursuit_wheel(self, poly: np.ndarray, dt: float) -> tuple[float, tuple[float, float]]:
        c = self.cfg
        car_x, car_y = self.w / 2.0, float(self.h)
        y_look = self.h * (1.0 - c.lookahead_near_frac)
        x_look = float(np.polyval(poly, y_look))
        dx, dy = x_look - car_x, car_y - y_look
        ld = math.hypot(dx, dy)
        alpha = math.atan2(dx, dy)
        delta_deg = math.degrees(math.atan2(2.0 * c.wheelbase_px * math.sin(alpha), ld)) * c.steer_gain
        wheel = 50.0 + 50.0 * delta_deg / c.max_steer_deg

        offset = float(np.polyval(poly, self.h - 1)) - car_x
        d_offset = 0.0
        if self.prev_offset is not None and dt > 0:
            d_offset = (offset - self.prev_offset) / dt
        self.prev_offset = offset
        wheel += c.kp_offset * offset + c.kd_offset * d_offset
        return clamp(wheel, 0.0, 100.0), (x_look, y_look)

    def speed_for(self, wheel: float) -> float:
        """Speed limit from the current steering (sharp steering = slower)."""
        c = self.cfg
        turn = abs(wheel - 50.0) / 50.0
        return clamp(c.speed_straight_max * (1.0 - c.slow_down * turn), c.speed_curve_min, c.speed_straight_max)

    def rate_limit(self, target: float, dt: float) -> float:
        """Smooth Speed changes: rise slowly, drop fast."""
        c = self.cfg
        if dt <= 0:
            return min(target, self.last_speed)
        up, down = c.accel_per_s * dt, c.decel_per_s * dt
        return clamp(target, self.last_speed - down, self.last_speed + up)

    # ---------------------------------------------------------- main
    def update(self, det: Detection, t: float, obstacles: list[Obstacle] | None = None) -> Command:
        """Compute the command for one processed frame at time t (seconds)."""
        dt = 0.0 if self.prev_t is None else t - self.prev_t
        self.prev_t = t
        if self.t_start is None:
            self.t_start = t
        if det.outer_left_poly is not None:
            self.last_outer_left_t = t
        obs_list = obstacles or []

        # Obstacle avoidance & stop check has priority over start-creep and resume.
        avoid_state, avoid_poly, avoid_speed_cap = self._plan_avoidance(det, obs_list, t)
        if avoid_state == AVOID_STOP:
            self.good_frames = 0
            self.last_speed = 0.0
            plan = self.plan_ahead(det) if (det.found and det.poly is not None) else None
            return Command(self.last_wheel, 0.0, STOPPED, None, plan, None, AVOID_STOP)

        if det.found:
            self.ever_tracked = True
        elif (not self.ever_tracked and self.cfg.start_creep_speed > 0
              and t - self.t_start <= self.cfg.start_creep_s):
            self.last_speed = self.cfg.start_creep_speed
            return Command(50.0, self.cfg.start_creep_speed, LOST, None, None, None, AVOID_NONE)

        if det.found and self.stopped:
            self.good_frames = self.good_frames + 1 if det.source in (CENTER, EDGES) else 0
            if self.good_frames < self.cfg.resume_frames:
                plan = self.plan_ahead(det)
                target = avoid_poly if avoid_poly is not None else self.target_path(det, plan)
                wheel, look = self.pure_pursuit_wheel(target, dt)
                # In simulator recovery mode (lost_creep_speed > 0), creep along the detected
                # one_edge path so the car doesn't deadlock waiting for both edges while stationary.
                creep = self.cfg.lost_creep_speed if self.cfg.lost_creep_speed > 0.0 else 0.0
                self.last_wheel, self.last_speed = wheel, creep
                return Command(wheel, creep, STOPPED, look, plan, target, avoid_state)
            self.stopped, self.good_frames = False, 0

        if det.found:
            plan = self.plan_ahead(det)
            # During avoidance, skip normal inner-hugging so curves never push back into the obstacle.
            target = avoid_poly if avoid_poly is not None else self.target_path(det, plan)
            wheel, look = self.pure_pursuit_wheel(target, dt)
            speed_target = min(plan.speed_plan, self.speed_for(wheel))
            if avoid_speed_cap is not None:
                speed_target = min(speed_target, avoid_speed_cap)
            speed = self.rate_limit(speed_target, dt)
            self.lost_since = None
            self.last_wheel, self.last_speed = wheel, speed
            return Command(wheel, speed, TRACKING, look, plan, target, avoid_state)

        # ---- no lane cue ----
        self.prev_offset = None
        self.good_frames = 0
        if self.lost_since is None:
            self.lost_since = t
            self.lost_ref_speed = self.last_speed
        timeout = lost_timeout(self.cfg, self.lost_ref_speed)
        if self.stopped or t - self.lost_since > timeout:
            self.stopped = True
            if self.cfg.lost_creep_speed > 0.0:
                # Slow recovery creep keeping the last turn direction until a lane is seen again
                # (never overrides OBSTACLE_STOP)
                speed, state, wheel = self.cfg.lost_creep_speed, STOPPED, self.last_wheel
            else:
                speed, state, wheel = 0.0, STOPPED, self.last_wheel
        else:
            speed, state, wheel = self.lost_ref_speed * self.cfg.lost_speed_factor, LOST, self.last_wheel
        self.last_speed = speed
        return Command(wheel, speed, state, None, None, None, AVOID_NONE)
