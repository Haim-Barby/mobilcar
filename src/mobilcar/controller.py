"""Control: Pure Pursuit + small PD term, look-ahead speed planning, inner-line
hugging in curves, and the line-lost safety logic.

REQ-07 Wheel 0-100 (50 = straight, >50 = right) for every processed frame.
REQ-08 Speed 0-100, forward only.
REQ-10 line lost -> Speed = 50% of the Speed at the moment it was lost.
REQ-22 line lost -> keep the last Wheel (last known direction).
REQ-11 line lost longer than timeout -> Speed 0,
       timeout = 0.5 s x (50 / Speed) clamped to 0.25..1.0 s, 1.0 s when Speed = 0.
REQ-26 after such a stop, drive again only after resume_frames consecutive
       frames with a confident cue (center line or both edge lines).

v0.2 (Haim's review):
- NEAR zone (bottom of the bird's-eye view) -> steering (Pure Pursuit).
- FAR zone (up to the visible end of the road) -> how much the road bends ahead
  and how far away the bend starts -> Speed: faster on long straights, slower
  BEFORE a curve.
- In a curve the target path moves from the center line toward the solid line
  on the inner side of the turn ("hug the inner line").

Geometry (bird's-eye pixels): the car is at the bottom-center of the bird's-eye
image, (bird_width / 2, bird_height), looking "up" (toward y = 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ControllerConfig
from .lane_detector import CENTER, EDGES, Detection

TRACKING, LOST, STOPPED = "tracking", "lost", "stopped"
STRAIGHT, CURVE_LEFT, CURVE_RIGHT = "STRAIGHT", "CURVE L", "CURVE R"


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
    target_poly: np.ndarray | None = None          # path the car steers on (after hugging)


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

    # ---------------------------------------------------------- far zone
    def plan_ahead(self, det: Detection) -> Plan:
        """Measure the bend of the path between the near point and the far point."""
        c = self.cfg
        h = self.h
        y_near = h * (1.0 - c.lookahead_near_frac)
        # Measure the bend on the line that is seen farthest ahead: the center
        # line, or a solid edge line (edges are long, so they often show the
        # curve before the dashes do). All of them bend the same way.
        poly, support = np.asarray(det.poly, float), det.support_top
        for p, top in ((det.left_poly, det.left_top), (det.right_poly, det.right_top)):
            if p is not None and top < support:
                poly, support = np.asarray(p, float), top
        # Far point: the configured far distance, but never beyond the visible
        # road or (much) beyond the last real line pixels.
        y_far_cfg = h * (1.0 - c.lookahead_far_frac)
        y_far = max(y_far_cfg, float(det.visible_top), float(support) - 0.1 * h)
        y_far = min(y_far, y_near - 1.0)
        visible_frac = clamp((h - y_far) / (h - y_far_cfg), 0.0, 1.0)

        h_near = heading_deg(poly, y_near)
        curve = heading_deg(poly, y_far) - h_near
        if self.curve_ema is not None:                         # temporal smoothing
            curve = c.plan_smoothing * self.curve_ema + (1.0 - c.plan_smoothing) * curve
        self.curve_ema = curve
        sev = clamp((abs(curve) - c.curve_straight_deg) / (c.curve_sharp_deg - c.curve_straight_deg), 0.0, 1.0)
        ahead = STRAIGHT if sev == 0.0 else (CURVE_RIGHT if curve > 0 else CURVE_LEFT)

        # Where does the bend start? First row (going away from the car) where
        # the heading differs from the near heading by more than the straight limit.
        dist_frac = 1.0
        if sev > 0.0:
            for y in np.linspace(y_near, y_far, 40):            # from the near point outward
                if abs(heading_deg(poly, y) - h_near) > c.curve_straight_deg:
                    dist_frac = (h - y) / h
                    break

        speed_plan = planned_speed(c, sev, dist_frac, visible_frac)
        return Plan(curve, ahead, sev, dist_frac, visible_frac, y_far, speed_plan)

    def target_path(self, det: Detection, plan: Plan) -> np.ndarray:
        """In a curve, move the target from the center line toward the inner
        solid line (inner = the side the road turns to)."""
        c = self.cfg
        poly = np.asarray(det.poly, float)
        k = c.inner_hug_offset * plan.severity
        if k <= 0.0:
            return poly
        side = 1.0 if plan.curve_deg > 0 else -1.0                  # +1 = inner line on the right
        inner = det.right_poly if side > 0 else det.left_poly
        max_shift = k * det.half_lane                               # never more than this (stay in lane)
        if inner is None:                                           # no inner line seen: use the lane width
            return poly + np.array([0.0, 0.0, side * max_shift])
        # Part of the way toward the inner line, row by row, clipped so a bad
        # edge fit can never pull the target out of the lane or to the wrong side.
        ys = np.linspace(det.visible_top, self.h, 20)
        gap = (np.polyval(inner, ys) - np.polyval(poly, ys)) * side
        shift = np.clip(k * gap, 0.0, max_shift) * side
        return np.polyfit(ys, np.polyval(poly, ys) + shift, 2)

    # ---------------------------------------------------------- near zone
    def pure_pursuit_wheel(self, poly: np.ndarray, dt: float) -> tuple[float, tuple[float, float]]:
        c = self.cfg
        car_x, car_y = self.w / 2.0, float(self.h)
        y_look = self.h * (1.0 - c.lookahead_near_frac)
        x_look = float(np.polyval(poly, y_look))
        dx, dy = x_look - car_x, car_y - y_look
        ld = math.hypot(dx, dy)                 # lookahead distance
        alpha = math.atan2(dx, dy)              # angle to the lookahead point (+ = right)
        # Pure Pursuit law: steering angle delta = atan(2 L sin(alpha) / Ld),
        # L = wheelbase (in bird's-eye pixels). steer_gain is a final fine-tune knob.
        delta_deg = math.degrees(math.atan2(2.0 * c.wheelbase_px * math.sin(alpha), ld)) * c.steer_gain
        wheel = 50.0 + 50.0 * delta_deg / c.max_steer_deg

        # Small PD term on the lateral offset of the path next to the car.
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
        turn = abs(wheel - 50.0) / 50.0         # 0 straight .. 1 full lock
        return clamp(c.speed_straight_max * (1.0 - c.slow_down * turn), c.speed_curve_min, c.speed_straight_max)

    def rate_limit(self, target: float, dt: float) -> float:
        """Smooth Speed changes: rise slowly, drop fast."""
        c = self.cfg
        if dt <= 0:
            return min(target, self.last_speed)     # first frame: start from the current Speed
        up, down = c.accel_per_s * dt, c.decel_per_s * dt
        return clamp(target, self.last_speed - down, self.last_speed + up)

    # ---------------------------------------------------------- main
    def update(self, det: Detection, t: float) -> Command:
        """Compute the command for one processed frame at time t (seconds)."""
        dt = 0.0 if self.prev_t is None else t - self.prev_t
        self.prev_t = t
        if self.t_start is None:
            self.t_start = t
        if det.found:
            self.ever_tracked = True
        elif (not self.ever_tracked and self.cfg.start_creep_speed > 0
              and t - self.t_start <= self.cfg.start_creep_s):
            # start creep: no line seen yet (e.g. parked on the start line):
            # straight and slow, only at the start, only for start_creep_s
            self.last_speed = self.cfg.start_creep_speed
            return Command(50.0, self.cfg.start_creep_speed, LOST, None, None, None)

        if det.found and self.stopped:
            # REQ-26: count consecutive confident frames before driving again
            self.good_frames = self.good_frames + 1 if det.source in (CENTER, EDGES) else 0
            if self.good_frames < self.cfg.resume_frames:
                plan = self.plan_ahead(det)
                target = self.target_path(det, plan)
                wheel, look = self.pure_pursuit_wheel(target, dt)   # shown, not driven
                self.last_speed = 0.0
                return Command(wheel, 0.0, STOPPED, look, plan, target)
            self.stopped, self.good_frames = False, 0           # resume: Speed ramps up from 0

        if det.found:
            plan = self.plan_ahead(det)
            target = self.target_path(det, plan)
            wheel, look = self.pure_pursuit_wheel(target, dt)
            speed_target = min(plan.speed_plan, self.speed_for(wheel))
            speed = self.rate_limit(speed_target, dt)
            self.lost_since = None
            self.last_wheel, self.last_speed = wheel, speed
            return Command(wheel, speed, TRACKING, look, plan, target)

        # ---- no lane cue ----
        self.prev_offset = None
        self.good_frames = 0
        if self.lost_since is None:
            self.lost_since = t
            self.lost_ref_speed = self.last_speed      # last Speed sent before the loss
        timeout = lost_timeout(self.cfg, self.lost_ref_speed)
        if self.stopped or t - self.lost_since > timeout:
            speed, state = 0.0, STOPPED                # REQ-11
            self.stopped = True
        else:
            speed, state = self.lost_ref_speed * self.cfg.lost_speed_factor, LOST  # REQ-10
        wheel = self.last_wheel                        # REQ-22
        self.last_speed = speed
        return Command(wheel, speed, state, None, None, None)
