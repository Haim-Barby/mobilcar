"""Command-history latency compensation (S14c).

The frame a controller sees shows the car where it was when the frame was captured; the command it
sends now acts on the wheels `latency_s` later (capture -> laptop -> loop -> radio -> servo, ~0.18 s
on the micro car, S13b). Over that window the car is driven by the commands sent in the last
`latency_s`: those still in flight (sent but not landed) and, on the camera side, those that landed
after the capture. With total delay L, the commands that move the car between "capture" and "this
command lands" are exactly the ones sent in [t - L, t), each held for as long as it was held when
sent. So replaying them through a car model gives the rear-axle pose at landing time, relative to
the pose in the frame (bend_check's `_predict` does this with the true vehicle; here the model is
the NOMINAL car, the controller does not know the random draw).

Model: kinematic bicycle, steering wheel % -> wheel angle (deadzone, rate limit), speed % -> m/s
with a first-order lag up and coasting down. The steer angle and speed at the window start come
from a shadow state that is advanced as commands leave the window, so no measured speed is needed.

Frame of the result: rear axle at capture, x forward, y right, theta + = turned right, metres.
`CommandHistory.push` gets the command that was SENT (after the selector's blends), once per frame.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SUBSTEP_S = 0.01


@dataclass(frozen=True)
class PredictModel:
    latency_s: float = 0.18
    wheelbase_m: float = 0.044
    max_steer_deg: float = 18.7
    steer_deadzone: float = 2.0
    steer_rate_dps: float = 500.0
    tau_v_s: float = 0.10
    a_max: float = 3.0
    a_coast: float = 1.5
    speed_curve: tuple = ((0, 0.0), (5, 0.0), (25, 0.16), (58, 0.37), (100, 0.47))
    cam_forward_m: float = 0.036
    lane_w_m: float = 0.05
    hfov_deg: float = 98.0          # pinhole stand-in for the lens (PD's metric conversion)
    vp_y: float = 192.0             # true horizon row, proc px (PD's metric conversion)
    cam_height_m: float = 0.032     # S14w: metres per px at a row = h / (y - vp_y) (lane width, bend radius)

    @classmethod
    def from_car(cls, car, det_cfg=None, latency_s: float | None = None) -> "PredictModel":
        """From a `CarParams` (nominal values: the controller knows the profile, not the draw).
        With no measured horizon (`cam_vp_y` 0) the detector's vp_y is used."""
        vp = car.cam_vp_y or (det_cfg.vp_y if det_cfg is not None else cls.vp_y)
        return cls(latency_s=car.latency_s if latency_s is None else latency_s, wheelbase_m=car.wheelbase_m,
                   max_steer_deg=car.max_steer_deg, steer_deadzone=car.steer_deadzone,
                   steer_rate_dps=car.steer_rate_dps, tau_v_s=car.tau_v_s, a_max=car.a_max,
                   a_coast=car.a_coast, speed_curve=tuple(car.speed_curve), cam_forward_m=car.cam_forward_m,
                   lane_w_m=car.lane_w_m, hfov_deg=car.hfov_deg, vp_y=float(vp),
                   cam_height_m=car.cam_height_m or cls.cam_height_m)

    def steer_rad(self, wheel: float) -> float:
        d = wheel - 50.0
        dz = self.steer_deadzone
        mag = 0.0 if abs(d) <= dz else (abs(d) - dz) / max(50.0 - dz, 1e-6)
        return math.copysign(min(mag, 1.0) * math.radians(self.max_steer_deg), d)

    def speed_mps(self, pct: float) -> float:
        p, v = zip(*self.speed_curve)
        return float(np.interp(pct, p, v))

    def f_px(self, proc_w: float = 640.0) -> float:
        return (proc_w / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)


@dataclass(frozen=True)
class Prediction:
    x: float        # m forward of the rear axle at capture
    y: float        # m to the right
    theta: float    # rad, heading turned right
    v: float        # m/s at landing (model)

    def to_lane(self, lane_w_m: float) -> tuple[float, float, float]:
        return self.x / lane_w_m, self.y / lane_w_m, self.theta


class CommandHistory:
    def __init__(self, model: PredictModel | None = None):
        self.m = model or PredictModel()
        self.reset()

    def reset(self) -> None:
        self._q: deque[tuple[float, float, float]] = deque()   # (t_sent, wheel, speed), in the window
        self._t0: float | None = None       # shadow state time (window start)
        self._delta = 0.0                   # shadow wheel angle (rad, + right)
        self._v = 0.0                       # shadow speed (m/s)
        self._cmd = (0.0, 0.0)              # (target delta, target v) applied at the shadow time

    def push(self, t: float, wheel: float, speed: float) -> None:
        if self._q and t < self._q[-1][0]:
            return                          # out of order (should not happen): ignore
        if self._t0 is None:
            self._t0 = float(t)             # the shadow starts at rest with the first command
        self._q.append((float(t), float(wheel), float(speed)))

    # ---- model ----
    def _actuate(self, delta: float, v: float, cmd: tuple[float, float], dt: float) -> tuple[float, float]:
        m = self.m
        target, v_t = cmd
        rate = math.radians(m.steer_rate_dps) * dt
        delta += min(max(target - delta, -rate), rate)
        if v_t > v:
            v += min((v_t - v) * dt / max(m.tau_v_s, dt), m.a_max * dt)
        else:
            v = max(v_t, v - m.a_coast * dt)
        return delta, v

    def _target(self, wheel: float, speed: float) -> tuple[float, float]:
        return self.m.steer_rad(wheel), self.m.speed_mps(speed)

    def _advance_shadow(self, t_to: float) -> None:
        """Advance (delta, v) to `t_to`, applying and dropping the commands sent before it."""
        if self._t0 is None:
            self._t0 = t_to
        while self._q and self._q[0][0] <= t_to:
            ts, w, s = self._q.popleft()
            self._run_shadow(max(ts, self._t0))
            self._cmd = self._target(w, s)
        self._run_shadow(t_to)

    def _run_shadow(self, t_to: float) -> None:
        t = self._t0
        while t < t_to - 1e-9:
            dt = min(SUBSTEP_S, t_to - t)
            self._delta, self._v = self._actuate(self._delta, self._v, self._cmd, dt)
            t += dt
        self._t0 = max(self._t0, t_to)

    def predict(self, t: float, frac: float = 1.0) -> Prediction:
        """Rear-axle pose when a command sent at `t` lands, relative to the pose in the frame
        stamped `t` (the replay of every command sent in [t - latency_s, t)). `frac` < 1 replays
        only the last frac x latency_s (partial compensation: a shorter prediction horizon);
        keep it constant per run (the shadow state only moves forward)."""
        m = self.m
        t_start = t - m.latency_s * min(max(frac, 0.0), 1.0)
        self._advance_shadow(t_start)
        delta, v, cmd = self._delta, self._v, self._cmd
        x = y = th = 0.0
        tt = t_start
        q = [c for c in self._q if c[0] < t]
        i = 0
        while tt < t - 1e-9:
            while i < len(q) and q[i][0] <= tt + 1e-9:
                cmd = self._target(q[i][1], q[i][2])
                i += 1
            t_next = q[i][0] if i < len(q) else t
            dt = min(SUBSTEP_S, t - tt, max(t_next - tt, 1e-6))
            delta, v = self._actuate(delta, v, cmd, dt)
            th += v * math.tan(delta) / m.wheelbase_m * dt      # heading first, as app/sim/vehicle.py
            x += v * math.cos(th) * dt
            y += v * math.sin(th) * dt
            tt += dt
        return Prediction(x, y, th, v)


def to_predicted(X: np.ndarray, Z: np.ndarray, dx: float, dz: float, dth: float) -> tuple[np.ndarray, np.ndarray]:
    """Points (X right, Z forward, in the frame at capture) -> the predicted frame, which moved
    (dx right, dz forward) and turned right by dth. Same units in, same out."""
    X, Z = X - dx, Z - dz
    c, s = math.cos(dth), math.sin(dth)
    return c * X - s * Z, s * X + c * Z
