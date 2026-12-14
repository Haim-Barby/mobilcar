"""Kinematic bicycle model with actuator latency, steering deadzone and a speed curve.

Pose is the rear-axle centre (x, y) in metres plus heading psi (CCW from +x).
Commands use the CarInterface scale: wheel 0..100 (50 = straight, > 50 = right),
speed 0..100 (forward only). A command reaches the actuators `latency_s` after it is
sent (FIFO). Steering: the deadzone is removed first, then the rest maps linearly to
+-max_steer, with a rate limit. Speed: speed% -> target m/s through `speed_curve`;
the car speeds up with a first-order lag (capped by a_max) and slows down by coasting
(a_coast, no brakes).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

CAR_YAML = Path(__file__).resolve().parent / "config" / "car.yaml"
# S14: the measured micro car (S13 / S13b ruler, sysid, lens, latency); select with --car real
CAR_REAL_YAML = Path(__file__).resolve().parent / "config" / "car_real.yaml"
# S14e: real_hard = the same car with noise_real_hard.yaml (dropout runs, varying lane width,
# curvature-dependent detector error; benchmark.NOISE_FOR_CAR)
# S14r: real_board = the same car as it drove the home board on 2026-12-07 (per-side steering, speed curve)
CAR_BOARD_YAML = Path(__file__).resolve().parent / "config" / "car_real_board.yaml"
CAR_PROFILES = {"default": CAR_YAML, "real": CAR_REAL_YAML, "real_hard": CAR_REAL_YAML, "real_board": CAR_BOARD_YAML}


def car_yaml_path(name_or_path: str | Path | None) -> Path:
    """'default' / 'real' / 'real_hard' / 'real_board' / None (= default) or a path to a car yaml."""
    if name_or_path is None:
        return CAR_YAML
    return CAR_PROFILES.get(str(name_or_path), Path(name_or_path))


@dataclass(frozen=True)
class CarParams:
    wheelbase_m: float = 0.26
    track_m: float = 0.19
    max_steer_deg: float = 25.0
    max_steer_right_deg: float = 0.0    # S14r: per-side full lock; 0 = max_steer_deg
    max_steer_left_deg: float = 0.0
    steer_rate_dps: float = 300.0
    steer_deadzone: float = 3.0
    steer_bias_deg: float = 0.0
    latency_s: float = 0.10
    speed_scale: float = 1.0
    tau_v_s: float = 0.35
    a_max: float = 3.0
    a_coast: float = 1.2
    cam_forward_m: float = 0.30
    hfov_deg: float = 120.0
    lane_w_m: float = 0.35
    # S14: real camera pose for the bypass / render. 0 = legacy: the camera height follows from
    # the detector's width slope k and lane_w_m (h = W / k), the horizon is the detector's vp_y.
    cam_height_m: float = 0.0
    cam_vp_y: float = 0.0           # true horizon row, proc px (640x360)
    speed_curve: tuple = ((0, 0.0), (15, 0.0), (25, 0.6), (50, 1.6), (75, 2.6), (100, 3.5))

    @classmethod
    def from_yaml(cls, path: Path | str = CAR_YAML, rng: np.random.Generator | None = None) -> "CarParams":
        """Nominal values, or one uniform sample from each range when `rng` is given."""
        data = _read_yaml(str(path))
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"unknown car.yaml keys: {sorted(unknown)}")
        kw = {}
        for k, v in data.items():
            if k == "speed_curve":
                kw[k] = tuple((float(a), float(b)) for a, b in v)
            elif not isinstance(v, dict):
                kw[k] = float(v)        # fixed value (no range)
            elif rng is None:
                kw[k] = float(v["nominal"])
            else:
                lo, hi = v["range"]
                kw[k] = float(rng.uniform(lo, hi))
        return replace(cls(), **kw)

    @property
    def r_min_m(self) -> float:
        """Smallest turning radius of the rear-axle centre at full lock (bicycle model)."""
        return self.wheelbase_m / math.tan(math.radians(self.max_steer_deg))

    def speed_mps(self, speed_pct: float) -> float:
        pct, mps = zip(*self.speed_curve)
        return self.speed_scale * float(np.interp(speed_pct, pct, mps))

    def steer_rad(self, wheel: float) -> float:
        d = wheel - 50.0
        dz = self.steer_deadzone
        mag = 0.0 if abs(d) <= dz else (abs(d) - dz) / max(50.0 - dz, 1e-6)
        full = (self.max_steer_right_deg if d > 0 else self.max_steer_left_deg) or self.max_steer_deg
        return float(np.radians(np.sign(d) * min(mag, 1.0) * full + self.steer_bias_deg))


@lru_cache(maxsize=8)
def _read_yaml(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


class Vehicle:
    def __init__(self, p: CarParams, x: float = 0.0, y: float = 0.0, psi: float = 0.0, v: float = 0.0):
        self.p = p
        self.t = 0.0
        self.reset(x, y, psi, v)

    def reset(self, x: float, y: float, psi: float, v: float = 0.0) -> None:
        """Place the car (keeps the clock); pending commands are dropped."""
        self.x, self.y, self.psi, self.v = x, y, psi, v
        self.delta = self.p.steer_rad(50.0)     # front wheel angle, + = right
        self._queue: deque[tuple[float, float, float]] = deque()
        self._wheel, self._speed = 50.0, 0.0
        self._target = (self.p.steer_rad(50.0), 0.0)

    def command(self, t_sent: float, wheel: float, speed: float) -> None:
        self._queue.append((t_sent + self.p.latency_s, float(wheel), float(speed)))

    @property
    def fwd(self) -> np.ndarray:
        return np.array([np.cos(self.psi), np.sin(self.psi)])

    @property
    def right(self) -> np.ndarray:
        return np.array([np.sin(self.psi), -np.cos(self.psi)])

    def point(self, ahead: float, right: float = 0.0) -> np.ndarray:
        """World position of a body point: `ahead` of the rear axle, `right` of the centre line."""
        c, s = math.cos(self.psi), math.sin(self.psi)
        return np.array([self.x + ahead * c + right * s, self.y + ahead * s - right * c])

    def wheels(self) -> np.ndarray:
        """(4, 2): front-left, front-right, rear-left, rear-right contact points."""
        h, L = self.p.track_m / 2, self.p.wheelbase_m
        return np.array([self.point(L, -h), self.point(L, h), self.point(0, -h), self.point(0, h)])

    def step(self, dt: float) -> None:
        """Advance by dt (keep dt <= ~10 ms)."""
        p = self.p
        t_end = self.t + dt
        while self._queue and self._queue[0][0] <= t_end:
            _, self._wheel, self._speed = self._queue.popleft()
            self._target = (p.steer_rad(self._wheel), p.speed_mps(self._speed))
        target, v_t = self._target
        rate = math.radians(p.steer_rate_dps) * dt
        self.delta += min(max(target - self.delta, -rate), rate)
        if v_t > self.v:
            self.v += min((v_t - self.v) * dt / max(p.tau_v_s, dt), p.a_max * dt)
        else:
            self.v = max(v_t, self.v - p.a_coast * dt)
        # kinematic bicycle about the rear axle; + delta turns right (clockwise)
        self.psi -= self.v * math.tan(self.delta) / p.wheelbase_m * dt
        self.x += self.v * math.cos(self.psi) * dt
        self.y += self.v * math.sin(self.psi) * dt
        self.t = t_end
