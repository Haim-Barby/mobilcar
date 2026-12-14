"""RealCar configuration (`config/real_car.yaml`): link settings + the command mapping
wheel/speed % -> CH1/CH2. The mapping is the only place a percentage becomes a car value, and it
can never produce reverse (CH2 < 0x80): braking is always neutral (S13a: stops in < 0.25 s)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from app.real.protocol import NEUTRAL

REAL_CAR_YAML = Path(__file__).resolve().parent / "config" / "real_car.yaml"


@dataclass(frozen=True)
class LinkConfig:
    car_ip: str = "172.16.11.1"
    car_cmd_port: int = 23459
    local_cmd_port: int = 23459
    car_ctl_port: int = 23458
    video_port: int = 1234
    keepalive_hz: float = 20.0
    deadman_s: float = 0.3
    frame_restart_s: float = 3.0
    rcvbuf_kb: int = 512             # video SO_RCVBUF: ~2 s of stream; a longer stall drops, never queues


@dataclass(frozen=True)
class CommandMap:
    steer_trim: int = 0
    steer_right_max: int = 64
    steer_left_max: int = 64
    throttle_deadzone: int = 14
    throttle_max: int = 38
    # S13s: per-side saturation (CH1 units, 0 = off). The wheel keeps the same gain up to `steer_ext_knee`
    # of its deflection; only the last part (e.g. wheel > 95 / < 5) ramps on to the side's saturation.
    steer_right_sat: int = 0
    steer_left_sat: int = 0
    steer_ext_knee: float = 0.9

    def __post_init__(self):
        for sat, mx in ((self.steer_right_sat, self.steer_right_max), (self.steer_left_sat, self.steer_left_max)):
            if sat and not (mx <= sat <= 127):
                raise ValueError("steer_*_sat must be 0 (off) or in steer_*_max..127")
        if not 0.5 <= self.steer_ext_knee < 1.0:
            raise ValueError("steer_ext_knee must be in [0.5, 1)")
        if not (0 <= self.throttle_deadzone < self.throttle_max <= 127):
            raise ValueError("need 0 <= throttle_deadzone < throttle_max <= 127")
        if not (0 < self.steer_right_max <= 127 and 0 < self.steer_left_max <= 127):
            raise ValueError("steer maxima must be in 1..127")
        if abs(self.steer_trim) > 40:
            raise ValueError("steer_trim beyond +-40 is a wiring / config error")

    def ch1(self, wheel: float) -> int:
        w = 50.0 if not math.isfinite(wheel) else min(100.0, max(0.0, float(wheel)))
        d = (w - 50.0) / 50.0
        mx, sat = (self.steer_right_max, self.steer_right_sat) if d > 0 else (self.steer_left_max, self.steer_left_sat)
        a, k = abs(d), self.steer_ext_knee
        mag = a * mx
        if sat > mx and a > k:   # old gain up to the knee, then linear from k * mx to sat at full wheel
            mag = k * mx + (a - k) / (1.0 - k) * (sat - k * mx)
        off = math.copysign(mag, d)
        return max(0, min(255, round(NEUTRAL + self.steer_trim + off)))

    def ch2(self, speed: float) -> int:
        """speed % -> CH2, always >= 0x80 (hard no-reverse clamp)."""
        s = 0.0 if not math.isfinite(speed) else min(100.0, max(0.0, float(speed)))
        if s <= 0.0:
            return NEUTRAL
        v = self.throttle_deadzone + s / 100.0 * (self.throttle_max - self.throttle_deadzone)
        return max(NEUTRAL, min(NEUTRAL + self.throttle_max, round(NEUTRAL + v)))

    def channels(self, wheel: float, speed: float) -> tuple[int, int]:
        return self.ch1(wheel), self.ch2(speed)


@dataclass(frozen=True)
class RealCarConfig:
    link: LinkConfig = field(default_factory=LinkConfig)
    mapping: CommandMap = field(default_factory=CommandMap)

    @classmethod
    def from_yaml(cls, path: Path | str = REAL_CAR_YAML, **link_overrides) -> "RealCarConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(data) - {"link", "mapping"}
        if unknown:
            raise ValueError(f"unknown real_car.yaml sections: {sorted(unknown)}")
        link = _build(LinkConfig, data.get("link") or {})
        if link_overrides:
            link = _build(LinkConfig, {**link.__dict__, **link_overrides})
        return cls(link, _build(CommandMap, data.get("mapping") or {}))


def _build(kind, d: dict):
    names = {f.name for f in fields(kind)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown {kind.__name__} keys: {sorted(unknown)}")
    return kind(**d)
