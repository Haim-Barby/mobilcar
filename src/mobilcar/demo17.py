"""Demo 17 (v12.0): the mirror guard, on top of demo 16 (v11.0 wide U entry).

Only run_demo17.py loads this module; every other demo, config and shared module is unchanged.

The problem (sim study 2026-12-11, 24 runs of demo 16): when the line runs out of the picture in a sharp turn,
ASG4's edge tracker switches to HOLD and its first HOLD frame often reads the line MIRRORED to the other side of
the car: the last good frame had the far point at e_far +2.4..+6.7 (line well to the right, a right turn), the
first HOLD frame at -4..-8 (far left). The HOLD then steers full LEFT in the middle of the right hump and the car
leaves the road. This was 9 of the 15 exits of demo 16 in the sim, and the same pattern shows in the real videos
(the hump at track 170 cm in runs 20:17 and 20:58).

The guard: if the first HOLD frame's e_far has the opposite sign to the last tracked frame's e_far, the last
tracked |e_far| was at least pre_ef and the jump is at least jump, the reading is treated as a mirror image and
the wheel is held at the lock on the LAST TRACKED side (full right / full left) until the line is tracked again,
for at most max_s. Over 993 HOLD episodes in the sim it fired 16 times; it was right 15 times, and once on a
near-straight. Over 8 real videos (open loop) it fired 0-4 times per run.

Settings come from the config's "_demo17" section (config/real_car_v12_mirror.json). load_config() skips
sections whose names start with "_", so run.py and the other demos never see them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import asg_engine


@dataclass
class MirrorGuardConfig:
    enabled: bool = True
    pre_ef: float = 1.0     # last tracked |e_far| at least this (lane widths): the turn was clearly to one side
    jump: float = 2.0       # first HOLD e_far at least this far from it, on the other side
    max_s: float = 2.0      # hold the lock at most this long (the sim hump takes ~1.8 s; spin guard is 4.5 s)
    wheel_right: float = 100.0
    wheel_left: float = 0.0
    # Bend veto (2026-12-13, demo 13; 0 = off = the original guard). The guard does not arm when the curve lane (circle
    # fit of the centre line on the ground, AsgPipeline.bend_ahead) saw a sharp bend to the OTHER side within the last
    # veto_s: a bend of >= veto_deg with a radius <= veto_r m. Run 16:30 (15.7 s): at a LEFT U entry the curve lane read
    # -10..-18 deg / 0.06-0.12 m, then ONE tracked frame jumped to e_far +2.0 and the guard held full RIGHT: off the
    # board. Where the same one-frame jump was a real right turn (12:15 68.2 s, 14:29 19.8 / 31.6 s) the curve lane
    # had just read +35..+82 deg / 0.07-0.12 m, so those keep the guard.
    veto_s: float = 0.0
    veto_deg: float = 10.0
    veto_r: float = 0.29


class MirrorGuard:
    """Per-pipeline state; apply() runs right after AsgPipeline.hold_flip, before the spin guard and U logic."""

    def __init__(self, cfg: MirrorGuardConfig):
        self.cfg = cfg
        self.last_ef: float | None = None   # e_far of the last tracked (not HOLD) frame
        self.in_hold = False
        self.active = False
        self.side = 0
        self.t0 = 0.0
        self.fired = 0
        self.vetoed = 0
        self.bend: tuple[float, int] | None = None   # (t, side) of the last sharp bend the curve lane saw

    def note_bend(self, t: float, b) -> None:
        """b = AsgPipeline.sharp_last: (turn deg + = right, radius m, ...) or None."""
        c = self.cfg
        if b is not None and abs(b[0]) >= c.veto_deg and b[1] <= c.veto_r:
            self.bend = (t, 1 if b[0] > 0.0 else -1)

    def apply(self, wheel: float, t: float, mode: str, tracked: bool, e_far: float) -> tuple[float, bool]:
        """Returns (wheel, changed)."""
        c = self.cfg
        if mode != "hold":
            self.in_hold = self.active = False
            if tracked:
                self.last_ef = e_far
            return wheel, False
        if not self.in_hold:                         # the first HOLD frame decides
            self.in_hold = True
            p = self.last_ef
            if p is not None and p * e_far < 0.0 and abs(p) >= c.pre_ef and abs(e_far - p) >= c.jump:
                side = 1 if p > 0.0 else -1
                if c.veto_s > 0.0 and self.bend is not None and self.bend[1] == -side and t - self.bend[0] <= c.veto_s:
                    self.vetoed += 1                 # the ground bend says the other way: let the HOLD steer
                else:
                    self.active, self.side, self.t0 = True, side, t
                    self.fired += 1
        if not self.active:
            return wheel, False
        if t - self.t0 > c.max_s:
            self.active = False
            return wheel, False
        lock = c.wheel_right if self.side > 0 else c.wheel_left
        if (wheel - 50.0) * self.side < (lock - 50.0) * self.side:
            return lock, True
        return wheel, False


def load_demo17(path: str | Path) -> MirrorGuardConfig | None:
    """The "_demo17" section of a config file, or None if it has none."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    sec = data.get("_demo17")
    if not sec:
        return None
    mg = sec.get("mirror_guard", {})
    cfg = MirrorGuardConfig(**{k: v for k, v in mg.items() if not k.startswith("_")})
    return cfg if cfg.enabled else None


_installed: MirrorGuardConfig | None = None


def install(cfg: MirrorGuardConfig) -> None:
    """Add the mirror guard to AsgPipeline in THIS process only (run_demo17.py / the sim tools)."""
    global _installed
    if _installed is not None:
        _installed = cfg
        return
    _installed = cfg
    hold_flip = asg_engine.AsgPipeline.hold_flip
    step = asg_engine.AsgPipeline.step

    def hold_flip_mg(self, wheel, t, mode, tracked, e_far=0.0):
        wheel = hold_flip(self, wheel, t, mode, tracked, e_far)
        g = self.__dict__.get("_mirror")
        if g is None:
            g = self.__dict__["_mirror"] = MirrorGuard(_installed)
        wheel, changed = g.apply(wheel, t, mode, tracked, e_far)
        if changed:
            self._set_history(t, wheel=wheel)      # the delay model replays what is sent
        return wheel

    def step_mg(self, frame, t, **kw):
        res = step(self, frame, t, **kw)
        g = self.__dict__.get("_mirror")
        if g is not None and _installed.veto_s > 0.0:
            g.note_bend(t, getattr(self, "sharp_last", None))
        if g is not None and g.active:
            res.detection.source += "/mirror"
        return res

    asg_engine.AsgPipeline.hold_flip = hold_flip_mg
    asg_engine.AsgPipeline.step = step_mg
