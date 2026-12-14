"""Controller selector (stage 3b): Pure Pursuit on BEV, or PD in image space.

`mode="pd"` always drives the image-space PD (the Gate 2a controller).
`mode="pp"` drives Pure Pursuit while the BEV geometry is trusted and falls
back to PD otherwise. Trust is an exponential average of the per-frame BEV
sanity check (bev.sanity_check) over the frames where it can be tested (two
or more lines seen); frames with fewer lines leave it unchanged. Hysteresis
(drop below `trust_off`, regain above `trust_on`) stops flip-flopping. With no
BEV state at all (nothing detected yet) it uses PD, which stops the car.
On a switch the newly active controller is reset, so PD's derivative term
does not see a jump from a stale error.

Handoff smoothing (S8: in the full-render sim the selector switched every 2-3 s and the
wheel jumped by a median 4-9 %, up to 26 % PP->PD and 70 % PD->PP, against ~2 % a frame
otherwise):
- crossfade: for `blend_s` after a switch the command moves linearly from the last
  command sent to the new controller's output;
- dwell: back to PP only after `min_pd_s` on PD. The fallback PP -> PD stays immediate
  (it is the safe direction).

Re-lock ramp (S9b): on real video every >= 50 % frame-to-frame wheel step was the first frame
after a run of held states (filter tier 3), when perception re-locks. For `relock_frames`
frames after a held run the wheel moves 1/n of the remaining way per frame (n = frames left),
so the servo sees an n-frame ramp instead of one step. Both modes; speed is not ramped.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml

from app.control.pd_image import Command, PDImageController
from app.control.pure_pursuit import PurePursuit
from app.vision.bev import Sanity
from app.vision.lane_state import LaneState


@dataclass(frozen=True)
class SelectorConfig:
    mode: str = "pd"          # "pd" | "pp"
    trust_alpha: float = 0.2  # weight of each tested frame
    trust_off: float = 0.5    # PP -> PD below this
    trust_on: float = 0.7     # PD -> PP above this
    trust_init: float = 1.0   # the nominal camera is trusted until the check says otherwise
    blend_s: float = 0.15     # crossfade after a switch (0 = hard switch)
    min_pd_s: float = 0.5     # time on PD before PP may take over again (0 = no dwell)
    relock_frames: int = 0    # wheel ramp length after a held run (0/1 = no ramp; S9b)

    @classmethod
    def from_yaml(cls, path: Path | str, mode: str = "pd") -> "SelectorConfig":
        """The `selector:` section of a combined controller file (tuned.yaml); defaults if absent.
        `mode` is the run's controller choice, never read from the file."""
        data = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("selector") or {}
        names = {f.name: f.type for f in fields(cls)}
        unknown = set(data) - (set(names) - {"mode"})
        if unknown:
            raise ValueError(f"unknown selector config keys: {sorted(unknown)}")
        return replace(cls(mode=mode), **{k: (int(v) if names[k] in ("int", int) else float(v))
                                          for k, v in data.items()})


@dataclass(frozen=True)
class Selection:
    cmd: Command
    active: str               # "pp" | "pd"
    trust: float


class ControllerSelector:
    def __init__(self, pd: PDImageController, pp: PurePursuit | None = None,
                 cfg: SelectorConfig | None = None):
        self.cfg = cfg or SelectorConfig()
        if self.cfg.mode not in ("pd", "pp"):
            raise ValueError(f"unknown controller mode {self.cfg.mode!r}")
        if self.cfg.mode == "pp" and pp is None:
            raise ValueError("mode 'pp' needs a PurePursuit controller")
        self.pd, self.pp = pd, pp
        self.history = None        # S14c CommandHistory: gets every SENT command (see attach_history)
        self.reset()

    def attach_history(self, history) -> None:
        """S14c: share one command history between the selector (which pushes the sent command)
        and the controllers (which predict the pose at landing from it when `lat_comp` is on)."""
        self.history = history
        self.pd.history = history
        if self.pp is not None:
            self.pp.history = history

    def reset(self) -> None:
        self.trust = self.cfg.trust_init
        self.use_pp = self.cfg.mode == "pp"
        self.active = "pd"
        self._t_switch: float | None = None
        self._from: Command | None = None      # command sent just before the last switch
        self._last: Command | None = None
        self._held = False                     # previous image state was held (tier 3)
        self._relock_left = 0
        if self.history is not None:
            self.history.reset()

    def _sent(self, cmd: Command, t: float) -> None:
        self._last = cmd
        if self.history is not None:
            self.history.push(t, cmd.wheel, cmd.speed)

    def update_trust(self, sanity: Sanity | None) -> None:
        if sanity is None or sanity.ok is None:
            return
        c = self.cfg
        self.trust += c.trust_alpha * (float(sanity.ok) - self.trust)
        if self.use_pp and self.trust < c.trust_off:
            self.use_pp = False
        elif not self.use_pp and self.trust > c.trust_on:
            self.use_pp = True

    def _relock(self, image_state: LaneState | None, cmd: Command) -> Command:
        held = image_state is not None and image_state.fallback_tier == 3
        # a ramp keeps running through held frames: one good frame between two held runs
        # changes the held state, so the next held frame would otherwise step (real video 98 %)
        if not held and self._held and image_state is not None and self.cfg.relock_frames > 1:
            self._relock_left = self.cfg.relock_frames          # first frame after a held run
        self._held = held
        if self._relock_left > 0 and self._last is not None and cmd.speed > 0:
            cmd = replace(cmd, wheel=self._last.wheel + (cmd.wheel - self._last.wheel) / self._relock_left)
            self._relock_left -= 1
        return cmd

    def step(self, image_state: LaneState | None, bev_state: LaneState | None,
             sanity: Sanity | None, t: float) -> Selection:
        if self.cfg.mode == "pd":
            cmd = self._relock(image_state, self.pd.step(image_state, t))
            self._sent(cmd, t)
            return Selection(cmd, "pd", self.trust)
        c = self.cfg
        self.update_trust(sanity)
        want = "pp" if self.use_pp and bev_state is not None else "pd"
        if (want == "pp" and self.active == "pd" and self._t_switch is not None
                and t - self._t_switch < c.min_pd_s):
            want = "pd"                                    # dwell on PD before handing back
        if want != self.active:
            (self.pp if want == "pp" else self.pd).reset()
            self.active = want
            self._t_switch, self._from = t, self._last
        cmd = self.pp.step(bev_state, t) if want == "pp" else self.pd.step(image_state, t)
        if self._from is not None and c.blend_s > 0 and t - self._t_switch < c.blend_s and cmd.speed > 0:
            a = max(t - self._t_switch, 0.0) / c.blend_s
            f = self._from
            cmd = replace(cmd, wheel=f.wheel + a * (cmd.wheel - f.wheel), speed=f.speed + a * (cmd.speed - f.speed))
        cmd = self._relock(image_state, cmd)
        self._sent(cmd, t)
        return Selection(cmd, want, self.trust)
