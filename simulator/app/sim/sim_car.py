"""`SimCar`: the full-render simulator behind `CarInterface` (S8).

Virtual clock, headless: `get_frame()` advances the car to the next capture time
(VFR gaps from the noise model, or a fixed fps), scores the move with the `Referee`,
and renders the FPV frame there with `FpvRenderer`. `set_control()` sends the command
at capture time + processing time; the vehicle model adds its own actuator latency
(`latency_s`, 100 ms nominal) on top, so the command acts ~proc + latency after the
frame it was computed from, like on the real car.

Processing time (frame -> command): `proc_s=None` draws it from the noise model's
distribution (the real pipeline on the Gate 2a video; 12 ms without a noise model), so a
run does not depend on how loaded the machine is; a float fixes it; `"measured"` uses the
wall time between `get_frame()` and `set_control()` (live demo).

After a lane exit the referee puts the car back on the centre line; `reset_pending`
tells the driving loop to forget its history (the real car would be put back by hand).
"""
from __future__ import annotations

import time

import numpy as np

from app.sim.noise_model import NoiseModel
from app.sim.referee import Referee
from app.sim.render import FpvRenderer, RenderEffects
from app.sim.track_gen import Track
from app.sim.vehicle import CarParams, Vehicle
from app.vision.lane_detector import DetectorConfig

SUBSTEP_S = 0.01


class SimCar:
    def __init__(self, track: Track, car: CarParams, *, rng: np.random.Generator | None = None,
                 det_cfg: DetectorConfig | None = None, noise_model: NoiseModel | None = None,
                 effects: RenderEffects | None = None, fps: float | None = None,
                 proc_s: float | str | None = None, duration_s: float = 60.0, start_s: float = 0.0,
                 texture_seed: int | None = 0):
        self.track, self.car = track, car
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.nm = noise_model
        self.fps, self.proc_s, self.duration_s = fps, proc_s, duration_s
        self.renderer = FpvRenderer(track, car, det_cfg, effects, self.rng, texture_seed)
        x, y, psi = track.pose_at(start_s)
        self.veh = Vehicle(car, x, y, psi)
        self.ref = Referee(track, self.veh)
        self.t = 0.0
        self.idx = -1
        self.reset_pending = False
        self.stopped = False
        self._t_got = 0.0
        self.wall_render = 0.0
        self._next_gap = noise_model.gap_fn(self.rng) if noise_model is not None else None

    @property
    def size(self) -> tuple[int, int]:
        return self.renderer.size

    def _gap(self) -> float:
        if self.fps:
            return 1.0 / self.fps
        if self.nm is not None:
            return max(self._next_gap(), 1e-3)
        return 0.04

    def _advance(self, t_next: float) -> None:
        veh = self.veh
        moved = 0.0
        while veh.t < t_next - 1e-9:
            dt = min(SUBSTEP_S, t_next - veh.t)
            veh.step(dt)
            moved += abs(veh.v) * dt
        if self.ref.update(moved):
            self.reset_pending = True
            self.renderer.reset()

    # ---------- CarInterface ----------
    def get_frame(self) -> tuple[np.ndarray, float, int] | None:
        if self.stopped:
            return None
        if self.idx >= 0:
            t_next = self.t + self._gap()
            if t_next > self.duration_s:
                return None
            self._advance(t_next)
            self.t = t_next
        self.idx += 1
        w0 = time.perf_counter()
        frame = self.renderer.render_pose(self.veh, self.t)
        w1 = time.perf_counter()
        self.wall_render += w1 - w0
        self._t_got = w1
        return frame, self.t, self.idx

    def set_control(self, wheel: float, speed: float) -> None:
        if self.proc_s == "measured":
            proc = time.perf_counter() - self._t_got
        elif self.proc_s is not None:
            proc = float(self.proc_s)
        else:
            proc = self.nm.sample_proc_s(self.rng) if self.nm is not None else 0.012
        self.veh.command(self.t + min(max(proc, 1e-3), 0.2), wheel, speed)

    def stop(self) -> None:
        self.veh.command(self.t, 50.0, 0.0)
        self.stopped = True

    # ---------- for the loop / debug ----------
    def take_reset(self) -> bool:
        r, self.reset_pending = self.reset_pending, False
        return r

    def truth(self) -> dict:
        """Ground truth at the current frame (sim debug columns)."""
        return {"sim_cte_m": self.ref.cte, "sim_v_mps": self.veh.v, "sim_delta_deg": float(np.degrees(self.veh.delta)),
                "sim_kappa": float(self.track.kappa[self.ref.hint]), "sim_exits": self.ref.exits,
                "sim_laps": self.ref.laps}
