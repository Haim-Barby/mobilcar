"""Record a full-render sim race (S8): SimCar -> pipeline -> races/sim_<track>/.

    python -m app.run_sim --track video [--seed 0] [--duration 60] [--controller pd|pp]
        [--latency 0.1] [--randomize] [--fps 25] [--no-overlay] [--plain-overlay] [--show]
        [--out races/sim_<track>]

Same outputs as run_video (original.mp4 = the rendered FPV, overlay.mp4, telemetry.csv,
debug.csv, summary.json), plus ground-truth debug columns from the simulator (true CTE,
speed, wheel angle, exits and laps so far) and the race score in summary.json.
The car is the nominal car.yaml (or one random draw with --randomize) with latency fixed
at --latency (100 ms default, the Gate 2b condition). Frame times follow the noise model's
VFR gaps unless --fps is given; the recorded mp4 is encoded at the mean rate.

Demo overlay (S8c, default; --plain-overlay = the run_video one): the detector's matched edge
runs (left green, right blue), centre-line runs (yellow rings) and fit points, plus a panel
with the active controller (PD / PP) and the selector's trust, the BEV sanity result, and
the simulator's ground truth (CTE, speed, exits, laps). --show opens a live window paced to
real time (q quits); the recording is still written.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from app.control.pd_image import PDImageConfig
from app.control.pure_pursuit import PurePursuitConfig
from app.pipeline import Pipeline
from app.run_video import BEV_DEBUG, drive
from app.sim import track_gen
from app.sim.noise_model import NoiseModel
from app.sim.sim_car import SimCar
from app.sim.vehicle import CarParams
from app.telemetry.recorder import RaceRecorder

SIM_DEBUG = ("sim_cte_m", "sim_v_mps", "sim_delta_deg", "sim_kappa", "sim_exits", "sim_laps")


def demo_info(r, truth: dict | None) -> dict:
    """Panel content of the demo overlay for one pipeline step (+ the sim's ground truth)."""
    lines = []
    if truth:
        lines.append(f"true CTE {100 * truth['sim_cte_m']:+5.1f} cm   v {truth['sim_v_mps']:.2f} m/s")
        lines.append(f"exits {truth['sim_exits']}   laps {truth['sim_laps']}")
    lines.append(f"det {r.ms['det']:.1f} ms  total {r.ms['total']:.1f} ms")
    return {"det": r.det, "active": r.active, "trust": r.trust, "sanity": r.sanity, "lines": lines}


def run(track_id: str, out: Path, *, seed: int = 0, duration_s: float = 60.0, controller: str = "pd",
        latency_s: float | None = 0.1, randomize: bool = False, fps: float | None = None,
        overlay: bool = True, pd_cfg: PDImageConfig | None = None,
        pp_cfg: PurePursuitConfig | None = None, rich: bool = True, show: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    car = CarParams.from_yaml(rng=rng if randomize else None)
    if latency_s is not None:
        car = replace(car, latency_s=latency_s)
    track = track_gen.get_track(track_id, lane_w=car.lane_w_m)
    nm = NoiseModel.load()
    sim = SimCar(track, car, rng=rng, noise_model=nm, fps=fps, duration_s=duration_s, texture_seed=seed)
    pipe = Pipeline(pd_cfg=pd_cfg, controller=controller, pp_cfg=pp_cfg)
    rec_fps = fps or 25.0
    extra_cols = (BEV_DEBUG if controller == "pp" else ()) + SIM_DEBUG
    rec = RaceRecorder(out, rec_fps, sim.size, write_overlay=overlay, debug_extra=extra_cols)
    wall = time.perf_counter()
    try:
        drive(sim, pipe, rec, overlay=overlay, write_original=True, on_frame=lambda i, t, r: sim.truth(),
              info=demo_info if rich else None, show=show)
    finally:
        sim.stop()
        score = sim.ref.scores()
        summary = rec.close({"mode": "sim_full", "track": track_id, "seed": seed, "holdout": track.holdout,
                             "controller": "pd_image" if controller == "pd" else "pure_pursuit+pd_fallback",
                             "latency_s": car.latency_s, "randomized_car": randomize,
                             "wall_s": round(time.perf_counter() - wall, 2),
                             "realtime_factor": round(sim.t / max(time.perf_counter() - wall, 1e-9), 2),
                             "score": score})
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="video", help="video, oval, s_bend, chicane, holdout or rand<seed>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--controller", choices=("pd", "pp"), default="pd")
    ap.add_argument("--latency", type=float, default=0.1)
    ap.add_argument("--randomize", action="store_true", help="draw the car from car.yaml ranges")
    ap.add_argument("--fps", type=float, help="fixed frame rate instead of the noise model's VFR gaps")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--plain-overlay", action="store_true", help="the run_video overlay, without the demo panel")
    ap.add_argument("--show", action="store_true", help="live window, paced to real time (q quits)")
    ap.add_argument("--pd-config", type=Path)
    ap.add_argument("--pp-config", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    suffix = "" if a.controller == "pd" else f"_{a.controller}"
    out = a.out or Path("races") / f"sim_{a.track}{suffix}"
    s = run(a.track, out, seed=a.seed, duration_s=a.duration, controller=a.controller, latency_s=a.latency,
            randomize=a.randomize, fps=a.fps, overlay=not a.no_overlay,
            pd_cfg=PDImageConfig.from_yaml(a.pd_config) if a.pd_config else None,
            pp_cfg=PurePursuitConfig.from_yaml(a.pp_config) if a.pp_config else None,
            rich=not a.plain_overlay, show=a.show)
    print(f"{out}: {s['frames']} frames, {s['duration_s']} s, x{s['realtime_factor']} real time, "
          f"proc p50 {s['proc_ms_p50']} ms; score {json.dumps(s['score'])}")


if __name__ == "__main__":
    main()
