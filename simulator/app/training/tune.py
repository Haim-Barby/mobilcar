"""Optuna tuning of the PD and Pure Pursuit controllers on the bypass sim (S9).

    python -m app.training.tune --controller pd|pp [--trials 60] [--seeds 8] [--workers 6] [--car real]
        [--tracks video oval s_bend chicane rand1 rand2 rand3 rand4] [--out data/tune/<controller>]

Objective (PLAN §1 row 4): p10 over tracks x seeds (a different car per run, `train_seed`) of the distance to the first exit,
runs cut at 60 s; randomised cars (car.yaml ranges) and perception noise, 100 ms latency
is NOT fixed (each car draws its own, 0.05-0.25 s). Training only: the hold-out track and
the hold-out seeds (>= 100) are never seen here; `holdout_report.py` scores the top-k.
At most 8 parameters per controller (PLAN §1 row 9, §4 ControllerConfig); everything else
is fixed from car.yaml / physics: wheelbase, cam_forward, latency_s, steer_deadzone,
speed_curve, a_coast, max_wheel_deflection.
Not tuned here (no sanity check in the bypass, so only measurable in full render): the
selector trust thresholds and the BEV sanity limits.

Real-video guard (app/training/real_guard.py): each trial's controller is first replayed on
the cached Gate 2a video states; more wheel saturation or >= 50 % steps than the default
config (+ margin) -> not simulated, scored 0 and marked infeasible (TPE constraints). The
first, unguarded PD study pinned the wheel on 290 of 712 real frames (default 34).

Trial 0 is the default config, so the study can only report an improvement over it.
Results: `<out>/trials.csv` (all trials) and `<out>/top.yaml` (the top-k configs).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import optuna
import yaml

from app.control.pd_image import PDImageConfig
from app.control.pure_pursuit import PurePursuitConfig
from app.sim import track_gen
from app.training import real_guard
from app.training.benchmark import RunSpec, _job, _worker_init

TRAIN_TRACKS = ("video", "oval", "s_bend", "chicane", "rand1", "rand2", "rand3", "rand4")

# name: (low, high, log)
PD_SPACE = {
    "kp": (0.2, 1.5, True),
    "kd": (0.0, 0.3, False),
    "kf": (0.0, 1.0, False),
    "v_max": (35.0, 90.0, False),
    "v_min": (18.0, 40.0, False),
    "k_curv": (0.0, 4.0, False),
    "k_bend": (0.0, 3.0, False),
    "k_err": (0.0, 3.0, False),
}
PP_SPACE = {
    "L0": (1.0, 3.0, False),
    "k_v": (0.0, 0.3, False),
    "a_lat_max": (1.5, 12.0, True),     # lane widths / s^2 (default 4.29 = 1.5 m/s^2 / 0.35 m)
    "v_max": (40.0, 95.0, False),
    "steer_gain": (0.6, 1.8, False),
    "k_err": (0.0, 3.0, False),
    "conf_full": (0.1, 0.8, False),
}
SPACES = {"pd": PD_SPACE, "pp": PP_SPACE}


def spec_for(controller: str, params: dict, duration_s: float = 60.0, car: str = "default",
             pp_base: PurePursuitConfig | None = None) -> RunSpec:
    """PP runs keep the default PD (the selector's fallback; in the bypass PP always drives).
    `pp_base`: the fixed (untuned) PP fields, e.g. the micro car's geometry for `--car real`."""
    if controller == "pd":
        return RunSpec(pd_cfg=replace(PDImageConfig(), **params), controller="pd", duration_s=duration_s, car=car)
    return RunSpec(pp_cfg=replace(pp_base or PurePursuitConfig(), **params), controller="pp", duration_s=duration_s,
                   car=car)


def score(results) -> dict:
    d = np.array([r.distance_to_first_exit_m for r in results])
    return {"p10": float(np.percentile(d, 10)), "exits": int(sum(r.exits for r in results)),
            "dist_mean": float(np.mean([r.distance_total_m for r in results])),
            "laps": int(sum(r.laps for r in results)), "clean": int(sum(r.exits == 0 for r in results))}


def evaluate(pool, controller: str, params: dict, tracks, seeds, duration_s: float = 60.0, car: str = "default",
             pp_base: PurePursuitConfig | None = None) -> dict:
    spec = spec_for(controller, params, duration_s, car, pp_base)
    jobs = [("bypass", t, train_seed(i, s), spec) for i, t in enumerate(tracks) for s in seeds]
    return score(list(pool.map(_job, jobs)))


SEED_BASE = 1000   # training car seeds; hold-out seeds are 100.. (holdout_report.py)


def train_seed(track_idx: int, s: int) -> int:
    """A different car for every (track, seed) run. With one car per seed across all tracks
    the p10 of 8 tracks x 6 seeds was just the worst car (seed 0 exits within 1-4 m on every
    track with any config: 8/48 runs = 17 % > 10 %), so the objective was flat."""
    return SEED_BASE + 50 * track_idx + s


def default_params(controller: str, start: Path | None = None) -> dict:
    """Trial 0: the controller defaults, or the `start` yaml's section (e.g. tuned.yaml)."""
    if controller == "pd":
        cfg = PDImageConfig.from_yaml(start) if start else PDImageConfig()
    else:
        cfg = PurePursuitConfig.from_yaml(start) if start else PurePursuitConfig()
    return {k: float(getattr(cfg, k)) for k in SPACES[controller]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Optuna tuning on the bypass sim")
    ap.add_argument("--controller", choices=("pd", "pp"), required=True)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--tracks", nargs="+", help="default: TRAIN_TRACKS, or track_gen.MICRO_TRAIN with --car real")
    ap.add_argument("--car", default="default", help="car profile (benchmark --car): default | real (S14)")
    ap.add_argument("--start", type=Path, help="trial 0 from this yaml (e.g. tuned.yaml) instead of the defaults")
    ap.add_argument("--pp-base", type=Path, help="fixed PP fields (geometry, latency) from this yaml")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--sampler-seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    a.tracks = a.tracks or list(track_gen.MICRO_TRAIN if a.car.startswith("real") else TRAIN_TRACKS)
    pp_base = PurePursuitConfig.from_yaml(a.pp_base) if a.pp_base else None
    if any(t in track_gen.HOLDOUT_IDS for t in a.tracks):
        raise SystemExit("the hold-out track is never used for tuning")
    out = a.out or Path("data/tune") / a.controller
    out.mkdir(parents=True, exist_ok=True)
    space, seeds = SPACES[a.controller], list(range(a.seeds))
    rows: list[dict] = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
        seed=a.sampler_seed, constraints_func=lambda t: t.user_attrs["constraint"]))
    study.enqueue_trial(default_params(a.controller, a.start))
    guard_rows = real_guard.load_cache()
    base = real_guard.replay(guard_rows, a.controller)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as pool:
        def objective(trial: optuna.Trial) -> float:
            params = {k: trial.suggest_float(k, lo, hi, log=log) for k, (lo, hi, log) in space.items()}
            spec = spec_for(a.controller, params, car=a.car, pp_base=pp_base)
            g = real_guard.replay(guard_rows, a.controller, spec.pd_cfg, spec.pp_cfg)
            ok = real_guard.passes(g, base)
            trial.set_user_attr("constraint", [g.sat - base.sat * real_guard.SAT_MARGIN - 5,
                                               g.big_steps - base.big_steps - real_guard.STEP_MARGIN])
            if ok:
                sc = evaluate(pool, a.controller, params, a.tracks, seeds, a.duration, a.car, pp_base)
            else:      # fails the real-video guard: not simulated, scored 0
                sc = {"p10": 0.0, "exits": -1, "dist_mean": 0.0, "laps": 0, "clean": 0}
            sc.update(real_ok=ok, real_sat=g.sat, real_big_steps=g.big_steps)
            for k, v in sc.items():
                trial.set_user_attr(k, v)
            rows.append({"trial": trial.number, **sc, **params})
            print(f"#{trial.number:3d} real {'ok ' if ok else 'BAD'} sat {g.sat:3d} steps {g.big_steps:2d}  p10 {sc['p10']:6.2f}  exits {sc['exits']:4d}  clean {sc['clean']:3d}/"
                  f"{len(a.tracks) * len(seeds)}  dist {sc['dist_mean']:6.1f}  "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
            return sc["p10"]
        study.optimize(objective, n_trials=a.trials)

    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # top-k by p10, ties broken by fewer exits then more distance
    best = sorted([r for r in rows if r["real_ok"]], key=lambda r: (-r["p10"], r["exits"], -r["dist_mean"]))[: a.top_k]
    top = [{"trial": r["trial"], "train": {k: r[k] for k in ("p10", "exits", "clean", "dist_mean", "laps", "real_sat", "real_big_steps")},
            "params": {k: round(float(r[k]), 4) for k in space}} for r in best]
    meta = {"controller": a.controller, "car": a.car, "trials": a.trials, "tracks": a.tracks, "seeds": seeds,
            "duration_s": a.duration, "default": next(r for r in rows if r["trial"] == 0)}
    (out / "top.yaml").write_text(yaml.safe_dump({"meta": json.loads(json.dumps(meta)), "top": top},
                                                 sort_keys=False), encoding="utf-8")
    print(f"default p10 {meta['default']['p10']:.2f} -> best p10 {best[0]['p10']:.2f} (trial {best[0]['trial']}); "
          f"{time.perf_counter() - t0:.0f} s -> {out / 'top.yaml'}")


if __name__ == "__main__":
    main()
