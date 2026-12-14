"""Benchmark: N tracks x seeds in the simulator -> one `BenchmarkResult` per run + an aggregate.

    python -m app.training.benchmark [--tracks video oval s_bend chicane holdout] [--seeds 5] [--car real]
        [--duration 60] [--mode bypass|full|both] [--controller pd|pp] [--latency 0.1]
        [--pd-config y] [--pp-config y] [--no-randomize] [--no-noise] [--workers N] [--out dir]

Two sim modes (PLAN stage 4):
- `bypass`: no rendering, no detector. At each frame time (VFR gaps from the noise model)
  the bypass emits a LaneState for the car's pose, the PD controller (or, with
  `--controller pp`, Pure Pursuit on its BEV projection) turns it into a command. >= 100x real time on one core: the Optuna mode.
- `full`: `SimCar` renders the FPV frame (app/sim/render.py) and the real pipeline
  (detector + filter + controller selector, app/pipeline.py) drives it. For validation,
  the hold-out and recordings. The detector costs ~7 ms a frame, so one run is ~3-4x real
  time; `--workers` runs the (track, seed) pairs in parallel processes.
The same seed gives the same car draw in both modes, so `bypass_vs_full_gap` compares like
with like: (p10_full - p10_bypass) / p10_bypass over the same runs.

In both modes the command is sent at frame time + processing time and reaches the
actuators `latency_s` later (vehicle FIFO, 100 ms nominal; `--latency` fixes it for every
car draw). Between frames the vehicle integrates in steps of <= 10 ms. Scoring (exits,
laps, distance to the first exit) is `app/sim/referee.py`. CTE values are in metres (the
run's `lane_w_m` converts them to lane widths).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from app.control.latency_comp import CommandHistory, PredictModel
from app.control.pd_image import PDImageConfig, PDImageController
from app.control.pure_pursuit import PurePursuit, PurePursuitConfig
from app.control.selector import ControllerSelector, SelectorConfig
from app.sim import track_gen
from app.sim.bypass import Bypass
from app.sim.calibrate_bypass import CALIB_YAML
from app.sim.noise_model import DEFAULT_PATH as NOISE_YAML
from app.sim.noise_model import REAL_HARD_PATH as NOISE_REAL_HARD_YAML
from app.sim.noise_model import REAL_PATH as NOISE_REAL_YAML
from app.sim.noise_model import NoiseModel
from app.sim.referee import Referee
from app.sim.vehicle import CAR_YAML, CarParams, Vehicle, car_yaml_path
from app.vision.bev import BevProjector, SanityConfig
from app.vision.edge_track import EdgeTrackConfig
from app.vision.lane_detector import DetectorConfig

SUBSTEP_S = 0.01
MODES = ("bypass", "full")


@dataclass
class BenchmarkResult:
    config_hash: str
    sim_mode: str
    track_id: str
    seed: int
    duration_s: float
    distance_to_first_exit_m: float
    distance_total_m: float
    laps: int
    exits: int
    first_exit_t: float | None
    max_abs_cte: float
    mean_abs_cte: float
    lap_times: list[float] = field(default_factory=list)
    proc_ms_p50: float = 0.0
    proc_ms_p95: float = 0.0
    fps: float = 0.0
    # extras (not in PLAN §4, useful for tuning and debugging)
    holdout: bool = False
    lane_w_m: float = 0.0
    mean_speed_mps: float = 0.0
    realtime_factor: float = 0.0
    controller: str = "pd"
    pp_share: float = 0.0          # full mode, --controller pp: share of frames driven by PP
    car: dict = field(default_factory=dict)
    segments: dict = field(default_factory=dict)   # S14w: per-segment |CTE| / wheel margin (referee)
    we_frames: int = 0             # S14w: frames where the wide entry asked for an offset
    we_false: int = 0              # S14w: ... while the true radius ahead (0.75 m) was >= R_min (false trigger)
    n_frames: int = 0
    falls: list = field(default_factory=list)      # S14r restart mode: {t, s, spot, side} per fall

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass(frozen=True)
class RunSpec:
    """Everything that defines a run except (track, seed, mode); picklable for the workers."""
    pd_cfg: PDImageConfig = field(default_factory=PDImageConfig)
    pp_cfg: PurePursuitConfig | None = None
    controller: str = "pd"
    duration_s: float = 60.0
    randomize: bool = True
    noise: bool = True
    latency_s: float | None = None
    cfg_hash: str = ""
    sel_cfg: SelectorConfig | None = None      # S9b: selector / BEV sanity (None = defaults)
    san_cfg: SanityConfig | None = None
    car: str = "default"                       # S14: car profile ('default' = car.yaml, 'real' = car_real.yaml)
    edge_cfg: EdgeTrackConfig | None = None    # S14q: tracked-edge fallback (full render only; None = off)
    restart: bool = False                      # S14r: a wheel past an edge line = fall, restart at the start
    shoulder_m: float = 0.0                    # S14r restart mode: allowance past the outer line (m)
    det_over: tuple = ()                       # S14v: (key, value) DetectorConfig overrides from the config's
                                               #   `detector:` section (full render only; () = real.yaml)


NOISE_FOR_CAR = {"default": NOISE_YAML, "real": NOISE_REAL_YAML, "real_hard": NOISE_REAL_HARD_YAML,
                 "real_board": NOISE_REAL_YAML}


# S14r: the controller's own model (latency comp, BEV camera) stays what the real car runs with
CONTROLLER_CAR = {"real_board": "real"}


def noise_path(car: str) -> Path:
    return NOISE_FOR_CAR.get(car, NOISE_YAML)


def draw_car(seed: int, spec: RunSpec) -> tuple[np.random.Generator, CarParams]:
    """The run's rng and car. Same seed -> same car in both modes."""
    rng = np.random.default_rng(seed)
    car = CarParams.from_yaml(car_yaml_path(spec.car), rng=rng if spec.randomize else None)
    if spec.latency_s is not None:
        car = replace(car, latency_s=spec.latency_s)
    return rng, car


def config_hash(pd_cfg: PDImageConfig, extra: str = "", car: str = "default") -> str:
    blob = json.dumps(asdict(pd_cfg), sort_keys=True) + extra
    for p in (car_yaml_path(car), noise_path(car), CALIB_YAML):
        if Path(p).exists():
            blob += Path(p).read_text(encoding="utf-8")
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def spec_hash(spec: RunSpec) -> str:
    extra = f"{spec.randomize}{spec.noise}"
    if spec.controller != "pd" or spec.latency_s is not None:   # old hashes stay valid for plain PD runs
        extra += f"{spec.controller}{spec.latency_s}{json.dumps(asdict(spec.pp_cfg or PurePursuitConfig()))}"
    for c in (spec.sel_cfg, spec.san_cfg):      # S9b; absent -> old hashes unchanged
        if c is not None:
            extra += json.dumps(asdict(c), sort_keys=True)
    if spec.car != "default":
        extra += f"car={spec.car}"
    if spec.edge_cfg is not None and spec.edge_cfg.enabled:     # S14q; off -> old hashes unchanged
        extra += json.dumps(asdict(spec.edge_cfg), sort_keys=True)
    if spec.restart:
        extra += f"restart{spec.shoulder_m}"
    if spec.det_over:                           # S14v; absent -> old hashes unchanged
        extra += f"det={sorted(spec.det_over)}"
    return config_hash(spec.pd_cfg, extra, spec.car)


def _result(spec: RunSpec, mode: str, track: track_gen.Track, seed: int, car: CarParams, ref: Referee,
            t: float, wall: float, frames: int, proc_ms: list[float], **extra) -> BenchmarkResult:
    pm = np.asarray(proc_ms) if proc_ms else np.zeros(1)
    return BenchmarkResult(
        config_hash=spec.cfg_hash, sim_mode=mode, track_id=track.id, seed=seed, duration_s=round(t, 3),
        **ref.scores(),
        proc_ms_p50=round(float(np.percentile(pm, 50)), 4), proc_ms_p95=round(float(np.percentile(pm, 95)), 4),
        fps=round(frames / max(t, 1e-9), 2), holdout=track.holdout, lane_w_m=round(car.lane_w_m, 4),
        mean_speed_mps=round(ref.odo / max(t, 1e-9), 3), realtime_factor=round(t / max(wall, 1e-9), 1),
        car={k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(car).items() if k != "speed_curve"},
        **extra)


def run_bypass(track_id: str, seed: int, spec: RunSpec, det_cfg: DetectorConfig | None = None,
               noise_model: NoiseModel | None = None) -> BenchmarkResult:
    rng, car = draw_car(seed, spec)
    det_cfg = det_cfg or DetectorConfig.from_yaml()
    if spec.det_over:
        det_cfg = replace(det_cfg, **dict(spec.det_over))
    nm = (noise_model or NoiseModel.load(noise_path(spec.car))) if spec.noise else None
    # S14e: lane width varying along the track when the noise profile asks for it (real_hard)
    track = track_gen.get_track(track_id, lane_w=car.lane_w_m, lane_vary=nm.lane_vary() if nm else None,
                                vary_seed=seed)
    bp = Bypass(track, car, nm, rng, det_cfg)
    ctrl, bev = _bypass_controller(det_cfg, spec)
    x, y, psi = track.pose_at(0.0)
    veh = Vehicle(car, x, y, psi)
    ref = Referee(track, veh, restart_on_wheel=spec.restart, shoulder_m=spec.shoulder_m)
    proc_ms, pp_frames = [], 0
    we_frames = we_false = 0
    look = int(WE_LOOK_M / track_gen.DS)
    t, frames, duration_s = 0.0, 0, spec.duration_s
    next_gap = nm.gap_fn(rng) if nm is not None else None
    wall0 = time.perf_counter()
    while t < duration_s:
        c0 = time.perf_counter()
        state = bp.observe(veh, t)
        sel = ctrl.step(state, bev.from_state(state) if bev is not None else None, None, t)
        cmd = sel.cmd
        pp_frames += sel.active == "pp"
        if spec.pd_cfg.wide_entry and ctrl.pd.we_target != 0.0:
            we_frames += 1
            k_ahead = np.abs(track.kappa[(ref.hint + np.arange(look)) % track.n]).max()
            we_false += bool(k_ahead * spec.pd_cfg.we_r_min_m <= 1.0)
        proc_ms.append((time.perf_counter() - c0) * 1e3)
        frames += 1
        delay = nm.sample_proc_s(rng) if nm is not None else 0.012
        veh.command(t + delay, cmd.wheel, cmd.speed)
        gap = next_gap() if next_gap is not None else 0.04
        t_next = min(t + max(gap, 1e-3), duration_s)
        moved = 0.0
        while veh.t < t_next - 1e-9:
            dt = min(SUBSTEP_S, t_next - veh.t)
            veh.step(dt)
            moved += abs(veh.v) * dt
        if ref.update(moved):
            ctrl.reset()
            ctrl.pd.reset()
            if ctrl.pp is not None:
                ctrl.pp.reset()
            bp.reset()
        t = t_next
    return _result(spec, "bypass", track, seed, car, ref, t, time.perf_counter() - wall0, frames, proc_ms,
                   controller=spec.controller, pp_share=round(pp_frames / max(frames, 1), 3),
                   we_frames=we_frames, we_false=we_false, n_frames=frames)


WE_LOOK_M = 0.75    # S14w false-trigger check: the camera sees ~0.1-0.7 m ahead of the rear axle


def _bypass_controller(det_cfg: DetectorConfig, spec: RunSpec):
    """The bypass's controller: the selector over PD and, for `pp`, Pure Pursuit on the
    BEV of the bypass state (S9 BEV bypass). The bypass has no raw points, so there is no
    sanity check (trust stays 1 = PP drives whenever there is a state) and the BEV camera
    is the nominal one (fixed pitch); the car's own hfov still differs from the BEV guess,
    as in the full render."""
    pd = PDImageController.for_detector(det_cfg, spec.pd_cfg)
    bev = pp = None
    if spec.controller == "pp":
        from app.pipeline import measured_bev_camera
        bev = BevProjector(det_cfg, cam=measured_bev_camera(CONTROLLER_CAR.get(spec.car, spec.car), det_cfg), per_frame_pitch=False)
        pp = PurePursuit(spec.pp_cfg, z_samples=bev.cam.z_of_row(bev.rows3))
    sel = replace(spec.sel_cfg, mode=spec.controller) if spec.sel_cfg else SelectorConfig(mode=spec.controller)
    ctrl = ControllerSelector(pd, pp, sel)
    if spec.pd_cfg.lat_comp or spec.pd_cfg.wide_entry or (spec.pp_cfg is not None and spec.pp_cfg.lat_comp):
        ctrl.attach_history(comp_history(CONTROLLER_CAR.get(spec.car, spec.car), det_cfg))     # S14w: wide entry uses its camera model
    return ctrl, bev


def comp_history(car: str, det_cfg: DetectorConfig) -> CommandHistory:
    """S14c: the command history for `lat_comp`, modelled on the profile's NOMINAL car (the controller
    knows the profile, not the random draw; its latency stays nominal when `--latency` fixes the
    true one, so 0.155 / 0.22 test a mis-estimated delay)."""
    return CommandHistory(PredictModel.from_car(CarParams.from_yaml(car_yaml_path(car)), det_cfg))


def run_full(track_id: str, seed: int, spec: RunSpec, det_cfg: DetectorConfig | None = None,
             noise_model: NoiseModel | None = None, proc_s: float | str | None = None,
             on_step=None) -> BenchmarkResult:
    """Full render: SimCar frames through the real pipeline. `proc_s`: see SimCar (None = drawn
    from the noise model, like the bypass, so results do not depend on machine load).
    `on_step(sim, frame, r)` runs after each pipeline step (app/tools/eval_sim.py measures there)."""
    from app.pipeline import Pipeline
    from app.sim.sim_car import SimCar

    rng, car = draw_car(seed, spec)
    det_cfg = det_cfg or DetectorConfig.from_yaml()
    if spec.det_over:
        det_cfg = replace(det_cfg, **dict(spec.det_over))
    nm = (noise_model or NoiseModel.load(noise_path(spec.car))) if spec.noise else None
    # S14e: lane width varying along the track when the noise profile asks for it (real_hard)
    track = track_gen.get_track(track_id, lane_w=car.lane_w_m, lane_vary=nm.lane_vary() if nm else None,
                                vary_seed=seed)
    sim = SimCar(track, car, rng=rng, det_cfg=det_cfg, noise_model=nm, duration_s=spec.duration_s,
                 proc_s=proc_s, effects=None if spec.noise else _no_effects(), texture_seed=seed if spec.noise else None)
    pipe = Pipeline(det_cfg, spec.pd_cfg, spec.controller, spec.pp_cfg, spec.sel_cfg, spec.san_cfg,
                    comp_car=CONTROLLER_CAR.get(spec.car, spec.car), bev_car=CONTROLLER_CAR.get(spec.car, spec.car), edge_cfg=spec.edge_cfg)
    sim.ref.restart_on_wheel, sim.ref.shoulder_m = spec.restart, spec.shoulder_m
    proc_ms, pp_frames, frames = [], 0, 0
    wall0 = time.perf_counter()
    while (f := sim.get_frame()) is not None:
        frame, t, _ = f
        if sim.take_reset():
            pipe.reset()
        r = pipe.step(frame, t)
        sim.set_control(r.cmd.wheel, r.cmd.speed)
        if on_step is not None:
            on_step(sim, frame, r)
        proc_ms.append(r.ms["total"])
        pp_frames += r.active == "pp"
        frames += 1
    return _result(spec, "full", track, seed, car, sim.ref, sim.t, time.perf_counter() - wall0, frames, proc_ms,
                   controller=spec.controller, pp_share=round(pp_frames / max(frames, 1), 3))


def _no_effects():
    from app.sim.render import RenderEffects
    return RenderEffects.none()


def run_one(track_id: str, seed: int, pd_cfg: PDImageConfig | None = None, *, duration_s: float = 60.0,
            randomize: bool = True, noise: bool = True, det_cfg: DetectorConfig | None = None,
            noise_model: NoiseModel | None = None, cfg_hash: str = "", mode: str = "bypass",
            controller: str = "pd", pp_cfg: PurePursuitConfig | None = None,
            latency_s: float | None = None) -> BenchmarkResult:
    spec = RunSpec(pd_cfg or PDImageConfig(), pp_cfg, controller, duration_s, randomize, noise, latency_s, cfg_hash)
    fn = run_bypass if mode == "bypass" else run_full
    return fn(track_id, seed, spec, det_cfg, noise_model)


def _worker_init() -> None:
    """One OpenCV thread per worker process: N processes x OpenCV's own pool oversubscribes
    the cores (measured: full render 2x slower with 8 workers)."""
    import cv2
    cv2.setNumThreads(1)


def _job(args) -> BenchmarkResult:
    mode, tid, seed, spec = args
    fn = run_bypass if mode == "bypass" else run_full
    return fn(tid, seed, spec)


def _p10(rs: list[BenchmarkResult]) -> float | None:
    return round(float(np.percentile([r.distance_to_first_exit_m for r in rs], 10)), 3) if rs else None


def _aggregate_mode(results: list[BenchmarkResult]) -> dict:
    train = [r for r in results if not r.holdout]
    hold = [r for r in results if r.holdout]
    return {
        "config_hash": results[0].config_hash if results else "",
        "sim_mode": results[0].sim_mode if results else "",
        "runs": len(results),
        "p10_distance_to_first_exit": _p10(train),
        "total_exits": int(sum(r.exits for r in train)),
        "holdout_p10": _p10(hold),
        "holdout_exits": int(sum(r.exits for r in hold)),
        "p10_all": _p10(results),
        "mean_speed_mps": round(float(np.mean([r.mean_speed_mps for r in results])), 3) if results else 0.0,
        "laps": int(sum(r.laps for r in results)),
        "realtime_factor_min": min((r.realtime_factor for r in results), default=0.0),
        "proc_ms_p95_max": max((r.proc_ms_p95 for r in results), default=0.0),
        "per_track": {tid: {"exits": int(sum(r.exits for r in results if r.track_id == tid)),
                            "p10": _p10([r for r in results if r.track_id == tid])}
                      for tid in dict.fromkeys(r.track_id for r in results)},
    }


def aggregate(results: list[BenchmarkResult]) -> dict:
    """Top level = the bypass runs (or the only mode present); with both modes, the full-render
    aggregate is under "full" and `bypass_vs_full_gap` = (p10_full - p10_bypass) / p10_bypass,
    p10 over all runs (training + hold-out) of each mode."""
    by = {m: [r for r in results if r.sim_mode == m] for m in MODES}
    main_mode = "bypass" if by["bypass"] else "full"
    agg = _aggregate_mode(by[main_mode])
    agg["bypass_vs_full_gap"] = None
    if by["bypass"] and by["full"]:
        agg["full"] = _aggregate_mode(by["full"])
        pb, pf = agg["p10_all"], agg["full"]["p10_all"]
        agg["bypass_vs_full_gap"] = round((pf - pb) / pb, 4) if pb else None
    return agg


def run_benchmark(tracks: list[str], seeds: list[int], pd_cfg: PDImageConfig | None = None, *,
                  duration_s: float = 60.0, randomize: bool = True, noise: bool = True,
                  out: Path | None = None, modes: tuple[str, ...] = ("bypass",), controller: str = "pd",
                  pp_cfg: PurePursuitConfig | None = None, latency_s: float | None = None,
                  workers: int = 1, sel_cfg: SelectorConfig | None = None,
                  san_cfg: SanityConfig | None = None, car: str = "default",
                  edge_cfg: EdgeTrackConfig | None = None, restart: bool = False, shoulder_m: float = 0.0,
                  det_over: tuple = ()) -> tuple[list[BenchmarkResult], dict]:
    spec = RunSpec(pd_cfg or PDImageConfig(), pp_cfg, controller, duration_s, randomize, noise, latency_s,
                   sel_cfg=sel_cfg, san_cfg=san_cfg, car=car, edge_cfg=edge_cfg, restart=restart, shoulder_m=shoulder_m,
                   det_over=det_over)
    spec = replace(spec, cfg_hash=spec_hash(spec))
    jobs = [(m, tid, s, spec) for m in modes for tid in tracks for s in seeds]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            results = list(ex.map(_job, jobs))
    else:
        det_cfg = DetectorConfig.from_yaml()
        nm = NoiseModel.load(noise_path(car)) if noise else None
        results = [(run_bypass if m == "bypass" else run_full)(tid, s, sp, det_cfg, nm) for m, tid, s, sp in jobs]
    agg = aggregate(results)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for r in results:
            suffix = "" if r.sim_mode == "bypass" else f"_{r.sim_mode}"
            (out / f"{r.track_id}_s{r.seed}{suffix}.json").write_text(r.to_json(), encoding="utf-8")
        (out / "aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    return results, agg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Simulator benchmark (bypass and/or full render)")
    ap.add_argument("--tracks", nargs="+", help="default: track_gen.ALL, or MICRO_ALL with --car real")
    ap.add_argument("--car", default="default", help="car profile: default (car.yaml) | real (car_real.yaml + "
                    "noise_real.yaml, S14) | real_hard (+ noise_real_hard.yaml, S14e) | path to a car yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0, help="first car seed (hold-out cars: 100)")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--mode", choices=("bypass", "full", "both"), default="bypass")
    ap.add_argument("--controller", choices=("pd", "pp"), default="pd", help="pp: Pure Pursuit (BEV bypass in bypass mode; selector with PD fallback in full)")
    ap.add_argument("--latency", type=float, help="fix latency_s for every car draw (e.g. 0.1)")
    ap.add_argument("--pd-config", type=Path)
    ap.add_argument("--pp-config", type=Path)
    ap.add_argument("--config", type=Path, help="combined file (tuned.yaml): pd / pp / selector / sanity sections; "
                    "--pd-config / --pp-config override its pd / pp")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--restart-on-shoulder", action="store_true", help="S14r: one wheel past an edge line = "
                    "fall, restart from the start point; reports falls per spot and laps without a fall")
    ap.add_argument("--shoulder-m", type=float, default=0.0, help="with --restart-on-shoulder: allowance past the "
                    "outer line before it is a fall (home board: 0.025 = the board beyond the line)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (full mode: use the cores)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    pd_src, pp_src = a.pd_config or a.config, a.pp_config or a.config
    pd_cfg = PDImageConfig.from_yaml(pd_src) if pd_src else PDImageConfig()
    pp_cfg = PurePursuitConfig.from_yaml(pp_src) if pp_src else None
    sel_cfg = SelectorConfig.from_yaml(a.config, a.controller) if a.config else None
    san_cfg = SanityConfig.from_yaml(a.config) if a.config else None
    edge_cfg = EdgeTrackConfig.from_yaml(a.config) if a.config else None
    det_over = tuple(sorted(DetectorConfig.overrides(a.config).items()))     # S14v
    modes = MODES if a.mode == "both" else (a.mode,)
    tracks = a.tracks or list(track_gen.MICRO_ALL if a.car.startswith("real") else track_gen.ALL)
    spec = RunSpec(pd_cfg, pp_cfg, a.controller, a.duration, not a.no_randomize, not a.no_noise, a.latency,
                   sel_cfg=sel_cfg, san_cfg=san_cfg, car=a.car, edge_cfg=edge_cfg, restart=a.restart_on_shoulder,
                   shoulder_m=a.shoulder_m, det_over=det_over)
    out = a.out or Path("data/bench") / spec_hash(spec)
    t0 = time.perf_counter()
    results, agg = run_benchmark(tracks, list(range(a.seed0, a.seed0 + a.seeds)), pd_cfg, duration_s=a.duration,
                                 randomize=not a.no_randomize, noise=not a.no_noise, out=out, modes=modes,
                                 controller=a.controller, pp_cfg=pp_cfg, latency_s=a.latency, workers=a.workers,
                                 sel_cfg=sel_cfg, san_cfg=san_cfg, car=a.car, edge_cfg=edge_cfg,
                                 restart=a.restart_on_shoulder, shoulder_m=a.shoulder_m, det_over=det_over)
    wall = time.perf_counter() - t0
    print(f"{'mode':<7}{'track':<10}{'seed':>5}{'exits':>6}{'laps':>5}{'d_first':>9}{'dist':>8}{'v':>6}"
          f"{'maxcte':>8}{'xRT':>7}{'pp%':>6}")
    for r in results:
        print(f"{r.sim_mode:<7}{r.track_id:<10}{r.seed:>5}{r.exits:>6}{r.laps:>5}{r.distance_to_first_exit_m:>9.1f}"
              f"{r.distance_total_m:>8.1f}{r.mean_speed_mps:>6.2f}{r.max_abs_cte:>8.3f}{r.realtime_factor:>7.0f}"
              f"{100 * r.pp_share:>6.0f}")
    sim_s = sum(r.duration_s for r in results)
    if a.restart_on_shoulder:
        falls = Counter((r.track_id, f["spot"], f["side"]) for r in results for f in r.falls)
        for (tid, spot, side), n in sorted(falls.items(), key=lambda kv: -kv[1]):
            print(f"falls {tid:<10}{spot or '?':<22}{side:<6}{n:>4}")
        print(f"laps without a fall: {sum(r.laps for r in results)}, falls: {sum(r.exits for r in results)}")
    print(json.dumps({k: v for k, v in agg.items() if k not in ("per_track", "full")}, indent=None))
    if "full" in agg:
        print("full:", json.dumps({k: v for k, v in agg["full"].items() if k != "per_track"}, indent=None))
    print(f"{len(results)} runs, {sim_s:.0f} sim s in {wall:.1f} s wall = {sim_s / wall:.0f}x real time -> {out}")


if __name__ == "__main__":
    main()
