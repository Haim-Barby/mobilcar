"""Closed-loop lap test & benchmark for Demo 10 on the ASG4_OOP simulator.

Tests Demo 10 purely on its own new algorithm (src/mobilcar/demo10.py) without
touching any existing pipelines or configs.

Outputs per run:
  - Trajectory image (PNG) with track boundaries, center dots, colored driven path,
    and red X markers on any lane exits
  - Frame-by-frame telemetry CSV
  - Optional overlay MP4 video
  - Telemetry & smoothness diagnostic plot (PNG)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "sim/ASG4_OOP"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(UPSTREAM))

from compare_asg4 import mobilcar_control  # noqa: E402
from mobilcar.demo10 import Demo10Pipeline, load_demo10_config  # noqa: E402
from sim_lap import REAL_LATENCY_S, REAL_SPEED_SCALE, draw_track  # noqa: E402


def run_one(
    cfg_path: str | Path,
    seed: int = 0,
    seconds: float = 55.0,
    latency: float = REAL_LATENCY_S,
    speed_scale: float = REAL_SPEED_SCALE,
    track_id: str = "x_home",
    start: float = 0.0,
    out: Path = ROOT / "outputs/sim_demo10",
    video: bool = False,
    label: str = "",
    sets: list[str] | tuple[str, ...] = (),
) -> dict:
    from app.real.config import RealCarConfig
    from app.sim import track_gen
    from app.sim.noise_model import NoiseModel, REAL_PATH
    from app.sim.sim_car import SimCar
    from app.sim.vehicle import CarParams, car_yaml_path

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    car = replace(CarParams.from_yaml(car_yaml_path("real_board")), latency_s=latency, speed_scale=speed_scale)
    mapping = RealCarConfig.from_yaml().mapping
    track = track_gen.get_track(track_id, lane_w=car.lane_w_m)
    sim = SimCar(
        track, car, rng=np.random.default_rng(seed), noise_model=NoiseModel.load(REAL_PATH),
        proc_s=0.012, duration_s=seconds, start_s=start, texture_seed=seed,
    )

    cfg, d10 = load_demo10_config(cfg_path)
    for kv in sets:
        k, v = kv.split("=", 1)
        sec, key = k.split(".", 1)
        target = d10 if sec == "demo10" else getattr(cfg, sec)
        cur = getattr(target, key)
        if isinstance(cur, list):
            val = [float(q) for q in v.split(":")]
        elif isinstance(cur, bool):
            val = v in ("1", "true", "True")
        elif isinstance(cur, str):
            val = v
        else:
            val = type(cur)(float(v))
        setattr(target, key, val)

    pipe = Demo10Pipeline(cfg, d10)
    tag = f"{label or Path(cfg_path).stem}_{track_id}_s{seed}"
    path, falls = [], []
    first_exit = None
    lap_clean = None
    min_margin = float("inf")
    writer = None
    rows = []
    step_ms_list = []

    while (item := sim.get_frame()) is not None:
        frame, t, _ = item
        if sim.take_reset():
            falls.append(path[-1] if path else sim.veh.point(0))
            pipe.reset()
        t0 = time.perf_counter()
        res = pipe.step(frame, t, render=video)
        step_ms_list.append((time.perf_counter() - t0) * 1000.0)
        cmd = res.command
        wheel, speed = mobilcar_control(cfg, car, mapping, cmd.wheel, cmd.speed)
        sim.set_control(wheel, speed)

        lat, widths = track.lateral_many(sim.veh.wheels(), sim.ref.hint, with_width=True)
        margin = float((widths - np.abs(lat)).min())
        min_margin = min(min_margin, margin)
        path.append(sim.veh.point(0).copy())
        if first_exit is None and sim.ref.exits > 0:
            first_exit = {
                "t": round(t, 2),
                "s_m": round(float(sim.ref.s_prev), 3),
                "spot": track_gen.spot_name(track.id, sim.ref.s_prev),
            }
        if lap_clean is None and sim.ref.lap_times and sim.ref.exits == 0:
            lap_clean = round(sim.ref.lap_times[0], 3)

        p = cmd.plan
        rows.append([
            round(t, 3), round(float(sim.ref.s_prev), 3), track_gen.spot_name(track.id, sim.ref.s_prev),
            res.detection.source, round(cmd.wheel, 1), round(cmd.speed, 1), round(wheel, 1),
            round(math.degrees(sim.veh.delta), 2), round(sim.veh.v, 3), round(margin, 4),
            round(float(sim.ref.cte), 4), cmd.state,
            None if p is None else round(p.curve_deg, 1),
            round(pipe.controller.speed_ratio, 3),
            round(pipe.controller.last_turn_sev, 2),
            sim.ref.exits,
        ])
        if video:
            ov = res.overlay
            if writer is None:
                writer = cv2.VideoWriter(
                    str(out / f"{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                    (ov.shape[1], ov.shape[0]),
                )
            writer.write(ov)

    if writer is not None:
        writer.release()

    csv_path = out / f"{tag}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t", "s_m", "spot", "src", "wheel", "speed", "sim_wheel", "steer_deg", "v", "margin",
            "cte", "state", "curve", "v_ratio", "turn_sev", "exits",
        ])
        w.writerows(rows)

    png_path = out / f"{tag}.png"
    cv2.imwrite(str(png_path), draw_track(track, path, falls))

    # Smoothness & cue metrics (measure direction reversals in real steering angle, not servo deadband)
    ws = np.array([r[4] for r in rows], float)
    sd = np.array([r[7] for r in rows], float)
    dw = np.abs(np.diff(ws)) if len(ws) > 1 else np.array([0.0])
    nz = np.sign(np.where(np.abs(sd) > 2.5, sd, 0.0))
    nz = nz[nz != 0]
    flips = int(np.sum(np.diff(nz) != 0)) if len(nz) > 1 else 0
    srcs: dict[str, int] = {}
    for r in rows:
        srcs[r[3]] = srcs.get(r[3], 0) + 1
    vs = np.array([r[8] for r in rows], float)
    sevs = np.array([r[14] for r in rows], float)
    v_straight = float(np.mean(vs[sevs < 0.2])) if (sevs < 0.2).any() else 0.0
    v_turn = float(np.mean(vs[sevs >= 0.7])) if (sevs >= 0.7).any() else 0.0

    sc = sim.ref.scores()
    return {
        "run": tag,
        "track": track_id,
        "seed": seed,
        "latency": latency,
        "speed_scale": speed_scale,
        "clean_lap_s": lap_clean,
        "laps": sc["laps"],
        "exits": sc["exits"],
        "first_exit": first_exit,
        "lap_times": [round(x, 2) for x in sc["lap_times"]],
        "mean_abs_cte": round(float(sc["mean_abs_cte"]), 4),
        "max_abs_cte": round(float(sc["max_abs_cte"]), 4),
        "min_wheel_margin_m": round(min_margin, 4),
        "distance_m": round(float(sc["distance_total_m"]), 2),
        "mean_dwheel": round(float(dw.mean()), 2),
        "jumps_ge_15": int(np.sum(dw >= 15.0)),
        "flips": flips,
        "v_straight_mps": round(v_straight, 3),
        "v_turn_mps": round(v_turn, 3),
        "step_ms_p50": round(float(np.median(step_ms_list)), 1) if step_ms_list else 0.0,
        "srcs": srcs,
    }


def _job(args):
    return run_one(*args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "config/archive/demo10_real_car.json"))
    ap.add_argument("--track", default="x_home")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--seconds", type=float, default=55.0)
    ap.add_argument("--latency", type=float, default=REAL_LATENCY_S)
    ap.add_argument("--speed-scale", type=float, default=REAL_SPEED_SCALE)
    ap.add_argument("--matrix", action="store_true", help="also test latency/speed perturbations")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/sim_demo10")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()

    jobs = [
        (a.config, s, a.seconds, a.latency, a.speed_scale, a.track, 0.0, a.out, a.video, f"L{a.latency}_V{a.speed_scale}", a.set)
        for s in a.seeds
    ]
    if a.matrix:
        for lat in (0.45, 0.62):
            for spd in (0.55, 0.92):
                for s in (10, 11):
                    jobs.append((a.config, s, a.seconds, lat, spd, a.track, 0.0, a.out, False, f"L{lat}_V{spd}", a.set))

    if len(jobs) == 1 or a.workers <= 1:
        results = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            results = list(ex.map(_job, jobs))

    passed = 0
    for r in results:
        ok = r["exits"] == 0 and r["laps"] >= 1
        passed += int(ok)
        print(
            f"{'PASS' if ok else 'FAIL'} {r['track']} L={r['latency']:.2f} V={r['speed_scale']:.2f} s={r['seed']:2d} | "
            f"laps={r['laps']} exits={r['exits']} lap1={r['clean_lap_s']}s | "
            f"cte={r['mean_abs_cte']:.4f}m margin={r['min_wheel_margin_m']:+.4f}m | "
            f"dw={r['mean_dwheel']:.2f} flips={r['flips']:2d} v={r['v_straight_mps']:.3f}->{r['v_turn_mps']:.3f} | "
            f"{r['step_ms_p50']:.1f}ms {'' if r['first_exit'] is None else r['first_exit']}"
        )
    print(f"DEMO10 PASSED: {passed}/{len(results)}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
