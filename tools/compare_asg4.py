"""Compare Mobilcar and ASG4_OOP on ASG4's camera and vehicle simulator."""

import argparse
import csv
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar.car_link import speed_to_byte
from mobilcar.config import derive_steer_curve, load_config
from mobilcar.lane_detector import CENTER, Detection
from mobilcar.pipeline import LanePipeline


def mobilcar_control(cfg, car, throttle_map, wheel, speed):
    """Translate throttle bytes and physical steering angles to the sim inputs."""
    throttle = speed_to_byte(cfg.car, speed) - throttle_map.ch2(0.0)
    span = throttle_map.throttle_max - throttle_map.throttle_deadzone
    speed = 100.0 * (throttle - throttle_map.throttle_deadzone) / span

    curve = derive_steer_curve(cfg)
    if curve:
        percentages, angles = zip(*curve)
        angle = np.interp(wheel, percentages, angles)
        left = math.degrees(car.steer_rad(0.0))
        right = math.degrees(car.steer_rad(100.0))
        middle = math.degrees(car.steer_rad(50.0))
        deadzone = car.steer_deadzone
        wheel = np.interp(
            angle,
            [left, middle, right],
            [0.0, 50.0 - deadzone if angle < middle else 50.0 + deadzone, 100.0],
        )
        if angle == middle:
            wheel = 50.0
    return float(wheel), float(np.clip(speed, 0.0, 100.0))


def known_center(track, vehicle, controller, metres_to_px):
    """Supply Mobilcar with the mapped centerline in the simulated axle frame."""
    index, _, _ = track.project(vehicle.point(0))
    ids = (index + np.arange(min(track.n, 65))) % track.n
    relative = track.xy[ids] - vehicle.point(0)
    x = controller.w / 2 + metres_to_px * (relative @ vehicle.right)
    y = controller.h - metres_to_px * (relative @ vehicle.fwd)
    return Detection(CENTER, np.array([0., 0., x[0]]), half_lane=track.w_s[index] * metres_to_px,
                     dash_count=5, support_top=max(0, int(y.min())), path_pts=np.column_stack((x, y)))


def run(args, upstream, mode, start, seconds):
    from app.control.pd_image import PDImageConfig
    from app.control.selector import SelectorConfig
    from app.pipeline import Pipeline
    from app.real.config import RealCarConfig
    from app.sim import track_gen
    from app.sim.noise_model import NoiseModel, REAL_PATH
    from app.sim.sim_car import SimCar
    from app.sim.vehicle import CarParams, car_yaml_path
    from app.vision.edge_track import EdgeTrackConfig
    from app.vision.lane_detector import DetectorConfig

    car = CarParams.from_yaml(car_yaml_path("real_board"))
    mapping = RealCarConfig.from_yaml().mapping
    track = track_gen.get_track("x_home", lane_w=car.lane_w_m)
    sim = SimCar(track, car, rng=np.random.default_rng(args.seed), noise_model=NoiseModel.load(REAL_PATH),
                 proc_s=.012, duration_s=seconds, start_s=start, texture_seed=args.seed)
    if mode == "asg4":
        path = upstream / args.asg4_config
        det = replace(DetectorConfig.from_yaml(), **DetectorConfig.overrides(path))
        pipe = Pipeline(det, PDImageConfig.from_yaml(path), comp_car="real_board",
                        sel_cfg=SelectorConfig.from_yaml(path), edge_cfg=EdgeTrackConfig.from_yaml(path))
    else:
        cfg = load_config(args.config)
        pipe = LanePipeline(cfg)
        metres_to_px = cfg.controller.wheelbase_px / car.wheelbase_m

    name = f"{mode}_{'lap' if start == 0 else 's_bend'}"
    first_crossing = None
    clean_lap_s = None
    distance_clean = 0.0
    reached_s_exit = False
    minimum_margin = float("inf")
    frames = 0
    with (args.out / f"{name}.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["frame", "time_s", "track_s_m", "spot", "cue", "wheel", "speed", "sim_wheel",
                      "sim_speed", "actual_speed_mps", "actual_steer_deg", "min_wheel_margin_m"])
        while (item := sim.get_frame()) is not None:
            frame, t, index = item
            if sim.take_reset():
                if mode == "asg4":
                    pipe.reset()
                else:
                    pipe = LanePipeline(cfg)
            if mode == "asg4":
                result = pipe.step(frame, t)
                cmd = result.cmd
                cue = result.state.fallback_tier if result.state is not None else "none"
                wheel, speed = cmd.wheel, cmd.speed
            else:
                if mode == "map":
                    det = known_center(track, sim.veh, pipe.controller, metres_to_px)
                    cmd = pipe.controller.update(det, t)
                else:
                    result = pipe.step(frame, t, render=False)
                    det, cmd = result.detection, result.command
                cue = det.source
                wheel, speed = mobilcar_control(cfg, car, mapping, cmd.wheel, cmd.speed)
            speed = min(args.speed_cap, speed)
            sim.set_control(wheel, speed)
            lateral, widths = track.lateral_many(sim.veh.wheels(), sim.ref.hint, with_width=True)
            margins = widths - np.abs(lateral)
            low = float(margins.min())
            # ASG4's referee measures the wheels before teleporting on its
            # default exit rule. Use that margin if it reset on this frame.
            segment_floor = min(sim.ref.seg_margin.values())
            minimum_margin = min(minimum_margin, low, segment_floor)
            spot = track_gen.spot_name(track.id, sim.ref.s_prev)
            if first_crossing is None and min(low, segment_floor) < 0:
                first_crossing = {
                    "time_s": round(t, 3), "track_s_m": round(float(sim.ref.s_prev), 3), "spot": spot,
                    "wheel": ("front_left", "front_right", "rear_left", "rear_right")[int(margins.argmin())]
                    if low < 0 else None,
                }
            if first_crossing is None:
                distance_clean = sim.ref.odo
                reached_s_exit = reached_s_exit or bool(start > 0 and 2.10 - start <= sim.ref.s_unwrapped)
                if clean_lap_s is None and sim.ref.lap_times:
                    clean_lap_s = sim.ref.lap_times[0]
            log.writerow([index, t, sim.ref.s_prev, spot, cue, cmd.wheel, cmd.speed, wheel,
                          speed, sim.veh.v, math.degrees(sim.veh.delta), low])
            frames += 1
    return {"run": name, "start_m": start, "seconds": round(sim.t, 3), "frames": frames,
            "first_wheel_crossing": first_crossing, "clean_distance_m": round(distance_clean, 3),
            "clean_lap_s": clean_lap_s, "s_exit_reached_cleanly": reached_s_exit,
            "min_wheel_margin_m": round(minimum_margin, 4), "referee": sim.ref.scores()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT / "sim/ASG4_OOP")
    parser.add_argument("--config", type=Path, default=ROOT / "config/archive/real_car_slow_v10.json")
    parser.add_argument("--asg4-config", default="app/control/config/tuned_real_comp_crawl_s14y.yaml")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--speed-cap", type=float, default=30.0, help="Shared ASG4 speed command ceiling in percent")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/asg4_comparison")
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    if not (upstream / "app/sim/sim_car.py").is_file():
        parser.error(f"ASG4_OOP checkout not found at {upstream}")
    if not (math.isfinite(args.seconds) and args.seconds > 0 and 0 < args.speed_cap <= 100):
        parser.error("--seconds must be positive and --speed-cap must be in (0, 100]")
    sys.path.insert(0, str(upstream))
    args.out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    report = dict(upstream_commit=commit, track="x_home", car="real_board",
                  seed=args.seed, speed_cap=args.speed_cap, processing_s=.012,
                  mobilcar_config=str(args.config), asg4_config=args.asg4_config, runs=[])
    for start, duration in [(1.02, min(12.0, args.seconds)), (0.0, args.seconds)]:
        for mode in ("asg4", "mobilcar"):
            result = run(args, upstream, mode, start, duration)
            report["runs"].append(result)
            print(json.dumps(result), flush=True)
        if start and not result["s_exit_reached_cleanly"]:
            report["runs"].append(run(args, upstream, "map", start, duration))
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
