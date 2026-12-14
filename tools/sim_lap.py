"""Closed-loop lap test of the Mobilcar pipeline on ASG4_OOP's camera + car simulator.

Track x_home = the user's home board (traced from a phone video, 70 x 100 cm; it is the board
seen from the other end, so the S is on the right here). Car real_board = the user's car
(steering locks, wheelbase, camera). The delay is set to the one measured on THIS Mac with the
user's car (old car, measured before the 2026-12-09 swap; calibration/mine, since deleted: command -> camera sees it 0.54 s), not ASG4's 0.18 s.

A lap passes when the car goes round the whole track and the referee counts no exit
(exit = both front or both rear wheels past one edge line = the car left the lane).
Use --strict to also require a non-negative margin for all four wheels throughout the first lap.

usage: tools/sim_lap.py [--config CFG] [--seeds 0 1 2] [--seconds 40] [--latency 0.53]
                        [--speed-scale 0.77] [--start 0] [--out DIR] [--video] [--learn-map]

--learn-map uses camera images and issued commands on ASG4 profiles. The learned map
and bend hints are recorded for evaluation. The image-driven controller still drives.
--map-drive 18, 20 or 21 exercises the same command policy as the corresponding live demo.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "simulator"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(UPSTREAM))

from compare_asg4 import mobilcar_control  # noqa: E402
from mobilcar.config import load_config  # noqa: E402
from mobilcar.mapped_drive import MappedDrive, map_line  # noqa: E402
from mobilcar.pipeline import LanePipeline  # noqa: E402

# the user's car on this Mac (old car, measured before the 2026-12-09 swap; calibration/mine/delay.json, since deleted: command -> camera half-way 0.54 s)
REAL_LATENCY_S = 0.53
# the user's car at Speed 50 %: ~0.12-0.125 m/s on the board (dash flow 133 bird px/s at
# 1070 px/m; phone lap ~25 s / 3.05 m). real_board gives 0.162 m/s there -> scale 0.77
REAL_SPEED_SCALE = 0.77


def draw_track(track, path, falls, scale=700, pad=40):
    xy = track.xy
    lo = xy.min(0) - 0.08
    hi = xy.max(0) + 0.08
    w = int((hi[0] - lo[0]) * scale) + 2 * pad
    h = int((hi[1] - lo[1]) * scale) + 2 * pad

    def p(q):
        return int(pad + (q[0] - lo[0]) * scale), int(h - pad - (q[1] - lo[1]) * scale)

    img = np.full((h, w, 3), 255, np.uint8)
    nrm = np.column_stack((-np.sin(track.psi), np.cos(track.psi)))
    for side in (-1, 1):
        edge = xy + side * nrm * track.w_s[:, None]
        cv2.polylines(img, [np.array([p(q) for q in edge], np.int32)], True, (0, 0, 0), 2)
    for i in range(0, track.n, 6):
        cv2.circle(img, p(xy[i]), 1, (120, 120, 120), -1)
    n = len(path)
    for i in range(1, n):
        c = (255 * i // n, 80, 255 - 255 * i // n)
        cv2.line(img, p(path[i - 1]), p(path[i]), c, 2)
    for f in falls:
        cv2.drawMarker(img, p(f), (0, 0, 255), cv2.MARKER_CROSS, 18, 3)
    return img


class _NullCtl:
    last_speed = 0.0

    def update(self, det, t, obstacles=None):
        from mobilcar.controller import Command
        return Command(50.0, 0.0, "TRACKING", None, None, None, "NONE", None)

    def observe_speed(self, *a):
        pass


def truth_detection(track, veh, ctl, w=320, h=720):
    """The true centre line as the camera would see it (bird px, the first stretch inside the picture):
    separates planning/control from perception."""
    from mobilcar.lane_detector import CENTER, Detection
    i, _, _ = track.project(veh.point(0))
    ids = (i + np.arange(60)) % track.n
    rel = track.xy[ids] - veh.point(0)
    lf = np.column_stack((rel @ veh.fwd, -(rel @ veh.right)))
    lf = lf[lf[:, 0] > 0.0]
    bird = ctl.car_to_bird(lf) if len(lf) else np.zeros((0, 2))
    ok = (bird[:, 0] >= 0) & (bird[:, 0] < w) & (bird[:, 1] >= 0) & (bird[:, 1] < h)
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return Detection("lost", None)
    run = ok[idx[0]:]
    k = len(run) if run.all() else int(np.argmin(run))
    return Detection(CENTER, np.array([0.0, 0.0, w / 2.0]), path_pts=bird[idx[0]:idx[0] + max(k, 2)])


def run_one(cfg_path, seed, seconds, latency, speed_scale, start, out, video=False, label="", sets=(), oracle=False,
            learn_map=False, map_drive=None, track_id="x_home"):
    from app.real.config import RealCarConfig
    from app.sim import track_gen
    from app.sim.noise_model import NoiseModel, REAL_PATH
    from app.sim.sim_car import SimCar
    from app.sim.vehicle import CarParams, Vehicle, car_yaml_path

    from dataclasses import replace
    car = replace(CarParams.from_yaml(car_yaml_path("real_board")), latency_s=latency, speed_scale=speed_scale)
    import os
    for kv in filter(None, os.environ.get("SIM_CAR_SET", "").split(",")):   # e.g. max_steer_left_deg=18.7
        k, v = kv.split("=")
        car = replace(car, **{k: float(v)})
    mapping = RealCarConfig.from_yaml().mapping
    track = track_gen.get_track(track_id, lane_w=car.lane_w_m)
    sim = SimCar(track, car, rng=np.random.default_rng(seed), noise_model=NoiseModel.load(REAL_PATH),
                 proc_s=.012, duration_s=seconds, start_s=start, texture_seed=seed)
    cfg = load_config(cfg_path)
    for kv in sets:
        k, v = kv.split("=", 1)
        sec, key = k.split(".")
        cur = getattr(getattr(cfg, sec), key)
        if isinstance(cur, list):
            val = [float(q) for q in v.split(":")]          # list values: a:b:c
        elif isinstance(cur, str):
            val = v
        elif isinstance(cur, bool):
            val = v in ("1", "true", "True")
        else:
            val = type(cur)(float(v))
        setattr(getattr(cfg, sec), key, val)
    from mobilcar.asg_engine import make_pipeline
    map_class = MappedDrive
    from mobilcar import demo17

    guard = demo17.load_demo17(cfg_path)
    if guard is None and map_drive == 18:
        raise ValueError("Demo 18 requires a Demo 17 config with the mirror guard enabled")
    # 2026-12-13: a config with a "_demo17" section runs with the mirror guard in every mode, as run_demo17.py does
    # on the car (before, only the map modes 18/20/21 installed it here)
    if guard is not None:
        demo17.install(guard)
    if map_drive == 18:
        from mobilcar.demo18 import Demo18Drive

        map_class = Demo18Drive
    pipe = make_pipeline(cfg)
    asg = cfg.asg.enabled
    learn_map = learn_map or map_drive is not None
    if learn_map and (not asg or oracle):
        raise ValueError("Lap learning requires the ASG4 camera pipeline.")
    learner = None
    map_start = None
    map_hints = 0
    correct_map_hints = 0
    map_resets = 0
    map_relocalizations = 0
    map_reset_events = []
    map_tracking = True
    map_video = None
    mapped = None
    assist_frames = 0
    boost_frames = 0
    first_assist_t = None
    speed_steps = {}
    if learn_map:
        from app.sim.render import LENS_K, micro_camera
        from mobilcar.lap_map import LapMap, rotation, wrap

        camera = micro_camera(car, pipe.size, car.lane_w_m)
        intrinsic = np.array([[camera.f, 0, camera.cx], [0, camera.f, camera.cy], [0, 0, 1]])

        def project(points):
            uv = cv2.fisheye.undistortPoints(np.asarray(points, dtype=float).reshape(-1, 1, 2),
                                             intrinsic, np.array(LENS_K), P=intrinsic).reshape(-1, 2)
            right, forward = camera.to_ground(*uv.T)
            return np.column_stack([forward + car.cam_forward_m, -right])

        # Rectify the road into a metric plane for matching after a sudden change of viewpoint.
        metres_per_pixel = 0.00125
        columns, rows = np.meshgrid(np.arange(320), np.arange(304))

        def rectified_to_ground(points):
            x, y = np.asarray(points).T
            return np.column_stack([0.45 - y * metres_per_pixel, 0.20 - x * metres_per_pixel])

        ground = rectified_to_ground(np.column_stack([columns.ravel(), rows.ravel()]))
        u, v = camera.to_image(-ground[:, 1], ground[:, 0] - car.cam_forward_m)
        normalized = np.column_stack([(u - camera.cx) / camera.f, (v - camera.cy) / camera.f])
        uv = cv2.fisheye.distortPoints(normalized.reshape(-1, 1, 2), intrinsic, np.array(LENS_K))
        map_x, map_y = uv.reshape(304, 320, 2).astype(np.float32).transpose(2, 0, 1)

        def ground_view(frame):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderValue=128), rectified_to_ground

        ground_row = int(camera.horizon_y + 17)
        learner_type = map_class.LEARNER if map_drive is not None else LapMap
        learner = learner_type(project, ground_row, ground_view)
        motion_model = Vehicle(car)
        if map_drive is not None:
            mapped = map_class(learner, motion_model, accelerate=map_drive == 21)
        map_start = (*sim.veh.point(0), sim.veh.psi)  # evaluation only
        if video:
            from lap_map_video import LapMapVideo

            map_video = LapMapVideo(label or "ASG4")
    tag = f"{label or Path(cfg_path).stem}_s{seed}"
    path, falls = [], []
    first_exit = None
    first_wheel_crossing = None
    first_lap_margin = None
    lap_clean = None
    min_margin = float("inf")
    writer = None
    video_index = 0
    previous_video_frame = None
    rows = []
    while (item := sim.get_frame()) is not None:
        frame, t, _ = item
        if sim.take_reset():
            falls.append(path[-1] if path else sim.veh.point(0))
            pipe = make_pipeline(cfg)
            if learner is not None:
                map_resets += 1
                can_relocalize = map_tracking if mapped is None else mapped.localized
                map_tracking = can_relocalize and learner.relocalize(frame, t)
                map_reset_events.append({"t": round(t, 3), "visually_relocalized": map_tracking})
                if map_tracking:
                    map_relocalizations += 1
                elif learner.centerline is None:
                    learner = learner_type(project, ground_row, ground_view)
                    if mapped is not None:
                        mapped.learner = learner
                    map_tracking = True
                    map_start = (*sim.veh.point(0), sim.veh.psi)
                if mapped is not None:
                    if not map_tracking:
                        mapped.suspend()
                    mapped.reset_motion(t)
                elif map_tracking:
                    motion_model = Vehicle(car)
                    motion_model.t = t
        if oracle:
            det = truth_detection(track, sim.veh, pipe.controller)
            if oracle == "trunc":
                # the true line, but only as long as the detector's line this frame (reach vs accuracy)
                real_ctl = pipe.controller
                pipe.controller = _NullCtl()
                real = pipe.step(frame, t, render=False).detection
                pipe.controller = real_ctl
                if not real.found or real.path_pts is None or det.path_pts is None:
                    det = real if not real.found else det
                else:
                    Lr = float(np.sum(np.hypot(*np.diff(real_ctl.bird_to_car(real.path_pts), axis=0).T)))
                    q = real_ctl.bird_to_car(det.path_pts)
                    Lq = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
                    keep = max(2, int(np.sum(Lq <= Lr)))
                    det.path_pts = det.path_pts[:keep]
            cmd = pipe.controller.update(det, t)

            class _Res:
                pass
            res = _Res()
            res.detection, res.command, res.overlay = det, cmd, None
            video = False
        else:
            res = pipe.step(frame, t, render=video)
            cmd = res.command
        hint = None
        base = cmd
        map_localized = learner is not None and map_tracking
        if mapped is not None:
            mapped.assisted, mapped.boost = False, 0.0
        if map_localized or mapped is not None:
            line, tier = (mapped.measure(res) if map_drive == 18
                          else map_line(res, pipe.curve.cl if pipe.curve is not None else None, project))
            if mapped is not None:
                mapped.observe(frame, t, line, tier)
                map_localized = mapped.localized
                if map_drive != 18:
                    cmd = mapped.command(pipe, res, line, tier, t)
                    if cmd is not base:
                        res.command = cmd
                        pipe._set_history(t, wheel=cmd.wheel, speed=cmd.speed)
                        assist_frames += 1
                        if first_assist_t is None:
                            first_assist_t = round(t, 3)
                    if mapped.boost:
                        boost_frames += 1
                        speed_steps[mapped.complete_laps + 1] = mapped.boost
            else:
                predicted_xy = motion_model.point(0)
                predicted_yaw = motion_model.psi
                while motion_model.t < t - 1e-9:
                    motion_model.step(min(0.01, t - motion_model.t))
                delta = np.r_[(motion_model.point(0) - predicted_xy) @ rotation(predicted_yaw),
                              motion_model.psi - predicted_yaw]
                learner.observe(frame, t, line, tier, command_motion=delta)
            if map_localized and learner.centerline is not None:
                hint = learner.bend_ahead(update=map_drive != 18)
                if hint is not None:
                    map_hints += 1
                    side, ahead = hint
                    _, arc, _ = track.project(sim.veh.point(0), sim.ref.hint)
                    # Allow two map samples of uncertainty in the location of the bend.
                    for offset in (-0.04, 0.0, 0.04):
                        h0 = track.pose_at(arc + ahead + offset)[2]
                        h1 = track.pose_at(arc + ahead + offset + 0.08)[2]
                        if side * wrap(h1 - h0) >= math.radians(20):
                            correct_map_hints += 1
                            break
        if asg:                                  # ASG4 units = the sim's units
            wheel, speed = cmd.wheel, cmd.speed
        else:
            wheel, speed = mobilcar_control(cfg, car, mapping, cmd.wheel, cmd.speed)
        sim.set_control(wheel, speed)
        if map_localized or mapped is not None:
            motion_model.command(t + .012, wheel, speed)
        lat, widths = track.lateral_many(sim.veh.wheels(), sim.ref.hint, with_width=True)
        margin = float((widths - np.abs(lat)).min())
        # The referee samples before putting the car back on the track.
        measured_margin = min(margin, *sim.ref.seg_margin.values())
        min_margin = min(min_margin, measured_margin)
        if first_wheel_crossing is None and measured_margin < 0.0:
            first_wheel_crossing = {"t": round(t, 3), "s_m": round(float(sim.ref.s_prev), 3),
                                    "spot": track_gen.spot_name(track.id, sim.ref.s_prev)}
        if first_lap_margin is None and sim.ref.lap_times:
            first_lap_margin = measured_margin
        path.append(sim.veh.point(0).copy())
        if first_exit is None and sim.ref.exits > 0:
            first_exit = {"t": round(t, 2), "s_m": round(float(sim.ref.s_prev), 3),
                          "spot": track_gen.spot_name(track.id, sim.ref.s_prev)}
        if lap_clean is None and sim.ref.lap_times and sim.ref.exits == 0:
            lap_clean = sim.ref.lap_times[0]
        p = cmd.plan
        row = [round(t, 3), round(float(sim.ref.s_prev), 3), track_gen.spot_name(track.id, sim.ref.s_prev),
                     res.detection.source, round(cmd.wheel, 1), round(cmd.speed, 1), round(wheel, 1),
                     round(math.degrees(sim.veh.delta), 2), round(sim.veh.v, 3), round(margin, 4),
                     round(float(sim.ref.cte), 4), cmd.state,
                     None if p is None else round(getattr(p, "curve_deg", 0.0), 1), sim.ref.exits]
        if learn_map:
            row.extend(hint if hint is not None else ("", ""))
        if mapped is not None:
            row.extend([mapped.complete_laps, round(base.wheel, 2), round(base.speed, 2),
                        int(mapped.assisted), round(mapped.boost, 2)])
        if map_drive == 18:
            pose = np.round(mapped.learner.pose, 4) if mapped.tracking else ("", "", "")
            row.extend([mapped.phase, len(mapped.pixels), tier, *pose])
        rows.append(row)
        if video:
            ov = res.overlay
            if mapped is not None:
                ov = pipe.render_result(res)
            if map_drive == 18:
                ov = mapped.draw_overlay(ov, inset=False)
            if map_video is not None:
                ov = map_video.render(ov, frame, learner, t, sim.ref.laps, map_resets, hint, map_localized,
                                      tracker=mapped if map_drive == 18 else None)
            if writer is None:
                writer = cv2.VideoWriter(str(out / f"{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                                         (ov.shape[1], ov.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer for {tag}")
            if map_video is None:
                writer.write(ov)
            else:
                # Preserve the simulation clock despite the camera's variable frame spacing.
                while video_index < round(t * 25) and previous_video_frame is not None:
                    writer.write(previous_video_frame)
                    video_index += 1
                previous_video_frame = ov
    if writer is not None:
        if previous_video_frame is not None:
            writer.write(previous_video_frame)
        writer.release()
    with (out / f"{tag}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        header = ["t", "s_m", "spot", "src", "wheel", "speed", "sim_wheel", "steer_deg", "v", "margin",
                  "cte", "state", "curve", "exits"]
        if learn_map:
            header += ["map_turn", "map_turn_distance_m"]
        if mapped is not None:
            header += ["map_laps_complete", "base_wheel", "base_speed", "map_assist", "map_speed_boost"]
        if map_drive == 18:
            header += ["demo18_phase", "lane_samples", "lane_tier", "map_x_m", "map_y_m", "map_yaw_rad"]
        w.writerow(header)
        w.writerows(rows)
    cv2.imwrite(str(out / f"{tag}.png"), draw_track(track, path, falls))
    sc = sim.ref.scores()
    result = {"run": tag, "seed": seed, "clean_lap_s": lap_clean, "laps": sc["laps"], "exits": sc["exits"],
            "first_exit": first_exit, "lap_times": sc["lap_times"], "mean_abs_cte": sc["mean_abs_cte"],
            "max_abs_cte": sc["max_abs_cte"], "min_wheel_margin_m": round(min_margin, 4),
            "first_wheel_crossing": first_wheel_crossing, "first_lap_margin_m": first_lap_margin,
            "distance_m": sc["distance_total_m"]}
    if learner is not None:
        report = {"closed_at_s": learner.closed_at, "observations": len(learner.observations),
                  "visual_motion_frames": learner.motion_frames, "missed_motion_frames": learner.missed_motion,
                  "longest_motion_gap_frames": learner.longest_gap, "odometry_distance_m": learner.distance,
                  "final_pose": learner.pose.tolist(), "resets": map_resets, "bend_hint_frames": map_hints,
                  "visual_relocalizations": map_relocalizations,
                  "reset_events": map_reset_events,
                  "bend_hints_matching_reference": correct_map_hints}
        if learner.centerline is not None:
            world = learner.centerline @ rotation(map_start[2]).T + np.array(map_start[:2])
            error = np.linalg.norm(world[:, None] - track.xy[None, :], axis=2).min(axis=1)
            coverage_error = np.linalg.norm(track.xy[:, None] - world[None, :], axis=2).min(axis=1)
            report.update(centerline_m=learner.centerline.tolist(), closure_correction=learner.closure_error.tolist(),
                          closure_inliers=learner.closure_inliers,
                          map_to_track_p90_m=float(np.quantile(error, .9)),
                          track_to_map_p90_m=float(np.quantile(coverage_error, .9)))
            cv2.imwrite(str(out / f"{tag}_learned.png"), draw_track(track, np.vstack([world, world[0]]), []))
        (out / f"{tag}_learned.json").write_text(json.dumps(report, indent=2) + "\n")
        result["learned_map_closed"] = learner.centerline is not None
        result["bend_hint_frames"] = map_hints
    if mapped is not None:
        result.update(map_laps_complete=mapped.complete_laps, map_assist_frames=assist_frames,
                      map_first_assist_s=first_assist_t, map_boost_frames=boost_frames,
                      map_speed_boost_by_lap=speed_steps)
    if map_drive == 18:
        mapped.save(out / f"{tag}_demo18.json")
        result.update(map_status=learner.finish_status, map_closed_at_s=learner.closed_at,
                      map_measured_coverage=learner.measured_coverage, map_max_gap_m=learner.max_gap_m,
                      map_bridged_samples=0 if learner.inferred is None else int(learner.inferred.sum()),
                      map_tracked_frames=mapped.tracked_frames)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/archive/real_car_lap.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--latency", type=float, default=REAL_LATENCY_S)
    ap.add_argument("--speed-scale", type=float, default=REAL_SPEED_SCALE)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/sim_lap")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--strict", action="store_true", help="require every wheel to stay within the lane for the first lap")
    ap.add_argument("--learn-map", action="store_true", help="learn and validate a map from the camera during the run")
    ap.add_argument("--map-drive", type=int, choices=(18, 20, 21), help="use the matching live demo's map driving policy")
    ap.add_argument("--label", default="")
    ap.add_argument("--track", default="x_home", help="x_home, x_home_rev, pink_a, pink_b, m_oval, m_tight, m_uturn, "
                    "m_hairpin, m_chicane, x_friend")
    ap.add_argument("--oracle", nargs="?", const="full", default="", help="true centre line instead of the detector ('trunc': cut to the detector's length)")
    ap.add_argument("--set", action="append", default=[], help="section.key=value config override")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in a.seeds:
        r = run_one(a.config, seed, a.seconds, a.latency, a.speed_scale, a.start, a.out,
                    a.video, a.label, a.set, a.oracle, a.learn_map, a.map_drive, a.track)
        results.append(r)
        print(json.dumps(r), flush=True)
    ok = sum(r["clean_lap_s"] is not None and (not a.strict or r["first_lap_margin_m"] >= 0)
             and (not (a.learn_map or a.map_drive) or r["learned_map_closed"])
             for r in results)
    label = "LAPS WITHOUT A WHEEL CROSSING" if a.strict else "CLEAN LAPS"
    if a.learn_map or a.map_drive:
        label += " WITH A LEARNED MAP"
    print(f"{label}: {ok}/{len(results)}  (latency {a.latency} s, speed scale {a.speed_scale})")
    (a.out / f"summary_{a.label or Path(a.config).stem}.json").write_text(json.dumps(results, indent=1))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
