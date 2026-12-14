"""Measure the real car from its own recordings: delay camera -> wheels, speed, and steering.

For every pair of frames a few frames apart, the center path seen in the first frame
is moved by the commands that were acting in between (Controller's bicycle model);
the parameters that make it land best on the path seen in the second frame are the
car's. Prints the config values (controller section) for the config the run used:
    latency_s, motion_px_s_per_pct, motion_dead_pct, steer_left_scale, steer_right_scale,
    steer_center_deg

usage: .venv/bin/python car_calibration/calibrate_motion.py RUN_DIR [RUN_DIR ...] --config CONFIG_THE_RUNS_USED.json

A run needs original.mp4 (or .original.raw) and commands.csv (the commands really sent).
Runs saved before v0.7 may have an empty commands.csv: then the commands are rebuilt by
replaying the run with --config and timing.csv (pass the config of the code that drove,
with latency_s 0). Use runs where the car really drove on the track; frames where it
was carried are mostly rejected by the "center line on both frames" filter.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.config import load_config               # noqa: E402
from mobilcar.controller import Controller            # noqa: E402
from mobilcar.lane_detector import CENTER             # noqa: E402
from mobilcar.pipeline import Cropped, LanePipeline   # noqa: E402

GAP = 5            # frames between the two paths of a pair
ROWS_FROM = (330.0, 690.0)


def frames(run: Path, width: int, height: int):
    mp4 = run / "original.mp4"
    if mp4.exists():
        cap = cv2.VideoCapture(str(mp4))
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f[:height] if f.shape[0] != height else f
    raw = run / ".original.raw"
    size = width * height * 3
    with open(raw, "rb") as fh:
        while True:
            b = fh.read(size)
            if len(b) < size:
                return
            yield np.frombuffer(b, np.uint8).reshape(height, width, 3).copy()


def load_run(run: Path, cfg_path: str):
    """[(t, wheel, speed, source, path_pts)] for the processed frames of a run."""
    cfg = load_config(cfg_path)
    cfg.controller.latency_s = 0.0
    cfg.controller.lost_follow_path = False
    cfg.controller.steer_map_real_lock = False     # replay = the v0.6 code that drove those runs
    cfg.controller.measure_speed = False
    cfg.car.steering_center_byte = None            # fit the plain lock model (not a derived curve)
    cfg.controller.steer_curve = None
    pipe = LanePipeline(cfg)
    width, height = cfg.video.work_width, cfg.video.work_height - pipe.y0
    rows = []
    cmd_csv = run / "commands.csv"
    if cmd_csv.exists() and cmd_csv.stat().st_size > 40:
        rows = [r for r in csv.DictReader(open(cmd_csv)) if r["processed"] == "1"]
        by_frame = {int(r["frame"]): (float(r["time"]), float(r["wheel"]), float(r["speed"])) for r in rows}
        replay = False
    else:
        timing = list(csv.DictReader(open(run / "timing.csv")))
        by_frame = {int(r["frame"]): (float(r["t_arrive"]), None, None) for r in timing}
        replay = True
        print(f"{run}: commands.csv empty - rebuilding the commands by replay with {cfg_path}")
    out = []
    for i, f in enumerate(frames(run, width, height)):
        if i not in by_frame:
            continue
        t, w, s = by_frame[i]
        res = pipe.step(Cropped(f, pipe.y0), t, render=False)
        if replay:
            w, s = res.command.wheel, res.command.speed
        d = res.detection
        pts = pipe.controller._path_pts_from(d) if d.found else None
        out.append((t, w, s, d.source, pts))
    return out, cfg


def seg_dist(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    A, B = Q[:-1], Q[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-9)
    AP = P[:, None, :] - A[None]
    t = np.clip((AP * AB[None]).sum(2) / L2[None], 0, 1)
    C = A[None] + t[..., None] * AB[None]
    return np.sqrt(((P[:, None, :] - C) ** 2).sum(2)).min(1)


def make_pairs(runs_data):
    pairs = []
    for hist, data in runs_data:
        for a in range(len(data) - GAP):
            ta, _, sa, src_a, Pa = data[a]
            tb, _, sb, src_b, Pb = data[a + GAP]
            if src_a != CENTER or src_b != CENTER or Pa is None or Pb is None:
                continue
            if sa <= 0 or sb <= 0 or tb - ta > 0.45:
                continue
            P = Pa[(Pa[:, 1] > ROWS_FROM[0]) & (Pa[:, 1] < ROWS_FROM[1])]
            if len(P) >= 4 and len(Pb) >= 3:
                pairs.append((hist, ta, tb, P, Pb))
    return pairs


def score(ctl: Controller, pairs, latency: float, side: str | None = None) -> float:
    errs = []
    for hist, ta, tb, P, Pb in pairs:
        if side is not None:
            acting = [w for t, w, _ in hist if ta - latency - 0.04 <= t <= tb - latency]
            if not acting:
                continue
            m = float(np.mean(acting))
            if (side == "left" and m >= 25.0) or (side == "right" and m <= 75.0):
                continue
        ctl.cmd_hist = hist
        Q = ctl._to_pose_frame(P, ctl._cmd_pose(ta - latency, tb - latency))
        Q = Q[(Q[:, 1] > 250.0) & (Q[:, 1] < 700.0)]
        if len(Q) >= 3:
            errs.append(float(np.mean(seg_dist(Q, Pb))))
    return float(np.median(errs)) if len(errs) >= 30 else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--config", required=True, help="the config the runs were driven with")
    a = ap.parse_args()

    runs_data = []
    cfg = None
    for r in a.runs:
        data, cfg = load_run(Path(r), a.config)
        runs_data.append(([(t, w, s) for t, w, s, _, _ in data], data))
    pairs = make_pairs(runs_data)
    c = cfg.controller
    c.steer_left_scale = c.steer_right_scale = 1.0
    ctl = Controller(c, cfg.roi.bird_width, cfg.roi.bird_height)
    print(f"{len(pairs)} frame pairs")
    if len(pairs) < 100:
        sys.exit("too few frames with the center line on both frames - use longer driving runs")

    dead = 600.0 / max(cfg.car.throttle_max_byte - cfg.car.throttle_stop_byte, 1)   # ~6 bytes over stop
    c.motion_dead_pct = dead
    c.motion_px_s_per_pct = 0.0
    still = score(ctl, pairs, 0.0)

    # 1. speed, common steering and delay
    best = None
    for k in np.arange(0.6, 4.01, 0.3):
        for sc in (0.3, 0.45, 0.6, 0.8, 1.0):
            for lat in np.arange(0.25, 0.86, 0.1):
                c.motion_px_s_per_pct, c.steer_left_scale, c.steer_right_scale = k, sc, sc
                e = score(ctl, pairs, lat)
                if best is None or e < best[0]:
                    best = (e, k, sc, lat)
    e1, k, sc, lat = best
    # refine delay and speed
    for kk in np.arange(k - 0.2, k + 0.21, 0.1):
        for ll in np.arange(lat - 0.08, lat + 0.081, 0.04):
            c.motion_px_s_per_pct, c.steer_left_scale, c.steer_right_scale = kk, sc, sc
            e = score(ctl, pairs, ll)
            if e < best[0]:
                best = (e, kk, sc, ll)
    e1, k, sc, lat = best
    c.motion_px_s_per_pct = k

    # 2. each side alone, for every guess of the wheel angle at Wheel 50 (servo center)
    best_c = None
    for center in np.arange(-6.0, 6.01, 1.0):
        c.steer_center_deg = float(center)
        sides = {}
        for side in ("left", "right"):
            cand = []
            for s in np.arange(0.2, 1.21, 0.05):
                c.steer_left_scale = s if side == "left" else sc
                c.steer_right_scale = s if side == "right" else sc
                cand.append((score(ctl, pairs, lat, side), s))
            e, s = min(cand)
            sides[side] = s if np.isfinite(e) else sc
        c.steer_left_scale, c.steer_right_scale = sides["left"], sides["right"]
        e = score(ctl, pairs, lat)
        if best_c is None or e < best_c[0]:
            best_c = (e, float(center), dict(sides))
    e_c, center, sides = best_c
    c.steer_center_deg = 0.0

    print(f"error: car not moving {still:.2f} px -> fitted {e1:.2f} px (median, lower is better)")
    print("put in the controller section of", a.config)
    print(f'    "latency_s": {lat:.2f},')
    print(f'    "motion_px_s_per_pct": {k:.2f},')
    print(f'    "motion_dead_pct": {dead:.1f},')
    print(f'    "steer_left_scale": {sides["left"]:.2f},')
    print(f'    "steer_right_scale": {sides["right"]:.2f},')
    print(f'    "steer_center_deg": {center:.1f},')
    print(f"(full lock left ~{sides['left'] * c.max_steer_deg:.1f} deg, right ~{sides['right'] * c.max_steer_deg:.1f} deg; "
          f"at Wheel 50 the wheels point {abs(center):.0f} deg {'right' if center > 0 else 'left' if center < 0 else 'straight'}; "
          f"error with all fitted {e_c:.2f} px)")


if __name__ == "__main__":
    main()
