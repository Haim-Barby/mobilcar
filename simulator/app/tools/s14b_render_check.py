"""S14b: does the S13d-b paper guard keep the good detections on the rendered micro paper mat?

    python -m app.tools.s14b_render_check [--tracks m_holdout m_tight x_friend] [--cars 100 101 102]
        [--car real] [--step 0.01] [--out races/sim_s14_calibration/s14b/render_check.json]

The car is placed on the true centre line (clean road frames: no exits, no clutter in the band)
and moved `step` m a frame (25 fps) for one lap, rendered in full (`FpvRenderer`, micro camera +
paper texture + the run's image effects), and the same frames go through two detectors: the real
config (`real.yaml`, `paper_guard` on) and the same with the guard off. Reported per track:
- `paper_pass`: share of road-centre pixels on the scan rows that pass the guard's paper test
  (V >= guard_v_rel x the band's guard_pct percentile of V, and not warm), i.e. the margin;
- `det_rate_on` / `det_rate_off`: frames with a detection, guard on / off;
- `guard_drops`: detections the guard dropped (the S14b criterion: ~0 on clean road frames);
- `polarity`: what `auto` decided (must be dark_on_light on paper).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app.sim import track_gen
from app.sim.render import FpvRenderer
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
from app.vision.lane_detector import DetectorConfig, LaneDetector
from app.vision.lane_filter import LaneFilter


def paper_pass(frame: np.ndarray, det_cfg: DetectorConfig, cam, x_c: np.ndarray, rows: np.ndarray) -> float:
    """Share of pixels within +-0.15 lane widths of the true road centre (rows `rows`, centre columns
    `x_c`) that the guard's paper test accepts on this frame."""
    c = det_cfg
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ok = tot = 0
    for y, xc in zip(rows, x_c):
        V = hsv[int(y), :, 2].astype(float)
        lev = np.percentile(V, c.guard_pct)
        w = cam.width_px(y) if hasattr(cam, "width_px") else 40.0
        lo, hi = int(max(xc - 0.15 * w, 0)), int(min(xc + 0.15 * w, frame.shape[1] - 1))
        if hi <= lo:
            continue
        seg = hsv[int(y), lo:hi]
        h_lo, h_hi, s_min = c.guard_warm
        warm = (seg[:, 0] >= h_lo) & (seg[:, 0] <= h_hi) & (seg[:, 1] >= s_min)
        good = (seg[:, 2] >= c.guard_v_rel * lev) & ~warm
        ok += int(good.sum())
        tot += len(seg)
    return ok / tot if tot else float("nan")


def check(track_id: str, seed: int, car_profile: str, step: float) -> dict:
    rng = np.random.default_rng(seed)
    car = CarParams.from_yaml(car_yaml_path(car_profile), rng=rng)
    track = track_gen.get_track(track_id, lane_w=car.lane_w_m)
    on_cfg = DetectorConfig.from_yaml()
    off_cfg = replace(on_cfg, paper_guard=False)
    rend = FpvRenderer(track, car, on_cfg, rng=rng, texture_seed=seed)
    dets = {k: (LaneDetector(c), LaneFilter(c)) for k, c in (("on", on_cfg), ("off", off_cfg))}
    n = int(track.length / step)
    got = {"on": 0, "off": 0}
    passes = []
    rows = np.array([on_cfg.near_row, on_cfg.mid_row, on_cfg.far_row], float)
    for i in range(n):
        s = i * step
        x, y, psi = track.pose_at(s)
        veh = Vehicle(car, x, y, psi)
        frame = rend.render_pose(veh, 0.04 * i)
        t = 0.04 * i
        for k, (d, f) in dets.items():
            det = d.detect(frame, t, f.prior(t), f.width if f.ready else None)
            f.update(det, t)
            got[k] += det.state is not None
        if i % 10 == 0:          # paper margin on the true centre: project the centre line ahead
            cam = rend.cam
            p = veh.point(car.cam_forward_m)
            j = track.project(p)[0]
            ahead = track.xy[(j + np.arange(1, 80)) % track.n]
            fwd = np.array([np.cos(psi), np.sin(psi)])
            right = np.array([np.sin(psi), -np.cos(psi)])
            rel = ahead - p
            Z, X = rel @ fwd, rel @ right
            keep = Z > 0.02
            if keep.sum() > 3:
                u, v = cam.to_image(X[keep], Z[keep])
                order = np.argsort(v)
                xc = np.interp(rows, v[order], u[order], left=np.nan, right=np.nan)
                good = np.isfinite(xc)
                if good.any():
                    passes.append(paper_pass(frame, on_cfg, cam, xc[good], rows[good]))
    d_on = dets["on"][0]
    return {"track": track_id, "seed": seed, "frames": n, "det_rate_on": round(got["on"] / n, 4),
            "det_rate_off": round(got["off"] / n, 4), "guard_drops": int(d_on.guard_drops),
            "guard_drop_rate": round(d_on.guard_drops / n, 4),
            "paper_pass_mean": round(float(np.nanmean(passes)), 4) if passes else None,
            "paper_pass_min": round(float(np.nanmin(passes)), 4) if passes else None,
            "polarity": d_on.polarity,
            "warm_test_on": bool(d_on._paper_ref is not None and d_on._paper_ref < on_cfg.guard_warm_paper)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tracks", nargs="+", default=["m_holdout", "m_tight", "x_friend"])
    ap.add_argument("--cars", nargs="+", type=int, default=[100, 101, 102])
    ap.add_argument("--car", default="real")
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = []
    for tid in a.tracks:
        for s in a.cars:
            r = check(tid, s, a.car, a.step)
            print(json.dumps(r))
            res.append(r)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
