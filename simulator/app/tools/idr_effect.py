"""Does the car's 1 Hz IDR frame move the detection? (S13d, on the S13b recordings)

Usage:
    python -m app.tools.idr_effect races/web_manual_20261203_204940 [more race dirs ...]
        [--config real.yaml] [--set key=value ...] [--csv out.csv]

Per frame of <dir>/original.mp4 (sequential index = the `frame` column of debug.csv, whose
`cap_idr` / `cap_fidx` columns flag the car's H.264 IDR frames, `fidx % 25 == 1`):
- frame difference: mean |gray - previous gray| at proc size (the 1 Hz keyframe pumping, S13c-a);
- paper level: the detector's dark_on_light paper level (75th percentile of V in the scan bands);
- detector + LaneFilter as in the pipeline: the raw single-frame centre x at near_row and
  the width at near_row, and the filtered tier.
Step = |value - previous frame's value|, counted only when both frames have a tier-0
detection (the car on the board, lines in view). Phase = frames since the clip's IDR phase
(fidx - IDR fidx) % 25. The car's 30 -> 25 fps skip drops one sensor frame every 5 stream
frames (S13c-a), so every 5th frame should follow a 67 ms gap; a frame-difference step every 5
frames is seen on the board clips (also with the car still), and the IDR always lands
on such a frame. The fair comparison is therefore IDR (phase 0) vs P frames on the same skip
phase (5, 10, 15, 20); "all P" is printed too. (debug.csv has no car frame clock, only the
rx - cts jitter, so the skip shows as the 5-periodic frame-difference step, not as a gap.)
The recorder re-encodes the stream (MPEG-4 Part 2), so the frame difference also shows
whether the IDR step survives that re-encode (if not, the test is blind).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app.tools.eval_paper import parse_set
from app.vision.lane_detector import DEFAULT_CONFIG, DetectorConfig, LaneDetector
from app.vision.lane_filter import LaneFilter

FIELDS = ("clip", "frame", "t", "fidx", "idr", "jitter_ms", "tier", "x_near", "w_near", "paper", "fdiff")


def debug_meta(race: Path) -> list[dict]:
    with open(race / "debug.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(race: Path, cfg: DetectorConfig) -> list[dict]:
    meta = debug_meta(race)
    det, filt = LaneDetector(cfg), LaneFilter(cfg)
    y = cfg.near_row
    cap = cv2.VideoCapture(str(race / "original.mp4"))
    rows, prev, i = [], None, 0
    while i < len(meta):
        ok, f = cap.read()
        if not ok:
            break
        m = meta[i]
        t = float(m["time"])
        proc = det.preprocess(f)
        gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY).astype(np.int16)
        fdiff = float(np.abs(gray - prev).mean()) if prev is not None else np.nan
        prev = gray
        bands = cv2.cvtColor(proc[det.band_idx.ravel()], cv2.COLOR_BGR2HSV)[..., 2]
        d = det.detect(proc, t, filt.prior(t), filt.width if filt.ready else None)
        s = filt.update(d, t)
        a, y0 = d.width_model
        rows.append({
            "clip": race.name[-6:], "frame": i, "t": t,
            "fidx": int(m["cap_fidx"]) if m.get("cap_fidx") else -1,
            "idr": int(m["cap_idr"]) if m.get("cap_idr") else 0,
            "jitter_ms": float(m["rx_cts_ms"]) if m.get("rx_cts_ms") else np.nan,
            "tier": -1 if s is None else s.fallback_tier,
            "x_near": d.state.center_x(y) if d.state is not None else np.nan,
            "w_near": a * (y - y0) if d.state is not None else np.nan,
            "paper": float(np.percentile(bands, cfg.paper_pct)), "fdiff": fdiff,
        })
        i += 1
    return rows


def idr_phase(rows: list[dict]) -> dict[str, int]:
    """Per clip: the most common fidx % 25 of the IDR frames."""
    out = {}
    for clip in dict.fromkeys(r["clip"] for r in rows):
        ph = [r["fidx"] % 25 for r in rows if r["clip"] == clip and r["idr"]]
        out[clip] = int(np.bincount(ph, minlength=25).argmax()) if ph else 0
    return out


def steps(rows: list[dict], key: str, tier0: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """|step| per frame (both frames tier 0 if `tier0`, consecutive car frames); idr flag;
    phase relative to the clip's IDR phase."""
    ip = idr_phase(rows)
    out, idr, ph = [], [], []
    for p, r in zip(rows, rows[1:]):
        if p["clip"] != r["clip"] or (tier0 and (p["tier"] != 0 or r["tier"] != 0)):
            continue
        if r["fidx"] - p["fidx"] != 1:          # a lost car frame: not one GOP step
            continue
        v = abs(r[key] - p[key])
        if np.isfinite(v):
            out.append(v), idr.append(r["idr"]), ph.append((r["fidx"] - ip[r["clip"]]) % 25)
    return np.array(out), np.array(idr, bool), np.array(ph)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("races", nargs="+", type=Path)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    cfg = replace(DetectorConfig.from_yaml(a.config), **parse_set(a.set))
    rows = []
    for race in a.races:
        r = run(race, cfg)
        n_idr = sum(x["idr"] for x in r)
        print(f"{race.name}: {len(r)} frames, {n_idr} IDR, tier0 {100 * np.mean([x['tier'] == 0 for x in r]):.1f}%")
        rows += r
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
    print(f"{'step at frame':14s} {'n IDR':>6s} {'IDR p50':>8s} {'IDR p95':>8s} "
          f"{'skipP p50':>9s} {'skipP p95':>9s} {'allP p50':>8s} {'allP p95':>8s} {'p50 x':>6s} {'p95 x':>6s}")
    for key, unit in (("fdiff", "grey"), ("paper", "V"), ("x_near", "px"), ("w_near", "px")):
        v, idr, ph = steps(rows, key)
        same = ~idr & np.isin(ph, (5, 10, 15, 20))
        if not idr.any() or not same.any():
            print(f"{key}: no IDR / P split")
            continue
        i50, i95 = np.percentile(v[idr], [50, 95])
        s50, s95 = np.percentile(v[same], [50, 95])
        p50, p95 = np.percentile(v[~idr], [50, 95])
        print(f"{key + ' (' + unit + ')':14s} {idr.sum():6d} {i50:8.2f} {i95:8.2f} {s50:9.2f} {s95:9.2f} "
              f"{p50:8.2f} {p95:8.2f} {i50 / max(s50, 1e-9):6.2f} {i95 / max(s95, 1e-9):6.2f}")
        if key in ("fdiff", "x_near"):
            med = [np.median(v[ph == k]) if (ph == k).any() else np.nan for k in range(25)]
            print("   p50 by phase: " + " ".join(f"{m:.1f}" for m in med))


if __name__ == "__main__":
    main()
