"""S14w gate: wide entry (PD `wide_entry`) vs. the S14c baseline `tuned_real_comp.yaml`.

    python -m app.training.s14w_gate [--seeds 40] [--seed0 100] [--workers 8] [--out races/sim_s14_calibration/s14w]

Runs every (variant, car profile, latency) on the card's tracks (bypass, 60 s, hold-out cars 100+) and
writes one summary row per (variant, car, latency, track): exits, p10 distance to the first exit,
mean speed, per-segment |CTE| / wheel margin (referee, S14w) and the wide-entry trigger counts.
A variant is the baseline config plus PD overrides (see VARIANTS).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from app.control.pd_image import PDImageConfig
from app.control.selector import SelectorConfig
from app.training.benchmark import run_benchmark

BASE = Path("app/control/config/tuned_real_comp.yaml")
TRACKS = ["x_friend", "m_tight", "m_uturn", "m_holdout", "m_oval", "m_chicane", "m_hairpin",
          "mrand1", "mrand2", "mrand3"]
VARIANTS = {
    "base": {},
    "A_strict": dict(wide_entry=1.0, we_r_out_m=0.13, we_inside=1.0, we_max_off_m=0.02),
    "C_rout30": dict(wide_entry=1.0, we_r_out_m=0.30, we_inside=1.0, we_max_off_m=0.02),
}
LATENCIES = [None, 0.155, 0.18, 0.22]


def seg_summary(rs, key):
    vals = [r.segments.get(key) for r in rs if r.segments.get(key) and r.segments[key]["frames"]]
    if not vals:
        return None
    fr = np.array([v["frames"] for v in vals], float)
    return {"frames": int(fr.sum()),
            "mean_abs_cte": round(float(np.average([v["mean_abs_cte"] for v in vals], weights=fr)), 4),
            "max_abs_cte": round(float(max(v["max_abs_cte"] for v in vals)), 4),
            "min_margin_m": round(float(min(v["min_margin_m"] for v in vals)), 4),
            "p05_margin_m": round(float(np.percentile([v["min_margin_m"] for v in vals], 5)), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--cars", nargs="+", default=["real", "real_hard"])
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--out", type=Path, default=Path("races/sim_s14_calibration/s14w"))
    a = ap.parse_args(argv)
    base = PDImageConfig.from_yaml(BASE)
    sel = SelectorConfig.from_yaml(BASE, "pd")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in a.variants:
        cfg = replace(base, **VARIANTS[v])
        for car in a.cars:
            for lat in LATENCIES:
                rs, _ = run_benchmark(a.tracks, list(range(a.seed0, a.seed0 + a.seeds)), cfg, duration_s=60.0,
                                      workers=a.workers, sel_cfg=sel, car=car, latency_s=lat)
                for tid in a.tracks:
                    tr = [r for r in rs if r.track_id == tid]
                    d = sorted(r.distance_to_first_exit_m for r in tr)
                    row = {"variant": v, "car": car, "latency": lat if lat is not None else "drawn", "track": tid,
                           "runs": len(tr), "exits": int(sum(r.exits for r in tr)),
                           "clean": int(sum(r.exits == 0 for r in tr)),
                           "p10": round(float(np.percentile(d, 10)), 3),
                           "mean_speed": round(float(np.mean([r.mean_speed_mps for r in tr])), 4),
                           "we_frames": int(sum(r.we_frames for r in tr)), "we_false": int(sum(r.we_false for r in tr)),
                           "frames": int(sum(r.n_frames for r in tr))}
                    for k in ("straight", "normal", "tight"):
                        row[k] = seg_summary(tr, k)
                    rows.append(row)
                    print(json.dumps({k: row[k] for k in ("variant", "car", "latency", "track", "exits", "clean",
                                                          "p10", "mean_speed", "we_frames", "we_false")}), flush=True)
    (a.out / "gate.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
