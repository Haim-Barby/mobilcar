"""Before/after markdown tables from two `eval_sim` output folders (S8b).

    python -m app.tools.eval_compare races/eval_sim/baseline races/eval_sim/s8b_after

Only the (track, seed, controller) runs present in both are compared. Rates are pooled over
the frames of all runs (from the per-frame CSVs, which eval_sim writes next to the JSON);
steering jumps after a PP <-> PD switch are pooled over all switches.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

CLASSES = ("straight", "entry", "bend")
JUMP_WIN = 0.3

def load(d):
    runs = json.load(open(Path(d) / "summary.json"))["runs"]
    for r in runs:
        r["frames_"] = list(csv.DictReader(open(Path(d) / f"{r['track']}_s{r['seed']}_{r['controller']}.csv")))
    return runs

def pooled(runs, ctrl, tracks=None):
    rs = [r for r in runs if r["controller"] == ctrl and (tracks is None or r["track"] in tracks)]
    F = [f for r in rs for f in r["frames_"]]
    out = {"runs": len(rs), "exits": sum(r["exits"] for r in rs), "clean": sum(r["exits"] == 0 for r in rs),
           "dist": np.mean([r["distance_total_m"] for r in rs])}
    for key in ("wrong_det", "wrong_filt"):
        for c in CLASSES:
            a = np.array([int(f[key]) for f in F if f["cls"] == c and f[key] != "-1"])
            out[f"{key}_{c}"] = 100 * a.mean() if len(a) else np.nan
    for c in CLASSES:
        a = np.array([1 - int(f["sanity"]) for f in F if f["cls"] == c and f["sanity"] != "-1"])
        out[f"san_{c}"] = 100 * a.mean() if len(a) else np.nan
    jumps, sw, dur = [], 0, 0.0
    for r in rs:
        fr = r["frames_"]; act = [f["active"] for f in fr]
        t = np.array([float(f["t"]) for f in fr]); wh = np.array([float(f["wheel"]) for f in fr])
        idx = [i for i in range(1, len(act)) if act[i] != act[i - 1]]
        sw += len(idx); dur += t[-1] - t[0]
        for i in idx:
            k = np.flatnonzero((t >= t[i]) & (t <= t[i] + JUMP_WIN)); k = k[k >= 1]
            if len(k): jumps.append(np.abs(wh[k] - wh[k - 1]).max())
    out["sw_min"] = sw / max(dur / 60, 1e-9)
    out["jump"] = (np.median(jumps), np.percentile(jumps, 90), np.max(jumps)) if jumps else None
    return out

def fmt(v, d=1):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"

def table(before, after, ctrl, tracks_list):
    rows = ["| track | runs clean (before → after) | exits | dist m | wrong line raw st/entry/bend % | wrong line filtered st/entry/bend % | sanity fail st/entry/bend % | switches/min | jump med/p90/max % |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, tr in tracks_list:
        b, a = pooled(before, ctrl, tr), pooled(after, ctrl, tr)
        tri = lambda o, k: "/".join(fmt(o[f"{k}_{c}"]) for c in CLASSES)
        j = lambda o: "-" if o["jump"] is None else "/".join(f"{x:.0f}" for x in o["jump"])
        rows.append(f"| {name} | {b['clean']}/{b['runs']} → {a['clean']}/{a['runs']} | {b['exits']} → {a['exits']} | {fmt(b['dist'])} → {fmt(a['dist'])} | "
                    f"{tri(b, 'wrong_det')} → {tri(a, 'wrong_det')} | {tri(b, 'wrong_filt')} → {tri(a, 'wrong_filt')} | "
                    f"{tri(b, 'san')} → {tri(a, 'san')} | " + (f"{b['sw_min']:.1f} → {a['sw_min']:.1f} | {j(b)} → {j(a)} |" if ctrl == 'pp' else "- | - |"))
    return "\n".join(rows)

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    before, after = load(sys.argv[1]), load(sys.argv[2])
    keys = {(r["track"], r["seed"], r["controller"]) for r in after}
    before = [r for r in before if (r["track"], r["seed"], r["controller"]) in keys]
    tracks = sorted({r["track"] for r in after}, key=["video", "oval", "s_bend", "chicane", "holdout"].index)
    tl = [(t, {t}) for t in tracks] + [("**all**", None)]
    for ctrl in ("pd", "pp"):
        if any(r["controller"] == ctrl for r in after):
            print(f"\n**{ctrl.upper()}**\n")
            print(table(before, after, ctrl, tl))


if __name__ == "__main__":
    main()
