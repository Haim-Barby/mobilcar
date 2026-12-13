"""Bench: several configs x several tracks x seeds in the ASG4 simulator (tools/sim_lap.py), in parallel.

A universal controller must not depend on one track, so every change is judged on all of them:
  pink_b (the pink board, route B), x_home and x_home_rev (the old home board both ways), and the simulator's
  micro tracks m_oval, m_tight, m_uturn, m_hairpin, m_chicane (real-car scale, never tuned on).

usage: .venv/bin/python tools/bench_tracks.py OUT_DIR CONFIG [CONFIG ...] [--tracks ...] [--seeds 0 1 2 3]
           [--seconds 40] [--latency 0.24] [--jobs 6] [--set section.key=value ...]
Prints one table: per config and track, clean laps / laps / exits / stops (LOST: the car stood still) per seed set.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ["pink_b", "x_home", "x_home_rev", "m_oval", "m_tight", "m_uturn", "m_hairpin", "m_chicane"]


def one(cfg: str, track: str, seed: int, a, out: Path) -> dict:
    o = out / f"{Path(cfg).stem}__{track}"
    o.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "tools/sim_lap.py"), "--config", cfg, "--track", track, "--seeds", str(seed),
           "--seconds", str(a.seconds), "--latency", str(a.latency), "--out", str(o), "--label", f"s{seed}"]
    for kv in a.set:
        cmd += ["--set", kv]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            r = json.loads(line)
            r["track"], r["config"] = track, Path(cfg).stem
            return r
    return {"track": track, "config": Path(cfg).stem, "seed": seed, "error": (p.stderr or p.stdout)[-400:]}


def stopped(r: dict, out: Path) -> bool:
    """The car stood still for the last 3 s (LOST stop / stall)."""
    import csv
    f = out / f"{r['config']}__{r['track']}" / f"{r.get('run', '')}.csv"
    if not f.exists():
        return False
    rows = list(csv.DictReader(open(f)))
    if not rows:
        return False
    t_end = float(rows[-1]["t"])
    tail = [float(x["s_m"]) for x in rows if float(x["t"]) >= t_end - 3.0]
    return len(tail) > 2 and max(tail) - min(tail) < 0.01


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--latency", type=float, default=0.24)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, t, s) for c in a.configs for t in a.tracks for s in a.seeds]
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda j: one(*j, a, a.out), jobs))
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"latency {a.latency} s, {a.seconds:.0f} s per run, seeds {a.seeds}")
    print(f"{'config':28s} " + " ".join(f"{t:>12s}" for t in a.tracks) + "   total")
    for c in a.configs:
        stem = Path(c).stem
        cells, tot = [], [0, 0, 0, 0]
        for t in a.tracks:
            rs = [r for r in res if r["config"] == stem and r["track"] == t]
            err = sum("error" in r for r in rs)
            clean = sum(r.get("clean_lap_s") is not None for r in rs)
            laps = sum(r.get("laps", 0) for r in rs)
            exits = sum(r.get("exits", 0) for r in rs)
            stops = sum(stopped(r, a.out) for r in rs if "error" not in r)
            tot = [tot[0] + clean, tot[1] + laps, tot[2] + exits, tot[3] + stops]
            cells.append(f"{clean}/{len(rs)} L{laps} X{exits} S{stops}" + ("!" if err else ""))
        print(f"{stem:28s} " + " ".join(f"{x:>12s}" for x in cells) +
              f"   clean {tot[0]} laps {tot[1]} exits {tot[2]} stops {tot[3]}")
    print("cell = clean first laps / runs, L laps, X exits (car left the lane), S runs that ended standing still")


if __name__ == "__main__":
    main()
