"""Hold-out report for tuned controller configs (S9).

    python -m app.training.holdout_report --out races/sim_s9_tuning \
        --config pd_default=pd: --config pd_t1=pd:data/tune/pd_t1.yaml ... [--seeds 20] [--workers 7]

Each `--config name=controller:path` (path empty = defaults; YAML may be a combined
`pd:` / `pp:` / `selector:` / `sanity:` file like tuned.yaml) is scored on
1. the hold-out track with hold-out car seeds 100.. (never used by tune.py), randomised car
   and noise, each car with its own latency, in bypass AND full render: p10 distance to
   the first exit (the objective), exits, mean distance, laps, and the bypass-vs-full gap;
2. the Gate 2b condition: nominal car, 100 ms latency, full render, all 5 tracks, seed 0:
   exits, distance and laps (a tuned config must keep 0 exits).
Writes `<out>/report.md` and `<out>/report.json`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from app.control.pd_image import PDImageConfig
from app.control.pure_pursuit import PurePursuitConfig
from app.control.selector import SelectorConfig
from app.sim import track_gen
from app.training.benchmark import run_benchmark
from app.vision.bev import SanityConfig

HOLDOUT_SEED0 = 100


def parse_config(s: str):
    name, rest = s.split("=", 1)
    ctrl, _, path = rest.partition(":")
    pd = PDImageConfig.from_yaml(path) if path else PDImageConfig()
    pp = PurePursuitConfig.from_yaml(path) if path and ctrl == "pp" else None
    extra = {"sel_cfg": SelectorConfig.from_yaml(path, ctrl), "san_cfg": SanityConfig.from_yaml(path)} if path else {}
    return name, ctrl, pd, pp, path, extra


def _summ(rs) -> dict:
    d = [r.distance_to_first_exit_m for r in rs]
    return {"p10": round(float(np.percentile(d, 10)), 2), "exits": int(sum(r.exits for r in rs)),
            "clean": f"{sum(r.exits == 0 for r in rs)}/{len(rs)}",
            "dist": round(float(np.mean([r.distance_total_m for r in rs])), 1),
            "laps": int(sum(r.laps for r in rs)),
            "pp_share": round(float(np.mean([r.pp_share for r in rs])), 2)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Hold-out report (bypass + full render)")
    ap.add_argument("--config", action="append", required=True, help="name=pd|pp:[yaml]")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("races/sim_s9_tuning"))
    ap.add_argument("--no-gate", action="store_true", help="skip the nominal-car 5-track sweep")
    a = ap.parse_args(argv)
    seeds = list(range(HOLDOUT_SEED0, HOLDOUT_SEED0 + a.seeds))
    rep = {}
    t0 = time.perf_counter()
    for spec in a.config:
        name, ctrl, pd, pp, path, extra = parse_config(spec)
        res, agg = run_benchmark(["holdout"], seeds, pd, modes=("bypass", "full"), controller=ctrl, pp_cfg=pp,
                                 workers=a.workers, **extra)
        row = {"controller": ctrl, "config": path or "defaults",
               "holdout_bypass": _summ([r for r in res if r.sim_mode == "bypass"]),
               "holdout_full": _summ([r for r in res if r.sim_mode == "full"]),
               "gap": agg["bypass_vs_full_gap"]}
        if not a.no_gate:
            g, _ = run_benchmark(list(track_gen.ALL), [0], pd, modes=("full",), controller=ctrl, pp_cfg=pp,
                                 randomize=False, latency_s=0.1, workers=a.workers, **extra)
            row["gate_full"] = _summ(g)
            row["gate_per_track"] = {r.track_id: [r.exits, round(r.distance_total_m, 1), r.laps] for r in g}
        rep[name] = row
        print(name, json.dumps(row), f"({time.perf_counter() - t0:.0f} s)", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    lines = [f"# Hold-out report ({a.out.name})", "",
             f"Hold-out track, car seeds {seeds[0]}-{seeds[-1]} (never seen by tune.py), randomised car + noise, "
             "60 s runs. p10 = 10th percentile of distance to the first exit (m). Gap = (p10 full - p10 bypass) / "
             "p10 bypass. Gate = nominal car, 100 ms latency, full render, 5 tracks, seed 0.", "",
             "| config | ctrl | bypass p10 | bypass exits | full p10 | full exits | full clean | full dist | gap |"
             " gate exits | gate dist | gate laps |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in rep.items():
        hb, hf, g = r["holdout_bypass"], r["holdout_full"], r.get("gate_full", {})
        lines.append(f"| {n} | {r['controller']} | {hb['p10']} | {hb['exits']} | {hf['p10']} | {hf['exits']} | "
                     f"{hf['clean']} | {hf['dist']} | {r['gap']} | {g.get('exits', '-')} | {g.get('dist', '-')} | "
                     f"{g.get('laps', '-')} |")
    (a.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
