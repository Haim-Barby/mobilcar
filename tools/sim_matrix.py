"""Robustness matrix for tools/sim_lap.py: seeds x delay x speed, in parallel.
usage: tools/sim_matrix.py [--config CFG] [--seconds 60] [--quick] [--set k=v ...] [--out DIR]
A case passes if the car drives the whole time with no exit (and so >= 1 full lap)."""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_lap

def case(args):
    cfg, seed, lat, spd, secs, out, sets, oracle = args
    label = f"L{lat}_V{spd}"
    r = sim_lap.run_one(cfg, seed, secs, lat, spd, 0.0, Path(out), False, label, sets, oracle)
    r.update(latency=lat, speed_scale=spd)
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(sim_lap.ROOT / "config/archive/real_car_lap.json"))
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--quick", action="store_true", help="nominal car only, 4 seeds")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default=str(sim_lap.ROOT / "outputs/sim_matrix"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--latency", type=float, default=None, help="nominal delay (default: the real car's)")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--speed-scale", type=float, default=None, help="nominal speed scale (default: the real car's)")
    ap.add_argument("--oracle", nargs="?", const="full", default="", help="true centre line ('trunc': cut to the detector's length)")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    L = a.latency if a.latency is not None else sim_lap.REAL_LATENCY_S
    V = a.speed_scale if a.speed_scale is not None else sim_lap.REAL_SPEED_SCALE
    cases = [(L, V, s) for s in range(a.seeds)]
    if not a.quick:
        cases += [(lat, spd, s) for lat in (0.45, 0.62) for spd in (0.62, 0.92) for s in (10, 11)]
    jobs = [(a.config, s, lat, spd, a.seconds, a.out, a.set, a.oracle) for lat, spd, s in cases]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(case, jobs))
    ok = 0
    for r in res:
        good = r["exits"] == 0 and r["laps"] >= 1
        ok += good
        fe = r["first_exit"]
        print(f"{'PASS' if good else 'FAIL'} lat {r['latency']:.2f} spd {r['speed_scale']:.2f} seed {r['seed']:2d} "
              f"laps {r['laps']} exits {r['exits']} margin {r['min_wheel_margin_m']:+.3f} "
              f"lap {r['clean_lap_s']} {'' if fe is None else fe}")
    print(f"PASSED {ok}/{len(res)}")
    Path(a.out, "matrix.json").write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
