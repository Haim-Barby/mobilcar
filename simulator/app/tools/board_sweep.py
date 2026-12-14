"""Home-board sweep (S14r): per pass of the S + the corner after it (x_home s 1.05 -> 2.55), the largest
distance any wheel goes past the OUTER line (cm; the target is <= 1.5). Full render, --car real_board,
restart mode with a 15 cm shoulder (only a lost car restarts).

    python -m app.tools.board_sweep candidates.json --seeds 10 [--base app/control/config/<drive>.yaml]

candidates.json = {"name": {"pd": {...PDImageConfig overrides}, "edge": {...EdgeTrackConfig overrides}}, ...};
{} = the base config itself. Prints per candidate: passes, share <= 1.5 cm, median / p25, median per spot,
lost cars, mean speed. Ranking only: check every candidate on the micro tracks too (S14s gate)."""
import argparse
import sys, json, numpy as np
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from app.sim import track_gen
from app.training import benchmark as B
from app.control.pd_image import PDImageConfig
from app.vision.edge_track import EdgeTrackConfig
BASE = 'app/control/config/tuned_real_comp_crawl_s14q5.yaml'
A, Z, LOOK = 1.05, 2.55, 15

def run(args):
    name, over, seed, base = args
    pd = replace(PDImageConfig.from_yaml(base), **over.get('pd', {}))
    ed = replace(EdgeTrackConfig.from_yaml(base), **over.get('edge', {}))
    st = {'in': False, 'mx': -1.0, 'passes': [], 'sec': {}}
    def on_step(sim, frame, r):
        ref = sim.ref; tr = ref.track
        j, s, _ = tr.project(ref.veh.point(ref.mid), ref.hint)
        if A <= s < A + 0.08 and not st['in']: st['in'], st['mx'] = True, -1.0
        if st['in']:
            if not (A - 0.02 <= s < Z + 0.3):          # restarted / jumped
                st['in'] = False; return
            k = tr.kappa[(j + np.arange(-LOOK, LOOK + 1)) % tr.n]; k0 = k[np.argmax(abs(k))]
            side = np.sign(k0) if abs(k0) * 0.5 > 1 else 0.0
            lats, W = tr.lateral_many(ref.veh.wheels(), j, with_width=True)
            past = float(((np.abs(lats) if side == 0 else side * lats) - W).max())
            st['mx'] = max(st['mx'], past)
            sp = track_gen.spot_name('x_home', s); st['sec'][sp] = max(st['sec'].get(sp, -1), past)
            if s >= Z:
                st['passes'].append((st['mx'], dict(st['sec']))); st['in'] = False; st['sec'] = {}
    spec = B.RunSpec(pd, duration_s=60, car='real_board', edge_cfg=ed, restart=True, shoulder_m=0.15)
    res = B.run_full('x_home', seed, spec, on_step=on_step)
    return name, st['passes'], res.exits, res.mean_speed_mps

def report(out, names):
    for n in names:
        P = [p for nn, ps, _, _ in out if nn == n for p in ps]
        if not P: print(f'{n:<34} no passes'); continue
        m = 100 * np.array([p[0] for p in P])
        worst = {}
        for _, sec in P:
            for k, v in sec.items(): worst.setdefault(k, []).append(v)
        ws = ' '.join(f'{k.split()[-1][:6]}:{100*np.median(v):+.1f}' for k, v in worst.items() if k in ('right U', 'S right U', 'S exit', 'corner after S'))
        v = np.mean([vv for nn, _, _, vv in out if nn == n])
        print(f'{n:<34} passes {len(m):>3}  <=1.5cm {np.sum(m <= 1.5):>3} ({100*np.mean(m <= 1.5):3.0f}%)  median {np.median(m):+.1f}  p25 {np.percentile(m,25):+.1f}  | {ws} | lost {sum(e for nn,_,e,_ in out if nn == n)} v {v:.3f}')
    sys.stdout.flush()

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("candidates")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    cands = json.loads(open(a.candidates, encoding="utf-8").read())
    with ProcessPoolExecutor(a.workers, initializer=B._worker_init) as ex:
        out = list(ex.map(run, [(n, o, s, a.base) for n, o in cands.items() for s in range(a.seeds)]))
    report(out, list(cands))


if __name__ == '__main__':
    main()
