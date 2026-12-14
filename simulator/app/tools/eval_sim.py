"""Perception + handoff evaluation in the full-render sim against exact ground truth (S8b).

    python -m app.tools.eval_sim [--tracks video oval s_bend chicane holdout] [--seeds 0]
        [--controller pd|pp|both] [--duration 60] [--workers 4] [--dump 6] [--out races/eval_sim/<label>]
        [--det key=value ...] [--filt key=value ...]     (DetectorConfig / FilterConfig overrides)
        [--config app/control/config/tuned.yaml]          (pd / pp / selector / sanity sections; S9, S9b)
        [--sel key=value ...] [--san key=value ...]       (SelectorConfig / SanityConfig overrides, S9b)

Each run is exactly a `benchmark --mode full --no-randomize --latency 0.1` run (same car, same
seed, same frames; the Gate 2b condition). After every pipeline step the TRUE left edge, centre
and right edge are projected into the frame through the renderer's own camera for that frame
(pitch jitter included), and compared with what the pipeline saw:

- `wrong_det`: the detector's raw centre polynomial is > 0.5 lane widths from the true centre
  at the near or mid row (it followed another line); `wrong_filt`: the same for the filtered
  state the controllers drive on;
- `mislabel`: a detected line (left edge / centre / right edge) whose points are mostly nearer
  to a different true line, e.g. an outer edge labelled as the inner one (S8 chicane s2 exit);
- `sanity`: BEV sanity check result (computed for stats under PD too), fail rate over the
  frames where it could be tested;
- frame class from true track curvature: `bend` (|kappa| at the camera > 0.4 /m), `entry`
  (straight under the camera, a bend within the camera's view), `straight`;
- handoffs (PP <-> PD switches) per minute, and per switch the largest wheel step within
  0.3 s after it (median / p90 / max).

Writes per run `<track>_s<seed>_<ctrl>.json` + `.csv` (per frame) and `summary.json`; with
`--dump N`, up to N annotated PNGs per run of wrong / mislabelled frames and the second before
each exit (truth green, detected labels blue / yellow / red, runs by type).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from app.training.benchmark import RunSpec, _worker_init, run_full
from app.vision.bev import BevProjector
from app.vision.lane_detector import DetectorConfig

K_BEND = 0.4          # 1/m: the fixed tracks' arcs are 0.83-1.1, straights 0
WRONG = 0.5           # lane widths from the true centre
JUMP_WIN = 0.3        # s after a switch
CLASSES = ("straight", "entry", "bend")
OUT_DEFAULT = Path("races") / "eval_sim"


def true_lines(sim, rows: np.ndarray) -> np.ndarray:
    """(3, len(rows)) true image x of left edge, centre, right edge at `rows` (proc px) in the
    frame just rendered (may lie outside the image); NaN where the line does not reach that row."""
    tr, veh, cam = sim.track, sim.veh, sim.renderer.cam
    p = veh.point(sim.car.cam_forward_m)
    j, _, _ = tr.project(p, sim.ref.hint, window=80)
    idx = (j + np.arange(-20, 400, 2)) % tr.n
    out = np.full((3, len(rows)), np.nan)
    for k, line in enumerate((tr.left_edge, tr.xy, tr.right_edge)):
        rel = line[idx] - p
        X, Z = rel @ veh.right, rel @ veh.fwd
        i0 = int(np.argmax(Z > 0.05))
        if Z[i0] <= 0.05:
            continue
        X, Z = X[i0:], Z[i0:]
        x, y = cam.to_image(X, Z)
        dec = np.flatnonzero(np.diff(y) >= 0)          # keep the part that moves up the image
        n = int(dec[0]) + 1 if len(dec) else len(y)
        if n < 2:
            continue
        # not clipped to the image: on tight bends the centre leaves the frame at the near rows,
        # and those are the frames that matter
        out[k] = np.interp(rows, y[:n][::-1], x[:n][::-1], left=np.nan, right=np.nan)
    return out


def frame_class(sim, z_far_m: float) -> str:
    tr = sim.track
    j, _, _ = tr.project(sim.veh.point(sim.car.cam_forward_m), sim.ref.hint, window=80)
    if abs(tr.kappa[j]) > K_BEND:
        return "bend"
    ahead = tr.kappa[(j + np.arange(0, int(z_far_m / 0.01))) % tr.n]
    return "entry" if np.abs(ahead).max() > K_BEND else "straight"


class Probe:
    """`on_step` hook: per-frame truth comparison and handoff bookkeeping."""

    def __init__(self, dc: DetectorConfig, dump: int, san_cfg=None):
        self.dc = dc
        self.rows3 = np.array([dc.near_row, dc.mid_row], float)
        self.bev = BevProjector(dc, sanity=san_cfg)   # PD runs: the same limits as PP would use
        self.dump = dump
        self.recs: list[dict] = []
        self.ring: list[tuple] = []          # last frames (for the second before an exit)
        self.exit_frames: list[tuple] = []
        self.flagged: list[tuple] = []       # wrong / mislabelled frames, >= 0.5 s apart, capped
        self._t_flag = -1e9
        self._exits = 0
        self._z_far: float | None = None

    def __call__(self, sim, frame, r) -> None:
        dc = self.dc
        if self._z_far is None:
            self._z_far = float(sim.renderer.cam0.z_of_row(dc.scan_top * dc.proc_h))
        det = r.det
        rows = np.concatenate([self.rows3, det.rows.astype(float)])
        T = true_lines(sim, rows)
        tc, tw = T[1, :2], 0.5 * (T[2, :2] - T[0, :2])
        tw = np.where(np.isnan(tw), dc.width_at(self.rows3), tw)
        rec = {"i": len(self.recs), "t": round(sim.t, 3), "cls": frame_class(sim, self._z_far)}

        def err(state):
            if state is None or np.isnan(tc).all():
                return np.nan
            e = np.abs(np.polyval(state.center_poly, self.rows3) - tc) / tw
            return float(np.nanmax(e))

        rec["err_det"], rec["err_filt"] = err(det.state), err(r.state)
        rec["wrong_det"] = int(rec["err_det"] > WRONG) if not np.isnan(rec["err_det"]) else -1
        rec["wrong_filt"] = int(rec["err_filt"] > WRONG) if not np.isnan(rec["err_filt"]) else -1
        # labels: each detected line's points vs the true lines at their scan rows
        Ts = T[:, 2:]
        row_of = {int(y): i for i, y in enumerate(det.rows)}
        bad = []
        for o, pts in enumerate(det.line_pts):
            if len(pts) == 0:
                continue
            ii = np.array([row_of[int(y)] for y in pts[:, 0]])
            d = np.abs(Ts[:, ii] - pts[:, 1][None, :])                   # (3, n)
            d = np.where(np.isnan(d), np.inf, d)
            nearest = d.argmin(0)
            w = dc.width_at(pts[:, 0])
            wrong = (nearest != o) & (d[o] > 0.3 * w)
            if wrong.sum() * 2 > len(pts):
                bad.append(f"{'LCR'[o]}>{'LCR'[int(np.bincount(nearest[wrong]).argmax())]}")
        rec["mislabel"] = ";".join(bad)
        rec["labels"] = "".join("LCR"[o] for o in range(3) if len(det.line_pts[o]))
        san = r.sanity if r.sanity is not None else self.bev.sanity_check(det)
        rec["sanity"] = -1 if san.ok is None else int(san.ok)
        rec["s_angle"], rec["s_wchange"], rec["s_werr"] = round(san.angle, 4), round(san.width_change, 4), round(san.width_err, 4)
        rec["s_kappa"] = round(san.kappa, 4)
        rec["active"], rec["wheel"], rec["speed"] = r.active, round(r.cmd.wheel, 2), round(r.cmd.speed, 2)
        rec["cte"], rec["ms_det"] = round(sim.ref.cte, 4), round(r.ms["det"], 2)
        exited = sim.ref.exits > self._exits
        self._exits = sim.ref.exits
        rec["exit"] = int(exited)
        self.recs.append(rec)
        if self.dump:
            item = (rec["i"], frame.copy(), det, T, rec)
            self.ring = (self.ring + [item])[-25:]
            if exited:
                self.exit_frames += self.ring[::3]
            if (rec["wrong_det"] == 1 or bad) and sim.t - self._t_flag >= 0.5 and len(self.flagged) < 4 * self.dump:
                self.flagged.append(item)
                self._t_flag = sim.t


# ---------- summary ----------
def _rate(a: np.ndarray) -> float | None:
    a = a[a >= 0]
    return round(float(a.mean()), 4) if len(a) else None


def summarise(recs: list[dict], duration_s: float) -> dict:
    cls = np.array([r["cls"] for r in recs])
    out = {"frames": len(recs), "class_frames": {c: int((cls == c).sum()) for c in CLASSES}}
    for key in ("wrong_det", "wrong_filt", "sanity_fail", "mislabel"):
        out[key] = {}
        for c in CLASSES + ("all",):
            m = np.ones(len(recs), bool) if c == "all" else cls == c
            sub = [r for r, k in zip(recs, m) if k]
            if key == "sanity_fail":
                a = np.array([1 - r["sanity"] if r["sanity"] >= 0 else -1 for r in sub])
            elif key == "mislabel":
                a = np.array([int(bool(r["mislabel"])) for r in sub])
            else:
                a = np.array([r[key] for r in sub])
            out[key][c] = _rate(a)
    act = [r["active"] for r in recs]
    sw = [i for i in range(1, len(act)) if act[i] != act[i - 1]]
    t = np.array([r["t"] for r in recs])
    wheel = np.array([r["wheel"] for r in recs])
    jumps = []
    for i in sw:
        win = np.flatnonzero((t >= t[i]) & (t <= t[i] + JUMP_WIN))
        k = win[win >= 1]
        if len(k):
            jumps.append(float(np.abs(wheel[k] - wheel[k - 1]).max()))
    out["switches"] = len(sw)
    out["switches_per_min"] = round(len(sw) / max(duration_s / 60.0, 1e-9), 2)
    out["switch_jump_pct"] = ({"med": round(float(np.median(jumps)), 1), "p90": round(float(np.percentile(jumps, 90)), 1),
                               "max": round(float(np.max(jumps)), 1)} if jumps else None)
    step = np.abs(np.diff(wheel))
    out["wheel_step_p99"] = round(float(np.percentile(step, 99)), 1) if len(step) else 0.0
    out["pp_share"] = round(float(np.mean([a == "pp" for a in act])), 3)
    out["ms_det_p50"] = round(float(np.median([r["ms_det"] for r in recs])), 2)
    return out


# ---------- dumps ----------
TYPE_COL = {0: (255, 120, 0), 1: (0, 0, 255), 2: (0, 255, 255), 3: (160, 160, 160), 4: (255, 0, 255)}
LABEL_COL = ((255, 120, 0), (0, 255, 255), (0, 0, 255))


def annotate(frame: np.ndarray, det, T: np.ndarray, rec: dict, dc: DetectorConfig) -> np.ndarray:
    img = cv2.resize(frame, (frame.shape[1] * 2, frame.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    s = 2
    rows = det.rows
    for k in range(3):
        for y, x in zip(rows, T[k, 2:]):
            if not np.isnan(x):
                cv2.circle(img, (int(x * s), int(y * s)), 3, (0, 200, 0), -1)
    for y, runs in zip(rows, det.runs):
        for x, w, ty in runs:
            cv2.line(img, (int((x - w / 2) * s), int(y * s) + 6), (int((x + w / 2) * s), int(y * s) + 6),
                     TYPE_COL[int(ty)], 2)
            cv2.putText(img, "LRIUC"[int(ty)], (int(x * s) - 4, int(y * s) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        TYPE_COL[int(ty)], 1)
    for o, pts in enumerate(det.line_pts):
        for y, x in pts:
            cv2.circle(img, (int(x * s), int(y * s)), 6, LABEL_COL[o], 2)
    if det.state is not None:
        ys = np.linspace(dc.scan_top * dc.proc_h, dc.proc_h - 1, 30)
        pts = np.column_stack([np.polyval(det.state.center_poly, ys) * s, ys * s]).astype(np.int32)
        cv2.polylines(img, [pts], False, (255, 255, 255), 1)
    txt = (f"#{rec['i']} t={rec['t']} {rec['cls']} err_det={rec['err_det']:.2f} err_filt={rec['err_filt']:.2f} "
           f"mis={rec['mislabel'] or '-'} san={rec['sanity']} {rec['active']} cte={rec['cte']}")
    cv2.putText(img, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(img, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def _write_dumps(probe: Probe, out: Path, name: str, dc: DetectorConfig) -> None:
    fl = probe.flagged
    sel = probe.exit_frames + (fl[:: max(1, len(fl) // probe.dump)][: probe.dump] if fl else [])
    if not sel:
        return
    d = out / "dumps" / name
    d.mkdir(parents=True, exist_ok=True)
    for i, frame, det, T, rec in sel:
        cv2.imwrite(str(d / f"f{i:05d}{'_exit' if rec in [x[4] for x in probe.exit_frames] else ''}.png"),
                    annotate(frame, det, T, rec, dc))


# ---------- runs ----------
def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        out[k] = float(v) if "." in v or "e" in v.lower() else int(v)
    return out


def eval_run(track_id: str, seed: int, controller: str, duration_s: float, out: Path, dump: int,
             det_over: dict | None = None, filt_over: dict | None = None, config: Path | None = None,
             sel_over: dict | None = None, san_over: dict | None = None) -> dict:
    from dataclasses import replace

    from app.control.pd_image import PDImageConfig
    from app.control.pure_pursuit import PurePursuitConfig
    from app.control.selector import SelectorConfig
    from app.vision.bev import SanityConfig

    from app.vision import lane_filter
    dc = replace(DetectorConfig.from_yaml(), **(det_over or {}))
    if filt_over:            # the pipeline builds its filter with FilterConfig(): patch the defaults (worker process)
        base = lane_filter.FilterConfig
        lane_filter.FilterConfig = lambda **kw: base(**{**filt_over, **kw})  # noqa: E731
    cfgs = {"pd_cfg": PDImageConfig.from_yaml(config), "pp_cfg": PurePursuitConfig.from_yaml(config)} if config else {}
    sel = SelectorConfig.from_yaml(config, controller) if config else SelectorConfig(mode=controller)
    san = SanityConfig.from_yaml(config) if config else SanityConfig()
    cfgs.update(sel_cfg=replace(sel, **(sel_over or {})), san_cfg=replace(san, **(san_over or {})))
    probe = Probe(dc, dump, cfgs["san_cfg"])
    spec = RunSpec(controller=controller, duration_s=duration_s, randomize=False, noise=True, latency_s=0.1, **cfgs)
    res = run_full(track_id, seed, spec, dc, on_step=probe)
    name = f"{track_id}_s{seed}_{controller}"
    summ = summarise(probe.recs, res.duration_s)
    summ.update(track=track_id, seed=seed, controller=controller, exits=res.exits,
                distance_total_m=res.distance_total_m, distance_to_first_exit_m=res.distance_to_first_exit_m,
                first_exit_t=res.first_exit_t, mean_abs_cte=res.mean_abs_cte, max_abs_cte=res.max_abs_cte)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(probe.recs[0]))
        w.writeheader()
        for r in probe.recs:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    if dump:
        _write_dumps(probe, out, name, dc)
    return summ


def _job(a):
    return eval_run(*a)


def _pct(v):
    return "  -  " if v is None else f"{100 * v:5.1f}"


def table(rows: list[dict]) -> str:
    h = (f"{'run':<20}{'exits':>6}{'dist m':>8}  {'wrongDet st/en/bd':>18}  {'wrongFilt st/en/bd':>18}  "
         f"{'mislabel':>8}  {'sanFail st/en/bd':>18}  {'sw/min':>6}  {'jump med/p90/max':>16}  {'pp%':>5}")
    lines = [h, "-" * len(h)]
    for s in rows:
        wd, wf, sf = s["wrong_det"], s["wrong_filt"], s["sanity_fail"]
        j = s["switch_jump_pct"]
        js = f"{j['med']:.0f}/{j['p90']:.0f}/{j['max']:.0f}" if j else "-"
        lines.append(
            f"{s['track'] + '_s' + str(s['seed']) + '_' + s['controller']:<20}{s['exits']:>6}{s['distance_total_m']:>8.1f}  "
            f"{'/'.join(_pct(wd[c]) for c in CLASSES):>18}  {'/'.join(_pct(wf[c]) for c in CLASSES):>18}  "
            f"{_pct(s['mislabel']['all']):>8}  {'/'.join(_pct(sf[c]) for c in CLASSES):>18}  "
            f"{s['switches_per_min']:>6.1f}  {js:>16}  {100 * s['pp_share']:>5.0f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="+", default=["video", "oval", "s_bend", "chicane", "holdout"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--controller", choices=("pd", "pp", "both"), default="both")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dump", type=int, default=0, help="annotated PNGs per run (0 = none)")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT / "latest")
    ap.add_argument("--det", nargs="*", help="DetectorConfig overrides key=value")
    ap.add_argument("--filt", nargs="*", help="FilterConfig overrides key=value")
    ap.add_argument("--config", type=Path, help="controller YAML with pd/pp/selector/sanity sections (e.g. app/control/config/tuned.yaml)")
    ap.add_argument("--sel", nargs="*", help="SelectorConfig overrides key=value")
    ap.add_argument("--san", nargs="*", help="SanityConfig overrides key=value")
    a = ap.parse_args(argv)
    ctrls = ("pd", "pp") if a.controller == "both" else (a.controller,)
    do, fo = _overrides(a.det), _overrides(a.filt)
    so, sa = _overrides(a.sel), _overrides(a.san)
    jobs = [(t, s, c, a.duration, a.out, a.dump, do, fo, a.config, so, sa) for t in a.tracks for s in a.seeds for c in ctrls]
    wall = time.perf_counter()
    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init) as ex:
            rows = list(ex.map(_job, jobs))
    else:
        rows = [_job(j) for j in jobs]
    keys = ("wrong_det", "wrong_filt", "sanity_fail", "mislabel")
    tot = {"runs": len(rows), "exits": sum(r["exits"] for r in rows),
           "wall_s": round(time.perf_counter() - wall, 1)}
    for c in ctrls:
        sub = [r for r in rows if r["controller"] == c]
        frames = {k: sum(r["class_frames"][k] for r in sub) for k in CLASSES}
        agg = {"exits": sum(r["exits"] for r in sub), "distance_m": round(sum(r["distance_total_m"] for r in sub), 1)}
        for k in keys:   # frame-weighted over runs (rates are over testable frames; close enough for a table)
            agg[k] = {cl: (round(sum((r[k][cl] or 0) * r["class_frames"][cl] for r in sub) / max(frames[cl], 1), 4))
                      for cl in CLASSES}
        agg["switches_per_min"] = round(float(np.mean([r["switches_per_min"] for r in sub])), 2)
        jm = [r["switch_jump_pct"]["max"] for r in sub if r["switch_jump_pct"]]
        agg["switch_jump_max"] = max(jm) if jm else None
        tot[c] = agg
    (a.out / "summary.json").write_text(json.dumps({"total": tot, "runs": rows}, indent=2), encoding="utf-8")
    print(table(rows))
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
