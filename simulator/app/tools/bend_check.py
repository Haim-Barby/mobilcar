"""Steering radius vs. tight bends, without perception (S14).

    python -m app.tools.bend_check [--tracks m_tight m_uturn m_hairpin m_oval] [--speeds 25 40 58 80 100]
        [--latencies 0 0.18 0.22] [--offsets 0 0.01] [--seeds 4] [--car real] [--duration 30]

An oracle driver (true pose, known track, no detector, no noise) runs Pure Pursuit on the centre
line, optionally shifted `offset` m to the OUTSIDE of each bend (sign of the local curvature), at a
constant speed %, through the car model's latency FIFO. With latency it predicts its pose by
replaying the commands still in flight (the best a latency compensator can do with a perfect
model). So the table is an upper bound: if the oracle leaves the road, no controller on this car
can follow that bend at that speed; the gap to the real controllers is perception + tuning.

`--line oio` (S14w): instead of a constant offset the oracle follows an out-in-out line: the
minimum-curvature lateral offset (bounded least squares on the second differences of the path),
allowed only within `--window` m of samples whose radius < R_min (0 everywhere else) and bounded
by min(`--max-off`, local lane width - half the wheel track - `--margin`). That bounds what a wide
entry can gain with perfect knowledge of the track.

Columns: exits in `duration` s per run (mean over seeds = randomised cars from the profile's
ranges), share of runs with no exit, worst |CTE| (m), and the car's R_min range.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np

from app.sim import track_gen
from app.sim.referee import Referee
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path

SUBSTEP_S = 0.01
FRAME_S = 0.04


def _predict(veh: Vehicle) -> tuple[float, float, float]:
    """Pose when a command sent now lands: integrate the in-flight commands (perfect model)."""
    p = veh.p
    x, y, psi, v, delta, t = veh.x, veh.y, veh.psi, veh.v, veh.delta, veh.t
    target, v_t = veh._target
    q = list(veh._queue)
    t_end = t + p.latency_s
    while t < t_end - 1e-9:
        dt = min(SUBSTEP_S, t_end - t)
        while q and q[0][0] <= t + dt:
            _, w, s = q.pop(0)
            target, v_t = p.steer_rad(w), p.speed_mps(s)
        rate = math.radians(p.steer_rate_dps) * dt
        delta += min(max(target - delta, -rate), rate)
        v = v + min((v_t - v) * dt / max(p.tau_v_s, dt), p.a_max * dt) if v_t > v else max(v_t, v - p.a_coast * dt)
        psi -= v * math.tan(delta) / p.wheelbase_m * dt
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
        t += dt
    return x, y, psi


def wheel_for(p: CarParams, delta: float) -> float:
    """Inverse of CarParams.steer_rad (deadzone + bias), clipped to 0..100."""
    d = math.degrees(delta) - p.steer_bias_deg
    mag = min(abs(d) / p.max_steer_deg, 1.0)
    if mag == 0.0:
        return 50.0
    return 50.0 + math.copysign(p.steer_deadzone + mag * (50.0 - p.steer_deadzone), d)


HALF_TRACK_M = 0.0135     # half the micro car's wheel track (0.027 m)


def _box_lsq(Q: np.ndarray, q: np.ndarray, lo: np.ndarray, hi: np.ndarray, x: np.ndarray, iters: int) -> np.ndarray:
    """min 0.5 x'Qx + q'x on lo <= x <= hi (active set: solve on the free set, clamp violators,
    release clamped ones whose gradient points inside)."""
    x = np.clip(x.copy(), lo, hi)
    fixed = np.zeros(len(x), bool)
    for _ in range(iters):
        f = ~fixed
        if f.any():
            rhs = -q[f] - Q[np.ix_(f, fixed)] @ x[fixed]
            x[f] = np.linalg.solve(Q[np.ix_(f, f)] + 1e-12 * np.eye(f.sum()), rhs)
        viol = f & ((x < lo - 1e-12) | (x > hi + 1e-12))
        if viol.any():
            x = np.clip(x, lo, hi)
            fixed |= viol
            continue
        g = Q @ x + q
        rel = fixed & (((x >= hi - 1e-12) & (g > 1e-12)) | ((x <= lo + 1e-12) & (g < -1e-12)))
        if not rel.any():
            break
        fixed &= ~rel
    return x


def oio_offsets(tr: track_gen.Track, r_min: float, max_off: float = 0.02, margin: float = 0.01,
                window_m: float = 0.25, iters: int = 200,
                reweight: int = 12, power: float = 4.0, floor: float = 0.1) -> np.ndarray:
    """Out-in-out line (S14w): lateral offset per sample (m, + = right) that minimises the summed
    squared curvature of the path c + o * right (Gauss-Newton, box-bounded least squares on the free
    samples, numpy only), with |o| <= bound, bound = 0 unless a sample within `window_m` has
    radius < r_min; reweighted (IRLS, |kappa|^power) so the PEAK curvature comes down."""
    n = tr.n
    tight = np.abs(tr.kappa) > 1.0 / r_min
    if not tight.any():
        return np.zeros(n)
    w = int(window_m / track_gen.DS)
    near = np.zeros(n, bool)
    for i in np.flatnonzero(tight):
        near[(i + np.arange(-w, w + 1)) % n] = True
    bound = np.where(near, np.clip(np.minimum(max_off, tr.w_s - HALF_TRACK_M - margin), 0.0, None), 0.0)
    idx = np.flatnonzero(bound > 0)                      # only these samples may move
    c, r = tr.xy, tr.right
    k = np.arange(n)
    D2 = np.zeros((n, n))                                # second difference on the loop
    D2[k, (k - 1) % n], D2[k, k], D2[k, (k + 1) % n] = 1.0, -2.0, 1.0
    rows = np.flatnonzero(np.abs(D2[:, idx]).sum(1) > 0)  # residuals that depend on a free sample
    Dx, Dy = D2[np.ix_(rows, idx)] * r[idx, 0], D2[np.ix_(rows, idx)] * r[idx, 1]
    cx, cy = D2[rows] @ c[:, 0], D2[rows] @ c[:, 1]
    lo, hi = -bound[idx], bound[idx]
    x = np.zeros(len(idx))
    peak = np.ones(len(rows))
    for _ in range(reweight):
        # Gauss-Newton on the path curvature at each sample: kappa_i = n_i . d2_i / spacing_i^2 with the
        # normal n_i and spacing taken from the current line (linear in o); only the normal part of d2
        # counts, so spacing changes along the line are not penalised and the inside is not favoured
        o = np.zeros(n)
        o[idx] = x
        pth = c + o[:, None] * r
        d1 = (pth[(rows + 1) % n] - pth[(rows - 1) % n]) / 2.0
        sp2 = np.maximum(np.sum(d1 * d1, 1), 1e-12)
        nx, ny = -d1[:, 1] / np.sqrt(sp2), d1[:, 0] / np.sqrt(sp2)
        sc = np.sqrt(peak) / sp2
        A = (nx[:, None] * Dx + ny[:, None] * Dy) * sc[:, None]
        b0 = (nx * cx + ny * cy) * sc
        x = _box_lsq(A.T @ A, A.T @ b0, lo, hi, x, iters)
        kap = np.abs((A @ x + b0) / np.sqrt(peak))
        # IRLS towards the smallest PEAK curvature (L2 alone trades peaks for area), damped
        peak = np.sqrt(peak * np.maximum(kap / max(kap.max(), 1e-12), floor) ** (power - 2))
    o = np.zeros(n)
    o[idx] = x
    return o


def run(track_id: str, car: CarParams, speed: float, offset: float, duration: float, compensate: bool = True,
        line: np.ndarray | None = None, lane_vary: tuple | None = None, vary_seed: int = 0) -> dict:
    """`line`: per-sample lateral offset (m, + = right) to follow instead of `offset` (oio)."""
    tr = track_gen.get_track(track_id, car.lane_w_m, lane_vary=lane_vary, vary_seed=vary_seed)
    tr.obstacles = ()
    x, y, psi = tr.pose_at(0.0)
    veh = Vehicle(car, x, y, psi)
    ref = Referee(tr, veh)
    t, hint = 0.0, ref.hint
    max_cte = 0.0
    while t < duration:
        px, py, ppsi = _predict(veh) if (compensate and car.latency_s > 0) else (veh.x, veh.y, veh.psi)
        hint, s, _ = tr.project(np.array([px, py]), hint, window=80)
        ld = max(0.06, 0.5 * car.r_min_m)
        i = (hint + int(ld / track_gen.DS)) % tr.n
        # outside of the bend at the goal: kappa > 0 (left) -> outside is right (+)
        k_loc = tr.kappa[(hint + np.arange(0, int(2 * ld / track_gen.DS))) % tr.n]
        k_sign = float(np.sign(k_loc[np.argmax(np.abs(k_loc))]))
        goal = tr.xy[i] + (line[i] if line is not None else offset * k_sign) * tr.right[i]
        dx, dy = goal[0] - px, goal[1] - py
        c, sn = math.cos(ppsi), math.sin(ppsi)
        fwd, right = dx * c + dy * sn, dx * sn - dy * c
        gamma = 2.0 * right / max(fwd * fwd + right * right, 1e-6)
        veh.command(t, wheel_for(car, math.atan(car.wheelbase_m * gamma)), speed)
        t_next = min(t + FRAME_S, duration)
        moved = 0.0
        while veh.t < t_next - 1e-9:
            dt = min(SUBSTEP_S, t_next - veh.t)
            veh.step(dt)
            moved += abs(veh.v) * dt
        ref.update(moved)
        max_cte = max(max_cte, abs(ref.cte))
        t = t_next
    return {"exits": ref.exits, "dist": ref.odo, "max_cte": max_cte}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tracks", nargs="+", default=["m_tight", "m_uturn", "m_hairpin", "m_oval"])
    ap.add_argument("--speeds", nargs="+", type=float, default=[25, 40, 58, 80, 100])
    ap.add_argument("--latencies", nargs="+", type=float, default=[0.0, 0.18, 0.22])
    ap.add_argument("--offsets", nargs="+", type=float, default=[0.0, 0.01])
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--car", default="real")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--no-comp", action="store_true", help="no pose prediction (raw latency)")
    ap.add_argument("--line", choices=("offset", "oio"), default="offset", help="oio: out-in-out line (S14w)")
    ap.add_argument("--max-off", type=float, default=0.02, help="oio: max offset (m)")
    ap.add_argument("--margin", type=float, default=0.01, help="oio: wheel-to-edge margin (m)")
    ap.add_argument("--window", type=float, default=0.25, help="oio: m around a sub-R_min sample")
    ap.add_argument("--hard", action="store_true", help="lane width varying along the track (real_hard, S14e; "
                    "x_friend: its traced widths)")
    a = ap.parse_args(argv)
    cars = [CarParams.from_yaml(car_yaml_path(a.car), rng=np.random.default_rng(s)) for s in range(a.seeds)]
    rmins = [c.r_min_m for c in cars]
    vary = None
    if a.hard:
        from app.sim.noise_model import REAL_HARD_PATH, NoiseModel
        vary = NoiseModel.load(REAL_HARD_PATH).lane_vary()
    print(f"car {a.car}: R_min {min(rmins):.3f}-{max(rmins):.3f} m over {a.seeds} draws; "
          f"tightest bends: " + ", ".join(f"{t} {1 / np.abs(track_gen.get_track(t, 0.05).kappa).max():.3f}" for t in a.tracks))
    print(f"{'track':<10}{'lat':>6}{'off':>6}{'speed':>7}{'v m/s':>7}{'exits':>7}{'clean':>7}{'maxcte':>8}")
    for tid in a.tracks:
        for lat in a.latencies:
            for off in a.offsets:
                for sp in a.speeds:
                    rs = []
                    for si, c in enumerate(cars):
                        ln = None
                        if a.line == "oio":
                            tr = track_gen.get_track(tid, c.lane_w_m, lane_vary=vary, vary_seed=si)
                            ln = oio_offsets(tr, CarParams.from_yaml(car_yaml_path(a.car)).r_min_m,
                                             off or a.max_off, a.margin, a.window)
                        rs.append(run(tid, replace(c, latency_s=lat), sp, off, a.duration, not a.no_comp, ln, vary, si))
                    print(f"{tid:<10}{lat:>6.2f}{off:>6.3f}{sp:>7.0f}{cars[0].speed_mps(sp):>7.2f}"
                          f"{np.mean([r['exits'] for r in rs]):>7.1f}{sum(r['exits'] == 0 for r in rs):>4d}/{len(rs):<2d}"
                          f"{max(r['max_cte'] for r in rs):>8.3f}", flush=True)


if __name__ == "__main__":
    main()
