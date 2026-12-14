"""Perception noise model for the bypass, fitted from a real run's `debug.csv` (S5 format).

    python -m app.sim.noise_model races/gate2a_sample_fpv/debug.csv [more.csv ...]
        -> app/sim/config/noise.yaml

What is fitted (everything is per processed frame, as the real loop sees it):
- frame gaps (VFR) and processing time: quantile tables, sampled by inverse CDF;
- line visibility (left, centre, right): an 8-state Markov chain over the patterns, so
  dropouts come in runs like the video's (held runs of 1-3 frames);
- confidence: quantile table per tier;
- lateral error noise: the residual of `lateral_err` / `e_far` around a 5-frame running
  median gives frame noise (a Gaussian core plus rare outliers); the far row gets an extra
  term, applied as a tilt that grows from the near row to the far row;
- lane width: relative spread around a 15-frame running median (multiplies the error).

The slow bias (the detector's error against hand labels, which debug.csv cannot see)
is set from the S4/S4b ground truth instead: pooled median 1%, p95 6% of lane width.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_PATH = Path(__file__).resolve().parent / "config" / "noise.yaml"
REAL_PATH = Path(__file__).resolve().parent / "config" / "noise_real.yaml"    # S14, `--car real`
REAL_HARD_PATH = Path(__file__).resolve().parent / "config" / "noise_real_hard.yaml"   # S14e, `--car real_hard`
Q = np.linspace(0, 1, 21)       # quantile grid for the sampled tables
PATTERNS = [(bool(i & 4), bool(i & 2), bool(i & 1)) for i in range(8)]   # (left, centre, right)


@dataclass
class NoiseModel:
    gap_ms_q: list[float]             # frame gap quantiles (ms)
    proc_ms_q: list[float]            # processing time quantiles (ms)
    vis_trans: list[list[float]]      # 8x8 Markov chain over PATTERNS (row = from)
    vis_start: list[float]            # stationary-ish start distribution
    conf_q: dict[int, list[float]]    # tier -> confidence quantiles
    sigma_near: float                 # frame noise core sd (lane widths)
    p_outlier: float                  # per-frame probability of an outlier jump
    sigma_outlier: float              # outlier sd (lane widths)
    sigma_far_extra: float            # extra far-row noise sd (lane widths), tilt term
    width_rel_sd: float               # lane-width relative sd
    bias_sd: float = 0.037            # slow bias sd (lane widths), from S4b ground truth p95 6.1%
    bias_tau_s: float = 0.5           # slow bias correlation time
    source: str = ""
    # S14: periodic frame timing of the real stream instead of the gap table (None = table).
    # Live car (S13a / S13c-a): a 30 fps sensor with every 6th frame skipped -> 25 fps as
    # 33, 33, 33, 33, 67 ms, so a 2-gap step every 5 frames; the phase is random per run.
    gap_cycle_ms: list[float] | None = None
    gap_jitter_ms: float = 0.0        # Gaussian jitter on each cycle gap
    gap_lost_p: float = 0.0           # per-frame chance of one more lost frame (+ one sensor period)
    # S14e realism (`--car real_hard`, noise_real_hard.yaml); all off by default, and an off item
    # draws no random numbers, so older profiles replay exactly.
    # detection dropouts in runs (S13d: held stretches of <= 5 frames): per-frame start chance,
    # run length uniform in [min, max] frames; the last state is held (tier 3) meanwhile
    dropout_p: float = 0.0
    dropout_frames: list[int] | None = None
    # lane width varying along the track (S13b: road 9-15 cm): relative sd, clip [lo, hi] m at the
    # micro lane, correlation wavelength m (track_gen.lane_profile); traced tracks use their measured widths
    lane_w_rel_sd: float = 0.0
    lane_w_range_m: list[float] | None = None
    lane_w_wavelength_m: float = 0.6
    # curvature-dependent centre error (S13d board labels): per row, for track curvature |k| above
    # curv_k0 (1/m) the centre estimate is pulled by curv_bias lane widths per 1/m (+ = towards the
    # inside of the bend) plus a slow AR(1) error of curv_sd lane widths per 1/m; capped at curv_max
    curv_k0: float = 0.0
    curv_bias: float = 0.0
    curv_sd: float = 0.0
    curv_max: float = 0.5

    def lane_vary(self) -> tuple | None:
        """`track_gen.get_track(lane_vary=...)` argument, or None when the width is constant."""
        if self.lane_w_rel_sd <= 0:
            return None
        lo, hi = self.lane_w_range_m or (0.045, 0.075)
        return (self.lane_w_rel_sd, lo, hi, self.lane_w_wavelength_m)

    # --- io ------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH) -> "NoiseModel":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        d["conf_q"] = {int(k): v for k, v in d["conf_q"].items()}
        return cls(**d)

    def save(self, path: Path | str = DEFAULT_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        head = "# Generated by `python -m app.sim.noise_model` (S6). Do not edit by hand.\n"
        Path(path).write_text(head + yaml.safe_dump(asdict(self), sort_keys=False, width=120),
                              encoding="utf-8")

    # --- sampling (inverse CDF on the quantile tables) ------------------------------------
    def __post_init__(self):
        self._gap = np.asarray(self.gap_ms_q) / 1e3
        self._proc = np.asarray(self.proc_ms_q) / 1e3
        self._conf = {k: np.asarray(v) for k, v in self.conf_q.items()}

    def sample_gap_s(self, rng: np.random.Generator) -> float:
        return float(np.interp(rng.random(), Q, self._gap))

    def gap_fn(self, rng: np.random.Generator):
        """Per-run frame gap sampler (s). Without `gap_cycle_ms` it is `sample_gap_s` (same rng
        draws as before S14, so old runs replay exactly)."""
        if not self.gap_cycle_ms:
            return lambda: self.sample_gap_s(rng)
        cyc = np.asarray(self.gap_cycle_ms, float) / 1e3
        period = float(cyc.min())
        state = {"i": int(rng.integers(len(cyc)))}

        def gap() -> float:
            g = cyc[state["i"] % len(cyc)]
            state["i"] += 1
            if self.gap_jitter_ms > 0:
                g += self.gap_jitter_ms / 1e3 * rng.normal()
            if self.gap_lost_p > 0 and rng.random() < self.gap_lost_p:
                g += period
            return float(max(g, 1e-3))
        return gap

    def sample_proc_s(self, rng: np.random.Generator) -> float:
        return float(np.interp(rng.random(), Q, self._proc))

    def sample_conf(self, tier: int, rng: np.random.Generator) -> float:
        q = self._conf.get(tier)
        if q is None:
            q = self._conf[max(self._conf)]
        return float(np.interp(rng.random(), Q, q))

    def next_pattern(self, cur: int | None, rng: np.random.Generator) -> int:
        if not hasattr(self, "_cum"):
            rows = np.vstack([self.vis_trans, [self.vis_start]])
            self._cum = np.cumsum(rows / rows.sum(1, keepdims=True), axis=1)
        row = self._cum[8 if cur is None else cur]
        return min(int(np.searchsorted(row, rng.random() * row[-1], side="right")), 7)


def _running_median(x: np.ndarray, k: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    h = k // 2
    pad = np.concatenate([np.full(h, x[0]), x, np.full(h, x[-1])])
    return np.median(sliding_window_view(pad, k), axis=1)


def fit(paths: list[Path]) -> NoiseModel:
    gaps, proc, res_n, res_f, wrel = [], [], [], [], []
    conf: dict[int, list[float]] = {}
    counts = np.zeros((8, 8))
    for p in paths:
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        col = lambda k: np.array([float(r[k]) if r.get(k) not in (None, "") else np.nan for r in rows])
        t = col("time")
        gaps.extend(np.diff(t)[np.diff(t) > 0] * 1e3)
        proc.extend(col("ms_total")[~np.isnan(col("ms_total"))])
        e, ef, w, tier, c = col("lateral_err"), col("e_far"), col("lane_width"), col("tier"), col("confidence")
        ok = ~np.isnan(e)
        res_n.extend((e - _running_median(np.where(ok, e, 0), 5))[ok])
        res_f.extend((ef - _running_median(np.where(ok, ef, 0), 5))[ok])
        wrel.extend((w / _running_median(np.where(ok, w, np.nanmedian(w)), 15) - 1)[ok])
        for ti, ci in zip(tier[ok], c[ok]):
            conf.setdefault(int(ti), []).append(ci)
        pat = [4 * int(r["vis_left"] or 0) + 2 * int(r["vis_centre"] or 0) + int(r["vis_right"] or 0) for r in rows]
        for a, b in zip(pat[:-1], pat[1:]):
            counts[a, b] += 1
    res_n, res_f = np.asarray(res_n), np.asarray(res_f)
    sigma = max(1.4826 * float(np.median(np.abs(res_n))), 0.005)
    big = np.abs(res_n) > 0.05
    sigma_out = float(res_n[big].std()) if big.sum() > 3 else 0.1
    far_extra = float(np.sqrt(max(res_f.var() - res_n.var(), 0.0)))
    occ = counts.sum(1)
    start = (occ + 0.1) / (occ + 0.1).sum()
    trans = np.where(occ[:, None] > 0, counts + 0.1 * (counts.sum(0) > 0), start[None, :])
    trans = trans / trans.sum(1, keepdims=True)
    return NoiseModel(
        gap_ms_q=[round(float(v), 2) for v in np.quantile(gaps, Q)],
        proc_ms_q=[round(float(v), 2) for v in np.quantile(proc, Q)],
        vis_trans=[[round(float(v), 4) for v in row] for row in trans],
        vis_start=[round(float(v), 4) for v in start],
        conf_q={k: [round(float(v), 3) for v in np.quantile(vs, Q)] for k, vs in sorted(conf.items())},
        sigma_near=round(sigma, 4), p_outlier=round(float(big.mean()), 4), sigma_outlier=round(sigma_out, 4),
        sigma_far_extra=round(far_extra, 4), width_rel_sd=round(float(np.std(wrel)), 4),
        source=", ".join(Path(p).parent.name + "/" + Path(p).name for p in paths))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_PATH)
    a = ap.parse_args(argv)
    m = fit(a.csv)
    m.save(a.out)
    print(f"wrote {a.out}: gaps p50 {m.gap_ms_q[10]} ms, sigma_near {m.sigma_near}, "
          f"p_out {m.p_outlier}, sigma_out {m.sigma_outlier}, far_extra {m.sigma_far_extra}, "
          f"width_sd {m.width_rel_sd}")


if __name__ == "__main__":
    main()
