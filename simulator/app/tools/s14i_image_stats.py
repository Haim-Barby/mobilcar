"""S14i: image statistics of the micro camera, real S13b frames vs the full render at the same rows.

    python -m app.tools.s14i_image_stats [--out races/sim_s14_calibration/s14i/image_stats.json]
        [--every 3] [--render-step 0.02] [--fast]

Everything is measured at proc size (640 x 360; real 720p frames are resized with INTER_AREA as the
detector does) on the V channel (max of B, G, R), on fixed image rows, so a row is the same ground
distance in the real frames and in the render (flat ground, the S13b camera):

- **Line profile** at `ROWS` (proc 210 ... 335, ~0.5 m ... 7 cm ahead): every dark dip with bright
  paper on both sides (`line_dips`). Per dip: contrast (paper - ink) / paper, FWHM and the 10-90 %
  edge rise, both turned to the line's normal with its slope from the rows 3 px above / below. On
  lines wider than `WIDE_FWHM` px the rise of an isotropic Gaussian blur on a step is 2.563 sigma, so
  `sigma = rise / 2.563`; on thinner lines only contrast and FWHM are compared.
- **Noise:** s.d. of V minus a 5 x 5 box mean on flat paper pixels of the scan band (window range
  < 14 grey levels), i.e. the pixel-scale noise the detector sees after the codec.
- **Gain:** per frame the band's 80th percentile of V (the paper level); s.d. of its log over the clip
  and the lag at which its autocorrelation drops below 1/e (AR(1) tau).
- **Horizon:** the detector's per-frame width model w(y) = a (y - y0) (`Detection.width_model`, refined
  on each frame, `real.yaml`); s.d. of y0 minus its 1 s rolling median (fast pitch + measurement noise).

The same statistics on rendered frames (`FpvRenderer`, `--car real` nominal, `RenderEffects.none()`,
car on the true centre line, 25 fps) give the render's own floor, so the effect to ADD in the render is
sqrt(real^2 - render^2) (blur, noise, horizon). Contrast is also reported for the render with extra
blur sigma 0 ... 1.5 px to check the far rows (thin lines) against the near-row estimate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "s13a"
CLIPS = {   # name: (path, kind)
    "still1_png": (RAW / "still1_f*.png", "png"),
    "still2_png": (RAW / "still2_jitter_f*.png", "png"),
    "still1_mp4": (RAW / "still1.mp4", "video"),
    "still2_mp4": (RAW / "still2_jitter.mp4", "video"),
    "drive_203512": (ROOT / "races" / "web_manual_20261203_203512" / "original.m4v", "video"),
    "drive_204940": (ROOT / "races" / "web_manual_20261203_204940" / "original.mp4", "video"),
}
ROWS = (210, 225, 245, 290, 335)      # proc rows: ~0.5 m, 0.29 m, 0.18 m, 0.10 m, 0.07 m ahead
BAND = (205, 354)                     # the detector's scan band (proc rows 207-351 +- 2)
WIDE_FWHM = 6.0                       # px (line normal): edge rise -> sigma only on lines this wide
STEP_RISE = 2.563                     # 10-90 % rise of a Gaussian-blurred step, in sigma
FPS = 25.0


def to_proc(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] != 640:
        frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    return frame


def value(frame: np.ndarray) -> np.ndarray:
    return frame.max(axis=2).astype(np.float32)


def _cross(prof: np.ndarray, i0: int, step: int, level: float) -> float | None:
    """Sub-pixel position where `prof` first rises through `level`, walking from i0 by step."""
    i = i0
    while 0 <= i + step < len(prof):
        a, b = prof[i], prof[i + step]
        if a < level <= b:
            return i + step * (level - a) / max(b - a, 1e-6)
        i += step
    return None


def line_dips(prof: np.ndarray, min_contrast: float = 0.25, min_paper: float = 0.55, win: int = 24) -> list[dict]:
    """Dark lines on bright paper along one row. For each local minimum the paper level on each side is
    the 85th percentile of V over `win` px; kept when both sides are >= `min_paper` x the row's 90th
    percentile, agree within 15 %, and the contrast (paper - ink) / paper >= `min_contrast`. The ink level
    is the minimum between the two 50 % crossings (a wide line has a noisy flat bottom)."""
    n = len(prof)
    ref = float(np.percentile(prof, 90))
    out = []
    mins = np.nonzero((prof[1:-1] <= prof[:-2]) & (prof[1:-1] < prof[2:])
                      & (prof[1:-1] < (1 - min_contrast) * 1.15 * ref))[0] + 1   # paper noise can't pass
    last = -1.0
    rev = prof[::-1]
    if len(mins) == 0:
        return out
    pad = np.pad(prof, win, mode="edge")
    side = np.percentile(np.lib.stride_tricks.sliding_window_view(pad, win), 85, axis=1)
    for m in mins:
        if m <= last or m < 6 or m > n - 7:
            continue
        pl, pr = float(side[m]), float(side[m + win + 1])    # windows prof[m-win:m] and prof[m+1:m+1+win]
        paper = 0.5 * (pl + pr)
        if min(pl, pr) < min_paper * ref or abs(pl - pr) > 0.15 * paper:
            continue
        lo = float(prof[m])
        for _ in range(2):          # ink level = minimum inside the 50 % crossings, then the crossings again
            half = lo + 0.5 * (paper - lo)
            a, b = _cross(rev, n - 1 - m, 1, half), _cross(prof, m, 1, half)
            if a is None or b is None:
                break
            a = n - 1 - a
            core = prof[int(math.floor(a)):int(math.ceil(b)) + 1]
            lo = min(lo, float(core.min()))
        mi = m + int(np.argmin(prof[m:min(n, m + win)] - 1e-3 * np.arange(min(n, m + win) - m)))             if prof[m] > lo else m
        depth = paper - lo
        c = depth / paper
        if c < min_contrast:
            continue
        lv = {q: lo + q * depth for q in (0.1, 0.5, 0.9)}
        xl = {q: _cross(rev, n - 1 - mi, 1, lv[q]) for q in lv}
        xr = {q: _cross(prof, mi, 1, lv[q]) for q in lv}
        if any(v is None for v in (*xl.values(), *xr.values())):
            continue
        xl = {q: n - 1 - v for q, v in xl.items()}
        fwhm = xr[0.5] - xl[0.5]
        if fwhm <= 0 or xr[0.9] - xl[0.9] > 2 * win:
            continue
        rise = 0.5 * ((xl[0.1] - xl[0.9]) + (xr[0.9] - xr[0.1]))
        out.append({"x": 0.5 * (xl[0.5] + xr[0.5]), "contrast": c, "paper": paper, "fwhm": fwhm, "rise": rise})
        last = xr[0.9]
    return out


def row_stats(V: np.ndarray, rows=ROWS, dy: int = 3, max_slope: float = 2.0) -> dict[int, list[dict]]:
    """Dips on each row, widths turned to the line normal with the slope from rows y -+ dy."""
    res = {}
    for y in rows:
        here = line_dips(V[y])
        up, dn = line_dips(V[y - dy]), line_dips(V[y + dy])
        keep = []
        for d in here:
            xu = [u["x"] for u in up if abs(u["x"] - d["x"]) < 8]
            xd = [u["x"] for u in dn if abs(u["x"] - d["x"]) < 8]
            if not xu or not xd:
                continue
            xu = min(xu, key=lambda v: abs(v - d["x"]))
            xd = min(xd, key=lambda v: abs(v - d["x"]))
            s = (xd - xu) / (2 * dy)
            if abs(s) > max_slope:
                continue
            cos = 1.0 / math.sqrt(1.0 + s * s)
            keep.append({**d, "fwhm_n": d["fwhm"] * cos, "rise_n": d["rise"] * cos, "slope": s})
        res[y] = keep
    return res


def noise_sd(V: np.ndarray) -> float | None:
    band = V[BAND[0]:BAND[1]]
    mean = cv2.blur(band, (5, 5))
    rng = cv2.dilate(band, np.ones((7, 7))) - cv2.erode(band, np.ones((7, 7)))
    ok = (rng < 14) & (band > 0.7 * np.percentile(band, 80))
    ok[:3], ok[-3:], ok[:, :3], ok[:, -3:] = False, False, False, False
    if ok.sum() < 500:
        return None
    return float(np.std((band - mean)[ok]))


def paper_level(frame: np.ndarray, V: np.ndarray) -> float:
    """Median V of the flat, unsaturated (white paper) pixels of the scan band; NaN when < 30 % of the
    band is paper (car facing the floor, lifted, hand in view)."""
    band = V[BAND[0]:BAND[1]]
    S = cv2.cvtColor(frame[BAND[0]:BAND[1]], cv2.COLOR_BGR2HSV)[..., 1]
    rng = cv2.dilate(band, np.ones((5, 5))) - cv2.erode(band, np.ones((5, 5)))
    ok = (S < 35) & (rng < 14) & (band > 60)
    return float(np.median(band[ok])) if ok.mean() >= 0.3 else float("nan")


SKY = (30, 170)                       # proc rows of the background above the horizon (phase correlation)


def frame_shift(prev: np.ndarray, cur: np.ndarray, win: np.ndarray) -> tuple[float, float, float]:
    """Global (dx, dy) px of the background between two frames (rotation: yaw -> dx, pitch -> dy)."""
    (dx, dy), resp = cv2.phaseCorrelate(prev, cur, win)
    return float(dx), float(dy), float(resp)


class Acc:
    """Per-source accumulator of the statistics above."""

    def __init__(self, name: str, horizon: bool = True):
        from app.vision.lane_detector import DetectorConfig, LaneDetector
        from app.vision.lane_filter import LaneFilter
        self.name = name
        self.dips = {y: [] for y in ROWS}
        self.noise, self.level, self.y0, self.t = [], [], [], []
        self.shift: list[tuple[float, float, float]] = []    # background dx, dy, response per frame pair
        self._prev = None
        self._win = cv2.createHanningWindow((640, SKY[1] - SKY[0]), cv2.CV_32F)
        self.horizon = horizon
        if horizon:
            cfg = DetectorConfig.from_yaml()
            self.det, self.filt = LaneDetector(cfg), LaneFilter(cfg)

    def add(self, frame: np.ndarray, t: float, lines: bool = True) -> None:
        frame = to_proc(frame)
        V = value(frame)
        sky = np.ascontiguousarray(V[SKY[0]:SKY[1]])
        sh = frame_shift(self._prev, sky, self._win) if self._prev is not None else (float("nan"),) * 3
        self._prev = sky
        self.shift.append(sh)
        if lines:
            for y, ds in row_stats(V).items():
                self.dips[y].extend({**d, "dx": sh[0], "resp": sh[2]} for d in ds)
        n = noise_sd(V)
        if n is not None:
            self.noise.append(n)
        self.level.append(paper_level(frame, V))
        self.t.append(t)
        if self.horizon:
            d = self.det.detect(frame, t, self.filt.prior(t), self.filt.width if self.filt.ready else None)
            self.filt.update(d, t)
            self.y0.append(float(d.width_model[1]) if d.state is not None and d.width_model[0] > 0 else float("nan"))

    def summary(self, dt: float) -> dict:
        out = {"source": self.name, "frames": len(self.t), "rows": {}}
        for y, ds in self.dips.items():
            if not ds:
                out["rows"][y] = {"n": 0}
                continue
            c = np.array([d["contrast"] for d in ds])
            f = np.array([d["fwhm_n"] for d in ds])
            r = np.array([d["rise_n"] for d in ds])
            wide = f >= WIDE_FWHM
            out["rows"][y] = {
                "n": len(ds), "contrast_p50": _r(np.median(c)), "contrast_p10": _r(np.percentile(c, 10)),
                "contrast_p90": _r(np.percentile(c, 90)), "fwhm_p50": _r(np.median(f)),
                "rise_p50": _r(np.median(r)), "n_wide": int(wide.sum()),
                "sigma_wide_p50": _r(np.median(r[wide]) / STEP_RISE) if wide.sum() >= 5 else None,
                "sigma_wide_p25": _r(np.percentile(r[wide], 25) / STEP_RISE) if wide.sum() >= 5 else None,
                "sigma_wide_p75": _r(np.percentile(r[wide], 75) / STEP_RISE) if wide.sum() >= 5 else None,
                "contrast_wide_p50": _r(np.median(c[wide])) if wide.sum() >= 5 else None,
            }
        if self.noise:
            out["noise_sd_p50"] = _r(np.median(self.noise))
            out["noise_sd_p90"] = _r(np.percentile(self.noise, 90))
        lv = np.log(np.maximum(np.array(self.level), 1.0))
        ok = np.isfinite(lv)
        out["paper_frames"] = _r(ok.mean())
        if ok.sum() > 3:
            x = lv[ok]
            out["paper_level_p50"] = _r(math.exp(np.median(x)))
            out["gain_sd"] = _r(np.std(x))
            out["gain_mad_sd"] = _r(1.4826 * np.median(np.abs(x - np.median(x))))
            out["gain_tau_s"] = _tau(np.where(ok, lv, np.nanmedian(lv)), dt)
        out.update(motion_summary(self, dt))
        if self.horizon:
            y0 = np.array(self.y0)
            ok = np.isfinite(y0)
            out["horizon_valid"] = _r(ok.mean())
            if ok.sum() > 30:
                w = max(int(round(1.0 / dt)), 3)
                hp = _hp(y0, w)
                out["horizon_y0_p50"] = _r(np.nanmedian(y0))
                out["horizon_y0_sd"] = _r(np.nanstd(y0))
                out["horizon_hp_sd"] = _r(np.nanstd(hp))
                out["horizon_hp_mad_sd"] = _r(1.4826 * np.nanmedian(np.abs(hp - np.nanmedian(hp))))
        return out


def motion_summary(a: "Acc", dt: float, max_step: float = 20.0, min_resp: float = 0.05) -> dict:
    """Pitch jitter = s.d. of the integrated background dy after a 1 s rolling median (high-pass), and the
    exposure time from the horizontal edge rise vs. the frame's yaw shift dx on near-vertical lines."""
    if len(a.shift) < 30:
        return {}
    sh = np.array(a.shift)
    dx, dy, resp = sh[:, 0], sh[:, 1], sh[:, 2]
    good = np.isfinite(dy) & (np.abs(dy) < max_step) & (np.abs(dx) < 3 * max_step) & (resp > min_resp)
    out = {"shift_valid": _r(good.mean())}
    if good.sum() < 30:
        return out
    pitch = np.cumsum(np.where(good, dy, 0.0))
    w = max(int(round(1.0 / dt)), 3)
    hp = _hp(pitch, w)
    out["pitch_hp_sd_px"] = _r(np.nanstd(hp))
    out["pitch_hp_mad_sd_px"] = _r(1.4826 * np.nanmedian(np.abs(hp - np.nanmedian(hp))))
    out["pitch_step_sd_px"] = _r(np.std(dy[good]))
    out["yaw_dx_p50"] = _r(np.median(np.abs(dx[good])))
    out["yaw_dx_p90"] = _r(np.percentile(np.abs(dx[good]), 90))
    # rise_h^2 = r0^2 + (0.8 k |dx|)^2 on wide, near-vertical lines (|slope| < 0.5): a box smear of length L
    # has a 10-90 rise of 0.8 L; L = k |dx| with k = exposure / frame interval
    ds = [d for y in (245, 290, 335) for d in a.dips[y]
          if abs(d["slope"]) < 0.5 and d["fwhm"] >= WIDE_FWHM and np.isfinite(d.get("dx", np.nan))
          and d.get("resp", 0) > min_resp and abs(d["dx"]) < 3 * max_step]
    out["n_motion_dips"] = len(ds)
    if len(ds) >= 30:
        ddx = np.abs([d["dx"] for d in ds])
        rise = np.array([d["rise"] for d in ds])
        bins = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 60)]
        tab = []
        for lo, hi in bins:
            m = (ddx >= lo) & (ddx < hi)
            if m.sum() >= 5:
                tab.append((float(np.median(ddx[m])), float(np.median(rise[m])), int(m.sum())))
        out["rise_vs_dx"] = [[_r(a_), _r(b_), n_] for a_, b_, n_ in tab]
        if len(tab) >= 3:
            X = np.array([t[0] for t in tab]) ** 2
            Y = np.array([t[1] for t in tab]) ** 2
            Wt = np.sqrt([t[2] for t in tab])
            A = np.vstack([np.ones_like(X), X]).T * Wt[:, None]
            (c0, c1), *_ = np.linalg.lstsq(A, Y * Wt, rcond=None)
            out["rise0_px"] = _r(math.sqrt(max(c0, 0.0)))
            k = math.sqrt(max(c1, 0.0)) / 0.8
            out["exposure_frac"] = _r(k)
            out["exposure_ms"] = _r(k * dt * 1000)
    return out


def _hp(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    h = w // 2
    for i in range(len(x)):
        seg = x[max(0, i - h):i + h + 1]
        seg = seg[np.isfinite(seg)]
        if np.isfinite(x[i]) and len(seg) >= 3:
            out[i] = x[i] - np.median(seg)
    return out


def _tau(x: np.ndarray, dt: float) -> float | None:
    x = x - x.mean()
    v = float(np.dot(x, x))
    if v <= 0:
        return None
    for k in range(1, len(x) // 2):
        if np.dot(x[:-k], x[k:]) / v < 1 / math.e:
            return _r(k * dt)
    return None


def _r(v) -> float:
    return round(float(v), 4)


def real_sources(every: int, fast: bool) -> list[dict]:
    res = []
    for name, (path, kind) in CLIPS.items():
        if kind == "png":
            files = sorted(path.parent.glob(path.name))
            if not files:
                continue
            a = Acc(name, horizon=False)
            for i, p in enumerate(files):
                a.add(cv2.imread(str(p)), i * 1.0)
            res.append(a.summary(1.0))
        else:
            if not path.exists():
                continue
            cap = cv2.VideoCapture(str(path))
            a = Acc(name)
            i = 0
            limit = 400 if fast else 10 ** 9
            while i < limit * every:
                ok, f = cap.read()
                if not ok:
                    break
                if f is None or f.size == 0:
                    i += 1
                    continue
                # horizon / gain on every frame (the detector needs its filter history), lines every `every`
                a.add(f, i / FPS, lines=(i % every == 0))
                i += 1
            cap.release()
            res.append(a.summary(1.0 / FPS))
        print(json.dumps({k: res[-1].get(k) for k in ("source", "frames", "noise_sd_p50", "gain_sd", "horizon_hp_sd")}))
    return res


def render_source(step: float, tracks=("m_holdout", "m_tight"), blurs=(0.0, 0.3, 0.6, 0.9, 1.2, 1.5),
                  every: int = 2) -> list[dict]:
    from app.sim import track_gen
    from app.sim.render import FpvRenderer, RenderEffects
    from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
    car = CarParams.from_yaml(car_yaml_path("real"))
    accs = {b: Acc(f"render_blur{b}", horizon=(b == 0.0)) for b in blurs}
    for tid in tracks:
        track = track_gen.get_track(tid, lane_w=car.lane_w_m)
        rend = FpvRenderer(track, car, effects=RenderEffects.none(), texture_seed=0)
        n = int(track.length / step)
        for i in range(n):
            x, y, psi = track.pose_at(i * step)
            frame = rend.render_pose(Vehicle(car, x, y, psi), i / FPS)
            for b, a in accs.items():
                f = cv2.GaussianBlur(frame, (0, 0), b) if b > 0 else frame
                a.add(f, i / FPS, lines=(i % every == 0))
    out = [a.summary(1.0 / FPS) for a in accs.values()]
    for o in out:
        print(json.dumps({k: o.get(k) for k in ("source", "frames", "noise_sd_p50", "horizon_hp_sd")}))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--every", type=int, default=3, help="line profiles on every n-th video frame")
    ap.add_argument("--render-step", type=float, default=0.02, help="m between rendered frames")
    ap.add_argument("--fast", action="store_true", help="400 sampled frames per clip (smoke run)")
    ap.add_argument("--out", type=Path, default=ROOT / "races" / "sim_s14_calibration" / "s14i" / "image_stats.json")
    a = ap.parse_args(argv)
    res = {"rows": list(ROWS), "real": real_sources(a.every, a.fast), "render": render_source(a.render_step)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
