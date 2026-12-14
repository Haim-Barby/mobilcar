"""Perception bypass: an image-space `LaneState` straight from track geometry + car pose.

No rendering and no detector, so it runs far faster than real time (for Optuna).
The output has the same units and signs as the real detector + filter output:
polynomials x(y) in proc pixels (640x360), `lateral_err` in lane widths at the near
row, + = road centre to the right of the camera.

Flat-ground pinhole camera, matched to the real camera's image model (S1):
a row y below the vanishing row sees the ground at distance d(y) = f*W / (k*(y - vp_y)),
so the lane width there is w(y) = k*(y - vp_y) px, and a point with lateral offset `lat`
appears at x = cam_x + w(y) * lat / W. Here f comes from the (guessed) horizontal FOV,
k = 2.47 and vp_y from `real.yaml`, and W is the lane width in metres. With a measured
camera (`CarParams.cam_height_m` > 0, car_real.yaml, S14) k = W / h and vp_y = the true
horizon instead. Camera yaw, pitch changes and lens distortion are not modelled.

Per frame, on top of the true geometry (fitted in `noise_model.py` from debug.csv):
- each line must have >= 3 rows in the image and not hidden by an occluder (physics);
- a Markov chain over (left, centre, right) visibility drops lines like the video does;
- tier: centre seen -> 0, only edges -> 1, nothing -> 3 (the last state is held);
- noise in lane widths: slow AR(1) bias + frame noise with outliers, a far-row tilt
  (linear in image x, so it does not add curvature) and a lane-width error that scales
  the whole estimate;
- decoys (line-coloured obstacles) pull the centre estimate towards themselves without
  lowering the confidence (plan-review-notes §3);
- confidence is drawn from the video's distribution for that tier.
S14e realism (noise fields, `--car real_hard`; off in older profiles): detection dropouts in runs
of 2-5 frames (held), a lane width that varies along the track (the LaneState is normalised by
the local width, as the detector measures it), and a centre error that grows with the track
curvature at each row (S13d: the worst rows are sharp bends, where the line runs along the rows).
Curvature: the quadratic term is scaled by `kappa_gain` (bypass_calib.yaml, fitted by
app/sim/calibrate_bypass.py against the full render, where the detector flattens bends).
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from app.sim.calibrate_bypass import load_kappa_gain
from app.sim.noise_model import PATTERNS, NoiseModel
from app.sim.track_gen import DS, PAD, Track
from app.sim.vehicle import CarParams, Vehicle
from app.vision.lane_detector import DetectorConfig
from app.vision.lane_state import LaneState

DECOY_PULL = 0.5     # fraction of the decoy's offset from the nearest line that leaks into the estimate
LINE_HALF_W = 0.0125  # m


def _profile(fwd: np.ndarray, lat: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Lateral offset of a polyline at forward distances d (NaN where it does not reach)."""
    pos = fwd > 0
    i0 = int(pos.argmax())
    if not pos[i0]:
        return np.full(len(d), np.nan)
    f = fwd[i0:]
    drop = f[1:] <= f[:-1]
    i1 = int(drop.argmax()) + 1 if drop.any() else len(f)
    if i1 < 2:
        return np.full(len(d), np.nan)
    return np.interp(d, f[:i1], lat[i0:i0 + i1], left=np.nan, right=np.nan)


def describe_quadratic(p: np.ndarray, y_near: float, y_mid: float, y_far: float, cam_x: float,
                       width_near: float, k: float, vp_y: float) -> tuple[float, float, np.ndarray]:
    """Scalar version of `lane_state.describe_poly` for x(y) = a y^2 + b y + c (same formulas,
    about 10x faster; the test checks they agree). Width at row y = k * (y - vp_y)."""
    a, b, c0 = float(p[0]), float(p[1]), float(p[2])
    lat = (a * y_near * y_near + b * y_near + c0 - cam_x) / width_near
    head = math.atan(-(2 * a * y_near + b))
    ks = []
    for y in (y_near, y_mid, y_far):
        s = 2 * a * y + b
        ks.append(2 * a / (1.0 + s * s) ** 1.5 * k * (y - vp_y))
    return lat, head, np.array(ks)


class Bypass:
    def __init__(self, track: Track, car: CarParams, noise: NoiseModel | None,
                 rng: np.random.Generator, det_cfg: DetectorConfig | None = None, n_rows: int = 12,
                 kappa_gain: float | None = None):
        """`kappa_gain`: curvature scale (None = bypass_calib.yaml; 1.0 = true geometry)."""
        self.track, self.car, self.noise, self.rng = track, car, noise, rng
        c = self.c = det_cfg or DetectorConfig.from_yaml()
        g = load_kappa_gain() if kappa_gain is None else kappa_gain
        yn = c.near_row
        # x = a y^2 + b y + c with a scaled by g about the near row: same x and slope there
        self._shrink = np.array([[g, 0, 0], [2 * yn * (1 - g), 1, 0], [-yn * yn * (1 - g), 0, 1]])
        self.W = track.lane_w
        self.ys = np.linspace(c.far_row - 40.0, c.proc_h - 4.0, n_rows)
        f_px = (c.proc_w / 2) / np.tan(np.radians(car.hfov_deg) / 2)
        if car.cam_height_m > 0:
            # S14: the measured camera (height, true horizon row) instead of the one implied by
            # the detector's k / vp_y. Lane width in px at row y = W (y - vp) / h, ground distance
            # d = f h / (y - vp). The LaneState keeps the observed widths (the real detector
            # measures them), while the controllers still assume real.yaml's geometry.
            self.vp = car.cam_vp_y or c.vp_y
            self.k_eff = self.W / car.cam_height_m
            self.ys = self.ys[self.ys > self.vp + 4.0]
        else:
            self.vp, self.k_eff = c.vp_y, c.k_width
        self.w_rows = self.k_eff * (self.ys - self.vp)
        self.d_rows = f_px * self.W / self.w_rows
        self.frac = (c.near_row - self.ys) / (c.near_row - c.far_row)
        self.w_far = self.k_eff * (c.far_row - self.vp)
        self._zero = np.zeros(len(self.ys))
        self.n_ahead = min(int(self.d_rows.max() * 1.8 / DS), PAD)
        # track samples ahead of the camera for each row / the near row (curvature, local width)
        self._row_i = np.round(self.d_rows / DS).astype(int)
        self._near_i = int(round(f_px * self.W / (self.k_eff * (c.near_row - self.vp)) / DS))
        self._pinv: dict[bytes, np.ndarray] = {}
        self._offsets = (-self.W, 0.0, self.W)
        self.reset()

    def reset(self) -> None:
        self._hint: int | None = None
        self._pat: int | None = None
        self._last: LaneState | None = None
        self._t_prev: float | None = None
        self._bias = 0.0
        self._wf = 0.0
        self._drop = 0          # frames left in a dropout run (S14e)
        self._cerr = 0.0        # slow curvature-error state, unit sd (S14e)

    # --- geometry -----------------------------------------------------------------------
    def geometry(self, veh: Vehicle) -> tuple[np.ndarray, float]:
        """(3, n_rows) true lateral offsets (m, camera frame, + = right) of left edge,
        centre and right edge at the sample rows, and the camera's track position s."""
        cam = veh.point(self.car.cam_forward_m)
        j, s_cam, _ = self.track.project(cam, self._hint, window=40)
        self._hint = j
        # 2 cm look-ahead resolution, starting 10 cm behind the camera
        rel = self.track.lines_pad[j + PAD - 10: j + PAD + self.n_ahead: 2] - cam   # (n, 3, 2)
        fwd = (rel @ veh.fwd).T
        right = (rel @ veh.right).T
        out = np.empty((3, len(self.ys)))
        for k in range(3):
            out[k] = _profile(fwd[k], right[k], self.d_rows)
        return out, s_cam

    def _solve(self, rows: np.ndarray) -> np.ndarray:
        """Least-squares operator x(rows) -> poly coefficients (deg 2, or 1 for 3 rows), cached.
        Includes the curvature calibration (`kappa_gain`)."""
        key = rows.tobytes()
        P = self._pinv.get(key)
        if P is None:
            deg = 2 if rows.sum() >= 4 else 1
            V = np.vander(self.ys[rows], deg + 1)
            P = self._shrink @ np.vstack([np.zeros((2 - deg, rows.sum())), np.linalg.pinv(V)])
            self._pinv[key] = P
        return P

    def _obstacle_effects(self, s_cam: float) -> tuple[np.ndarray, np.ndarray]:
        """Rows hidden per line (3, n) by occluders and the decoy pull on the centre (n,)."""
        hidden = np.zeros((3, len(self.ys)), bool)
        pull = np.zeros(len(self.ys))
        L = self.track.length
        s_rows = s_cam + self.d_rows      # along-track distance ~ forward distance
        for o in self.track.obstacles:
            ds = (s_rows - o.s) % L
            on = ds <= o.length
            if not on.any():
                continue
            lo, hi = o.lat - o.width / 2, o.lat + o.width / 2
            if o.kind == "occluder":
                for k, off in enumerate(self._offsets):
                    if lo - LINE_HALF_W <= off <= hi + LINE_HALF_W:
                        hidden[k] |= on
            else:
                near = min(self._offsets, key=lambda off: abs(off - o.lat))
                pull[on] += DECOY_PULL * (o.lat - near) / self.W
        return hidden, pull

    # --- observation --------------------------------------------------------------------
    def observe(self, veh: Vehicle, t: float) -> LaneState | None:
        c, nm, rng = self.c, self.noise, self.rng
        lat, s_cam = self.geometry(veh)
        if nm is not None and nm.dropout_p > 0:
            if self._drop > 0:
                self._drop -= 1
                if self._drop == 0:
                    self._drop = -1     # at least one seen frame before the next run (runs stay <= max)
                return self._hold(t)
            if self._drop < 0:
                self._drop = 0
            elif rng.random() < nm.dropout_p:
                lo, hi = nm.dropout_frames or (2, 5)
                self._drop = int(rng.integers(lo, hi + 1)) - 1
                return self._hold(t)
        hidden, pull = self._obstacle_effects(s_cam)
        x_true = c.cam_x + self.w_rows * lat / self.W
        seen = ~np.isnan(x_true) & (x_true >= 0) & (x_true <= c.proc_w) & ~hidden
        phys = tuple(bool(seen[k].sum() >= 3) for k in range(3))
        if nm is not None:
            self._pat = nm.next_pattern(self._pat, rng)
            chain = PATTERNS[self._pat]
        else:
            chain = (True, True, True)
        vis = tuple(p and q for p, q in zip(phys, chain))
        centre_rows = ~np.isnan(lat[1])
        if centre_rows.sum() < 3 or not any(vis):
            return self._hold(t)
        tier = 0 if vis[1] else 1

        dt = 0.0 if self._t_prev is None else max(t - self._t_prev, 0.0)
        self._t_prev = t
        if nm is not None:
            a = np.exp(-dt / nm.bias_tau_s) if dt > 0 else 0.0
            sd_ar = np.sqrt(1 - a * a)
            self._bias = a * self._bias + sd_ar * nm.bias_sd * rng.normal()
            self._wf = a * self._wf + sd_ar * nm.width_rel_sd * rng.normal()
            z = rng.standard_normal(3)
            white = nm.sigma_near * (2.0 if tier else 1.0) * z[0]
            if rng.random() < nm.p_outlier:
                white += nm.sigma_outlier * z[1]
            n_rows = self._bias + white + pull
            if nm.curv_bias or nm.curv_sd:
                n_rows = n_rows + self._curv_err(nm, a, sd_ar)
            # far-row error as a tilt about the near row, linear in image x (S8: in lane widths
            # times w(y) it was quadratic in y, i.e. false curvature on every frame)
            tilt_px = self.w_far * nm.sigma_far_extra * z[2] * self.frac
            conf = nm.sample_conf(tier, rng)
        else:
            n_rows, tilt_px, conf = pull, self._zero, 1.0

        n_rows = np.broadcast_to(n_rows, lat[1].shape)
        # local lane width at the near row / reference width (1 unless the width varies, S14e):
        # positions stay in metres, the errors and the normalisation follow the local width
        wl = float(self.track.w_s[(self._hint + self._near_i) % self.track.n]) / self.W

        def fit(k: int, rows: np.ndarray):
            x = c.cam_x + self.w_rows[rows] * (lat[k, rows] / self.W + wl * n_rows[rows]) + wl * tilt_px[rows]
            return self._solve(rows) @ x

        cpoly = fit(1, centre_rows)
        left = fit(0, seen[0]) if vis[0] else None
        right = fit(2, seen[2]) if vis[2] else None
        wf = (1.0 + self._wf) * wl
        width_near = float(self.k_eff * (c.near_row - self.vp) * wf)
        lat_e, head, kap = describe_quadratic(cpoly, c.near_row, c.mid_row, c.far_row, c.cam_x, width_near,
                                              self.k_eff * wf, self.vp)
        s = LaneState(t, cpoly, left, right, width_near, lat_e, head, kap, vis, tier, float(conf))
        self._last = s
        return s

    def _curv_err(self, nm: NoiseModel, a: float, sd_ar: float) -> np.ndarray:
        """Per-row centre error (lane widths) from the track curvature at each row's distance:
        a pull towards the inside of the bend plus a slow random part, both proportional to
        |k| - curv_k0 (S13d board labels, S14e)."""
        kap = self.track.kappa[(self._hint + self._row_i) % self.track.n]
        ex = np.maximum(np.abs(kap) - nm.curv_k0, 0.0)
        if nm.curv_sd:
            self._cerr = a * self._cerr + sd_ar * self.rng.normal()
        # + image x = right; the inside of a left bend (k > 0) is to the left
        e = ex * (-np.sign(kap) * nm.curv_bias + nm.curv_sd * self._cerr)
        return np.clip(e, -nm.curv_max, nm.curv_max)

    def _hold(self, t: float) -> LaneState | None:
        if self._last is None:
            return None
        conf = self.noise.sample_conf(3, self.rng) if self.noise is not None else 0.4
        return replace(self._last, t=t, visible=(False, False, False), fallback_tier=3, confidence=conf)
