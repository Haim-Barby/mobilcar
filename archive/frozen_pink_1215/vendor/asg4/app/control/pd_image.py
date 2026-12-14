"""Image-space PD controller (stage 3a): LaneState -> wheel % / speed %.

Steering: u = kp * e_near + kd * d(e_near)/dt + kf * e_far, where e_near is the
filter's lateral error at the near row and e_far is the centre's offset from the
camera column at the far row, both in lane widths at that row (perspective makes
"px / lane width" a stand-in for metres). e_far is the feedforward: it sees the
bend before the near error does. wheel = 50 + 50 * steer_gain * u, clipped to
the configured deflection after deadzone compensation; + error (centre to the right) -> wheel > 50 (right).

Speed: v_max, reduced by the bend ahead (|curvature| and |e_far - e_near|) and
by the near error, then scaled by the confidence governor. Forward only: speed
is never negative, and with no lane estimate the car stops with the wheel straight.

Latency compensation (S14c, `lat_comp` = 1 with a `CommandHistory` attached): the centre line is
moved from the image to the ground in lane widths with the camera (a row's distance is f / w(y),
the lane width in px there; its lateral offset is (x - cam_x) / w(y)), into the rear-axle pose
predicted for when the command lands (replay of the commands sent in the last latency_s), and
e_near / e_far are read there at the same distances ahead. With the car at rest they equal the
uncompensated values.

Wide entry (S14w, `wide_entry` = 1, off by default; needs the camera model of an attached
`CommandHistory`): the centre polynomial is put on the ground in metres (row y is h f / (y - vp)
ahead of the camera and a pixel there is h / (y - vp) wide) and its radius R is read at the near
row. The image quadratic cannot place a bend further ahead (its far part is extrapolation; a sub-R_min
bend reads as such only ~0.10-0.15 m before it, S14w probe), so the phases come from R itself:
OUTSIDE while `we_r_min_m` <= R < `we_r_out_m` (a bend tightening ahead; `we_r_out_m` = `we_r_min_m`
= no outside phase), INSIDE (x `we_inside`) while R < `we_r_min_m`, 0 otherwise. |o| <= min(
`we_max_off_m`, W - half the wheel track - `we_margin_m`), W = the lane width measured at the near
row (metres); o = 0 when W < `we_w_min_m`. o moves at most `we_rate` m/s (no step on the wheel) and
decays to 0 the same way when no bend below R_min is seen. Steering and the slow-down then use the
errors from the shifted line (e + o / W), so holding the offset costs no speed.

Lock throttle floor (S14q / S13s, off by default): at full lock the steered wheels scrub and the car stalled
at crawl throttle (224945 rec 43-45: W100, speed 18, the car barely moves). While the speed is > 0, it is
>= `lock_v_floor` * r, r ramping 0 -> 1 as |wheel - 50| goes from `lock_knee` to 1 of `max_wheel_deflection`.
A stop (speed 0) stays a stop.

Inside hold (S14q, off by default): drive 093301 + phone, the corner after the S: leaving the right U the car is
on the inside of the coming left bend (e +0.45..+0.85) while the bend is not yet in view (e_far ~0), and
kp * e pulled it out toward the dashed centre (W57-74 for ~0.6 s), then delayed full left lock once the bend
showed. With `inside_hold` on, the near-error term is dropped while the car is on the inside of the bend ahead
(e * e_far < 0) or the far offset is small (|e_far| < `inside_ef_min`), unless |e| >= `inside_e_max` (near the
edge the pull comes back). The far term (and D) are unchanged, so on a straight e_far ~ e still restores.

Inward cap (S14k, off by default): drive 113511, the S entry: with the near term dropped the car sat 3-4 cm on the
inside (e +0.14..+0.29) at near full left lock (W 0-12) for ~6 s per lap, because kf * e_far alone (e_far ~ -1.35)
holds the wheel there. While the car is on the inside of the bend ahead (e * e_far < 0) and |e| > `inside_cap`, an
outward pull `k_inside` * (|e| - `inside_cap`) is added (on top of the inside hold's rule), so the car settles near
the cap and uses the lane's width instead of hugging the inner line.
Block 15:29 (152920): the cap gave ~0.15 s of full opposite lock (a) where the bend changes side (leaving the
right U e_far crosses 0 while e ~ +0.4) and (b) on the first trusted frame after a hold (the lat_comp prediction
extrapolates the hold's lock: e_near +0.7 vs the filter's +0.1). `inside_ef_gate` keeps the cap off until the bend
ahead is clear (|e_far| >= gate; the S entry reads ~1.35) and `inside_settle_s` until the lane has been trusted
that long, and `inside_max_share` keeps its pull below that share of the far term, so it can soften the turn
into the bend but never steer away from it (rec 35.53: e_far -0.78, yet the pull 3 * 0.38 > kf * 0.78). With `lock_trusted` the lock floor is off while holding: a 1.6 s hold at full lock ran at the floor (28)
instead of hold_v_floor (16), turned the blind car ~75 % further and nearly left the lane (lap 2).
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import yaml

from app.control.latency_comp import to_predicted
from app.vision.lane_state import LaneState


@dataclass(frozen=True)
class PDImageConfig:
    kp: float = 0.5               # per lane width of near error (defaults are untuned: S6/S9 tune them)
    kd: float = 0.05              # per lane width per second
    kf: float = 0.3               # per lane width of far offset (feedforward)
    steer_gain: float = 1.0       # overall scale on u
    steer_deadzone: float = 3.0   # wheel %, actuator deadzone to compensate (car.yaml nominal; S13 measures it)
    max_wheel_deflection: float = 50.0  # wheel % around 50
    d_tau: float = 0.08           # s, low-pass on the derivative term
    v_max: float = 60.0           # speed %
    v_min: float = 20.0           # speed % while the lane is trusted
    k_curv: float = 1.5           # slow-down per unit |curvature * lane width|
    k_bend: float = 1.0           # slow-down per lane width of |e_far - e_near|
    k_err: float = 0.8            # slow-down per lane width of |e_near|
    conf_full: float = 0.5        # confidence at and above which there is no governor
    conf_stop: float = 0.05       # confidence at and below which the car stops
    # S13s: the confidence governor cut the speed to 2.7-5 % in the S hairpin (phone video, 2026-12-06), i.e.
    # CH2 at the deadzone: at full lock the car stalled. While the lane is still estimated (conf > conf_stop),
    # the speed stays >= hold_v_floor for at most hold_floor_s after the last trusted frame (conf >= conf_full);
    # after that the governor may stop the car as before. 0 = off.
    hold_v_floor: float = 0.0     # speed %
    hold_floor_s: float = 2.0     # s
    lat_comp: float = 0.0         # S14c: > 0 = errors read at the predicted pose (needs self.history);
                                  # the value is the share of latency_s predicted (1 = all of it)
    # S14w wide entry (see the module doc); off by default
    wide_entry: float = 0.0
    we_r_min_m: float = 0.13      # car_real.yaml R_min (wheelbase 0.044, max steer 18.7 deg)
    we_max_off_m: float = 0.02    # <= 0.4 lane width (0.05 m)
    we_margin_m: float = 0.01     # wheel to edge line
    we_half_track_m: float = 0.0135
    we_w_min_m: float = 0.045     # narrower lane: no offset
    we_r_out_m: float = 0.13      # outside phase while we_r_min_m <= R(near) < this
    we_inside: float = 1.0        # inside offset (R < we_r_min_m) as a share of the outside one
    we_rate: float = 0.15         # m/s, offset rate limit
    # S14q lock throttle floor (see the module doc); off by default
    lock_v_floor: float = 0.0     # speed % at full lock (while the speed is > 0)
    lock_knee: float = 0.8        # share of max_wheel_deflection where the floor starts
    # S14q inside hold (see the module doc); off by default
    inside_hold: float = 0.0      # > 0 = on
    inside_ef_min: float = 0.3    # |e_far| below this: no near-error pull either (lane widths)
    inside_e_max: float = 0.9     # |e_near| at and above this: the pull is back (lane widths)
    # S14k inward cap (see the module doc); off by default
    inside_cap: float = 0.0       # lane widths on the inside of the bend ahead before the outward pull starts
    k_inside: float = 0.0         # outward pull per lane width past inside_cap (0 = off)
    # S14k block 15:29 fixes (see the module doc); 0 = off
    inside_ef_gate: float = 0.0   # the cap acts only while |e_far| >= this (lane widths): the bend is clearly ahead
    inside_settle_s: float = 0.0  # ... and only after this long of trusted frames (conf >= conf_full) since a hold
    lock_trusted: float = 0.0     # > 0: the lock floor only on trusted frames (not while holding)
    inside_max_share: float = 0.0  # > 0: the cap's pull <= this share of |kf * e_far| (never steers away from the bend)
    # S14u: > 0 = PD reads e_far at this proc row instead of the detector's far_row (a smaller row = farther ahead:
    # the bend is felt earlier). Only the controller; the filter / edge tracker keep far_row. 0 = off
    look_row: float = 0.0

    @classmethod
    def from_yaml(cls, path: Path | str) -> "PDImageConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "pd" in data or "pp" in data:   # a combined file (tuned.yaml): this section, or defaults
            data = data.get("pd") or {}
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"unknown PD config keys: {sorted(unknown)}")
        return replace(cls(), **{k: float(v) for k, v in data.items()})


DZ_RAMP = 0.5   # wheel %: the deadzone offset ramps in over this band, so tiny commands do not chatter


def compensate_deadzone(dw: float, dz: float) -> float:
    """Wheel deflection (% around 50) that makes an actuator with a `dz` deadzone turn the
    wheels by what `dw` asks for. The car maps |d| <= dz to 0 and (|d| - dz) / (50 - dz) of
    full lock above it (app/sim/vehicle.py), so the inverse is dz + |dw| (50 - dz) / 50.
    Before S9 small commands were zeroed instead, which added to the deadzone."""
    if dz <= 0.0 or dw == 0.0:
        return dw
    mag = abs(dw)
    return float(np.sign(dw) * (dz * min(mag / DZ_RAMP, 1.0) + mag * (50.0 - dz) / 50.0))


@dataclass(frozen=True)
class Command:
    wheel: float                  # 0..100, 50 = straight
    speed: float                  # 0..100, forward only
    u: float = 0.0                # raw steering demand before clipping
    e_near: float = 0.0
    e_far: float = 0.0


class PDImageController:
    def __init__(self, cfg: PDImageConfig | None = None, *, near_row: float = 335.0,
                 far_row: float = 245.0, vp_y: float = 179.3, cam_x: float = 320.0):
        """Geometry (proc px) comes from the detector config; see `for_detector`."""
        self.cfg = cfg or PDImageConfig()
        self.far_row = far_row
        self.near_row = near_row
        self.cam_x = cam_x
        # lane width grows linearly below the vanishing row, so w(far) = w(near) * far_scale
        self.far_scale = (far_row - vp_y) / max(near_row - vp_y, 1.0)
        self.history = None        # S14c CommandHistory, shared with the selector (it pushes)
        self.reset()
        self.we_offset = 0.0       # S14w: current target-line offset (m, + = right)
        self.we_target = 0.0       # S14w: what the trigger asked for this frame (m)

    @classmethod
    def for_detector(cls, det_cfg, cfg: PDImageConfig | None = None) -> "PDImageController":
        far = cfg.look_row if cfg is not None and cfg.look_row > 0.0 else det_cfg.far_row   # S14u
        return cls(cfg, near_row=det_cfg.near_row, far_row=far, vp_y=det_cfg.vp_y, cam_x=det_cfg.cam_x)

    def reset(self) -> None:
        self._prev_e: float | None = None
        self._prev_t = 0.0
        self._de = 0.0
        self.we_offset = self.we_target = 0.0
        self._we_t: float | None = None
        self._trusted_t: float | None = None   # S13s: time of the last frame with conf >= conf_full
        self._untrusted_t: float | None = None  # S14k: time of the last frame with conf < conf_full

    def reset_derivative(self) -> None:
        """Forget the error history of the D term (S14p): when the lane source switches (filter <->
        tracked edge) the error jumps, and its derivative steered the wrong way for ~3 frames."""
        self._prev_e = None
        self._de = 0.0

    def step(self, s: LaneState | None, t: float) -> Command:
        c = self.cfg
        if s is None:
            self.reset()
            return Command(50.0, 0.0)
        e = float(s.lateral_err)
        trusted = s.confidence >= c.conf_full
        if not trusted:
            self._untrusted_t = t
        w_far = max(s.lane_width * self.far_scale, 1.0)
        e_far = (s.center_x(self.far_row) - self.cam_x) / w_far
        if c.lat_comp and self.history is not None:
            e, e_far = self.predicted_errors(s, t, e, e_far)
        if c.wide_entry and self.history is not None:
            o, w_m = self.wide_entry_offset(s, t)
            if o != 0.0:
                e, e_far = e + o / w_m, e_far + o / w_m
        if self._prev_e is not None and t > self._prev_t:
            dt = t - self._prev_t
            a = dt / (c.d_tau + dt)
            self._de += a * ((e - self._prev_e) / dt - self._de)
        self._prev_e, self._prev_t = e, t

        p_term = c.kp * e
        if c.inside_hold and abs(e) < c.inside_e_max and (e * e_far < 0.0 or abs(e_far) < c.inside_ef_min):
            p_term = 0.0
        settled = self._untrusted_t is None or t - self._untrusted_t >= c.inside_settle_s
        if (c.k_inside > 0.0 and e * e_far < 0.0 and abs(e) > c.inside_cap and abs(e_far) >= c.inside_ef_gate
                and settled):   # an untrusted frame sets _untrusted_t = t, so settle_s > 0 also skips it
            pull = c.k_inside * (e - np.sign(e) * c.inside_cap)
            if c.inside_max_share > 0.0:
                lim = c.inside_max_share * abs(c.kf * e_far)
                pull = float(np.clip(pull, -lim, lim))
            p_term += pull
        u = c.steer_gain * (p_term + c.kd * self._de + c.kf * e_far)
        wheel = float(np.clip(50.0 + compensate_deadzone(50.0 * u, c.steer_deadzone),
                              50.0 - c.max_wheel_deflection, 50.0 + c.max_wheel_deflection))

        kap = float(np.max(np.abs(s.curvature_ahead))) if len(s.curvature_ahead) else 0.0
        slow = 1.0 + c.k_curv * kap + c.k_bend * abs(e_far - e) + c.k_err * abs(e)
        v = c.v_min + (c.v_max - c.v_min) / slow
        gov = float(np.clip((s.confidence - c.conf_stop) / max(c.conf_full - c.conf_stop, 1e-6), 0.0, 1.0))
        speed = float(np.clip(v * gov, 0.0, 100.0))
        if s.confidence >= c.conf_full:
            self._trusted_t = t
        elif (c.hold_v_floor > 0.0 and self._trusted_t is not None and s.confidence > c.conf_stop
              and t - self._trusted_t <= c.hold_floor_s):
            speed = max(speed, min(c.hold_v_floor, v))
        if c.lock_v_floor > 0.0 and speed > 0.0 and (trusted or not c.lock_trusted):
            a = abs(wheel - 50.0) / max(c.max_wheel_deflection, 1e-6)
            r = float(np.clip((a - c.lock_knee) / max(1.0 - c.lock_knee, 1e-6), 0.0, 1.0))
            speed = max(speed, r * c.lock_v_floor)
        return Command(wheel, speed, float(u), e, float(e_far))

    def predicted_errors(self, s: LaneState, t: float, e: float, e_far: float) -> tuple[float, float]:
        """(e_near, e_far) at the pose predicted for when the command lands (see the module doc).
        The camera (focal length, true horizon) comes from the history's model."""
        m = self.history.m
        pr = self.history.predict(t, self.cfg.lat_comp)
        if pr.x == 0.0 and pr.y == 0.0 and pr.theta == 0.0:
            return e, e_far
        dz, dx, dth = pr.x / m.lane_w_m, pr.y / m.lane_w_m, pr.theta
        vp, f = m.vp_y, m.f_px(2.0 * self.cam_x)
        span = max(self.near_row - vp, 1.0)
        w_near = max(float(s.lane_width), 1.0)
        top = max(vp + 10.0, self.far_row - 40.0)
        ys = np.linspace(top, self.near_row, 24)
        w = w_near * (ys - vp) / span
        cfw = m.cam_forward_m / m.lane_w_m
        Z = f / w + cfw
        X = (np.polyval(s.center_poly, ys) - self.cam_x) / w
        Xp, Zp = to_predicted(X, Z, dx, dz, dth)
        o = np.argsort(Zp)
        Xp, Zp = Xp[o], Zp[o]
        w_far_true = w_near * (self.far_row - vp) / span
        z_near, z_far = f / w_near + cfw, f / max(w_far_true, 1.0) + cfw
        e_p = float(np.interp(z_near, Zp, Xp))
        # e_far keeps PD's normalisation (lane width at the far row from the detector's vp_y)
        xf = float(np.interp(z_far, Zp, Xp)) * w_far_true / max(w_near * self.far_scale, 1.0)
        return e_p, xf

    # ---------- S14w wide entry ----------
    def ground_curve(self, s: LaneState, n: int = 40) -> tuple[np.ndarray, np.ndarray, float]:
        """Centre line on the ground: (X right, Z ahead of the rear axle) in metres from the near
        row up to 40 px above the far row, and the lane width at the near row in metres."""
        m = self.history.m
        vp, f, h = m.vp_y, m.f_px(2.0 * self.cam_x), m.cam_height_m
        top = max(vp + 10.0, self.far_row - 40.0)
        ys = np.linspace(top, self.near_row, n)
        mpp = h / (ys - vp)                      # metres per px across at each row
        Z = f * mpp + m.cam_forward_m
        X = (np.polyval(s.center_poly, ys) - self.cam_x) * mpp
        w_m = float(s.lane_width) * h / max(self.near_row - vp, 1.0)
        return X[::-1], Z[::-1], w_m             # near -> far

    def near_curvature(self, s: LaneState) -> tuple[float, float]:
        """(kappa, W): ground curvature of the centre line at the near row (1/m, + = bends right)
        and the lane width there (m)."""
        X, Z, w_m = self.ground_curve(s)
        dX, dZ = np.gradient(X), np.gradient(Z)
        ddX, ddZ = np.gradient(dX), np.gradient(dZ)
        kap = (dZ * ddX - dX * ddZ) / max(float(dX[0] ** 2 + dZ[0] ** 2) ** 1.5, 1e-12)
        return float(kap[0]), w_m

    def wide_entry_offset(self, s: LaneState, t: float) -> tuple[float, float]:
        """(o, W): the target-line offset in metres (+ = right) and the lane width W in metres."""
        c = self.cfg
        k0, w_m = self.near_curvature(s)
        target = 0.0
        room = min(c.we_max_off_m, w_m - c.we_half_track_m - c.we_margin_m)
        if w_m >= c.we_w_min_m and room > 0.0:
            share = 0.0
            if abs(k0) * c.we_r_min_m > 1.0:
                share = -c.we_inside                          # in the bend: inside
            elif abs(k0) * c.we_r_out_m > 1.0:
                share = 1.0                                   # tightening ahead: outside
            target = -np.sign(k0) * room * share              # outside of a right bend is left (-)
        self.we_target = float(target)
        dt = 0.0 if self._we_t is None else max(t - self._we_t, 0.0)
        self._we_t = t
        step = c.we_rate * dt
        self.we_offset += float(np.clip(target - self.we_offset, -step, step))
        return self.we_offset, max(w_m, 1e-3)
