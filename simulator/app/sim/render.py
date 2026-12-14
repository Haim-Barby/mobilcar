"""FPV renderer for the full-render sim mode (S8): top-down texture -> camera image.

The camera is the same flat-ground pinhole `CameraModel` the BEV path inverts
(app/vision/camera_model.py), built in METRES for the run's car: pitch from the
detector's vanishing row, focal length from the car's (randomised) hfov, and the
height that makes one lane `lane_w_m` wide match the detector's width slope k.
So a straight lane renders exactly where the detector's width model expects it,
and the bypass (which uses the same geometry analytically) and the full render
see the same road.

One frame = one homography: texture px -> world (m) -> camera ground (X right,
Z forward) -> image px, applied with `cv2.warpPerspective` to the rows below the
horizon only. Rows above it get a static room backdrop.

Image effects, per run (`RenderEffects`): blur sigma, gamma, a slowly drifting
exposure gain, sensor noise from a pre-drawn bank, pitch jitter (bumps move the
horizon row; the real videos show up to 60 px, `pitch_jitter_px` is the s.d. of an
AR(1) process) and motion blur (the mean of `blur_poses` renders spread over the
shutter time along the car's motion: near rows smear by many px, far rows barely). Camera yaw is not
modelled.

Micro car (S14b, a car profile with a measured camera: `CarParams.cam_height_m` > 0, car_real.yaml):
the hand-drawn paper mat (`track_gen.render_paper`) seen through the MEASURED camera instead of the
detector-derived one: height `cam_height_m`, horizon row `cam_vp_y` (pitch from the calibrated focal
length), principal point and the fisheye lens of the S13b checkerboard calibration (findings §10,
`data/raw/s13a/calib12_result.json`: fx 573.6 / cx 628.1 / cy 338.1 at 720p, k1-k4 0.1682 -0.0276
-0.0202 0.0097, 113 deg HFOV). The polynomial k1 -0.17 fit folds back before the bottom corners
(r_d max ~1.24 < 1.30), so the fisheye fit renders the lens. The car's drawn `hfov_deg` (a pinhole
stand-in around 98 deg) scales the focal length around the calibrated one. One frame = per-pixel
lens undistortion (static) + the pose homography, sampled with `cv2.remap` from a texture pyramid
chosen per pixel by its ground footprint (the far rows look 0.7 m ahead at ~2.5 mm a pixel; one
texture level would alias the 3-5 mm lines there). The big-car path above is unchanged (Gate 2b,
golden test). S14i: the micro car's default image effects are `RenderEffects.micro()`, measured on the
S13b frames (the S8 defaults come from the 1080p big-car videos).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from app.sim.track_gen import Track, render_paper, render_topdown
from app.sim.vehicle import CarParams
from app.vision.camera_model import CameraModel
from app.vision.lane_detector import DetectorConfig


@dataclass(frozen=True)
class RenderEffects:
    blur_sigma: tuple = (0.6, 1.3)       # px, uniform per run
    gamma: tuple = (0.8, 1.25)           # per run
    gain_sd: float = 0.10                # exposure gain s.d. (AR(1), tau 1 s)
    noise_sd: tuple = (2.0, 7.0)         # sensor noise, grey levels, per run
    pitch_jitter_px: float = 6.0         # horizon row s.d. (AR(1), tau 0.25 s)
    exposure_s: tuple = (0.0, 0.0)       # motion blur: shutter time, uniform per run (0 = none)
    blur_poses: int = 3                  # renders averaged over the shutter time
    texture_px_per_m: float = 200.0
    micro_px_per_m: float = 2000.0       # S14b paper mat: 0.5 mm a texture px (lines 3-5 mm)

    @classmethod
    def none(cls) -> "RenderEffects":
        return cls(blur_sigma=(0.0, 0.0), gamma=(1.0, 1.0), gain_sd=0.0, noise_sd=(0.0, 0.0),
                   pitch_jitter_px=0.0, exposure_s=(0.0, 0.0))

    @classmethod
    def micro(cls) -> "RenderEffects":
        """S14i: the micro camera's effects, measured on the S13b frames vs this renderer at the same rows
        (`app.tools.s14i_image_stats`, report §10). Used by default for a car with a measured camera
        (`cam_height_m` > 0); the big car keeps the S8 defaults above.
        - blur: static real lines are as sharp as the un-blurred render on the far scan rows (210-245) and
          match an added sigma 0.3-0.6 px on the near rows (290-335) -> 0 ... 0.6;
        - gamma: real line contrast is never below the render's (0.84-0.96 vs 0.72-0.76 at rows 225-245), so
          no gamma < 1 (it lowers contrast) -> 1.0 ... 1.25;
        - gain: the auto-exposure drift in the drives (log s.d. 0.115-0.126, tau 0.9-1.0 s) above the render's
          own content variation (0.045): sqrt(0.12^2 - 0.045^2) = 0.11;
        - noise: the real paper noise (0.7-1.7 grey) is below the render's paper grain (2.3) -> none added;
        - pitch: the background's vertical shift, high-passed at 1 s, s.d. 0.84 / 1.69 px in the two drives;
        - motion blur: the edge rise grows with the frame's yaw shift like a 6-18 ms shutter (noisy fit)."""
        return cls(blur_sigma=(0.0, 0.6), gamma=(1.0, 1.25), gain_sd=0.11, noise_sd=(0.0, 0.0),
                   pitch_jitter_px=1.3, exposure_s=(0.006, 0.018))


# S14b: measured micro-car lens at proc size (640 x 360 = 720p / 2), fisheye model (calib12_result.json)
LENS_F = 573.6 / 2
LENS_CX = 628.1 / 2
LENS_CY = 338.1 / 2
LENS_K = (0.1682, -0.0276, -0.0202, 0.0097)
LENS_HFOV_NOM = 98.0     # car_real.yaml hfov_deg nominal: the draw scales LENS_F by tan(49 deg) / tan(hfov / 2)
PYR_LEVELS = 4


def fisheye_undistort_grid(w: int, h: int, f: float, cx: float, cy: float, k=LENS_K) -> tuple[np.ndarray, np.ndarray]:
    """Undistorted pinhole pixel (same f, cx, cy) of every pixel of a w x h fisheye image:
    r_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8), r_u = tan theta (OpenCV's
    fisheye model), inverted with a monotonic lookup table."""
    th = np.linspace(0.0, 1.45, 4000)
    t2 = th * th
    rd = th * (1 + k[0] * t2 + k[1] * t2 ** 2 + k[2] * t2 ** 3 + k[3] * t2 ** 4)
    if np.any(np.diff(rd) <= 0):
        raise ValueError("fisheye model not monotonic over the table")
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xd, yd = (u - cx) / f, (v - cy) / f
    r = np.hypot(xd, yd)
    theta = np.interp(r, rd, th)
    scale = np.where(r > 1e-9, np.tan(theta) / np.maximum(r, 1e-9), 1.0)
    return cx + f * xd * scale, cy + f * yd * scale


class FpvRenderer:
    def __init__(self, track: Track, car: CarParams, det_cfg: DetectorConfig | None = None,
                 effects: RenderEffects | None = None, rng: np.random.Generator | None = None,
                 texture_seed: int | None = 0):
        self.c = det_cfg or DetectorConfig.from_yaml()
        self.micro = car.cam_height_m > 0
        self.fx = effects if effects is not None else (RenderEffects.micro() if self.micro else RenderEffects())
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.size = (self.c.proc_w, self.c.proc_h)
        if self.micro:
            self.cam0 = micro_camera(car, self.size, track.lane_w)
            tex, (lo, ppm) = render_paper(track, self.fx.micro_px_per_m, seed=texture_seed)
        else:
            self.cam0 = CameraModel.from_detector(self.c, hfov_deg=car.hfov_deg, lane_width=track.lane_w)
            tex, (lo, ppm) = render_topdown(track, self.fx.texture_px_per_m, seed=texture_seed)
        self.cam = self.cam0
        self.cam_forward = car.cam_forward_m
        self.tex = tex
        self.ppm = ppm
        h = tex.shape[0]
        # texture px (u, v) -> world (x, y): x = lo_x + u/ppm, y = lo_y + (h - v)/ppm
        self.T_t2w = np.array([[1 / ppm, 0, lo[0]], [0, -1 / ppm, lo[1] + h / ppm], [0, 0, 1]])
        self.floor = tuple(int(v) for v in np.median(tex[:4, :4].reshape(-1, 3), axis=0))
        self.backdrop = self._backdrop()
        if self.micro:
            W, H = self.size
            cm = self.cam0
            self.Uu, self.Vu = (g.astype(np.float32) for g in fisheye_undistort_grid(W, H, cm.f, cm.cx, cm.cy))
            self._vu_rowmax = self.Vu.max(axis=1)
            self.pyr = [tex]
            for _ in range(PYR_LEVELS - 1):
                self.pyr.append(cv2.pyrDown(self.pyr[-1]))
        r = self.rng
        self.blur = float(r.uniform(*self.fx.blur_sigma))
        self.exposure = float(r.uniform(*self.fx.exposure_s))
        self.gamma = float(r.uniform(*self.fx.gamma))
        self._ramp = np.arange(256) / 255.0
        nsd = float(r.uniform(*self.fx.noise_sd))
        W, H = self.size
        # grey noise (same on all channels), int16 so cv2.add saturates instead of wrapping
        self.noise_bank = ([np.repeat(r.normal(0, nsd, (H, W, 1)), 3, axis=2).astype(np.int16)
                            for _ in range(6)] if nsd > 0.5 else [])
        self.reset()

    def reset(self) -> None:
        self._gain = 0.0
        self._pitch_px = 0.0
        self._t: float | None = None
        self._k = 0

    def _backdrop(self) -> np.ndarray:
        """Room above the mat: light walls fading to a darker band at the floor line, plus a
        few dark vertical blocks (furniture, legs) so the top half is not empty."""
        W, H = self.size
        y = np.linspace(0, 1, H)[:, None, None]
        wall = np.array([205, 210, 215], np.float32) * (1 - 0.35 * y)
        img = np.broadcast_to(wall, (H, W, 3)).copy()
        rng = np.random.default_rng(1)
        for _ in range(6):
            x0 = int(rng.uniform(0, W - 40))
            w = int(rng.uniform(15, 80))
            y0 = int(rng.uniform(0.1, 0.4) * H)
            img[y0:, x0:x0 + w] = rng.uniform(40, 140, 3)
        return img.astype(np.uint8)

    def homography(self, cam: CameraModel, x: float, y: float, psi: float) -> np.ndarray:
        """Texture px -> image px for a camera at world (x, y) heading psi."""
        rx, ry = math.sin(psi), -math.cos(psi)       # right
        fx, fy = math.cos(psi), math.sin(psi)        # forward
        T_w2g = np.array([[rx, ry, -(rx * x + ry * y)], [fx, fy, -(fx * x + fy * y)], [0, 0, 1]])
        return cam.H_g2i @ T_w2g @ self.T_t2w

    def _jitter(self, t: float) -> None:
        dt = 0.0 if self._t is None else max(t - self._t, 0.0)
        self._t = t
        r, fx = self.rng, self.fx
        if fx.pitch_jitter_px > 0:
            a = math.exp(-dt / 0.25)
            self._pitch_px = a * self._pitch_px + math.sqrt(1 - a * a) * fx.pitch_jitter_px * r.normal()
            if self.micro:
                self.cam = replace(self.cam0, pitch=self.cam0.pitch - math.atan(self._pitch_px / self.cam0.f))
            else:
                y0 = self.c.vp_y + self._pitch_px
                self.cam = replace(self.cam0, pitch=math.atan2(self.cam0.cy - y0, self.cam0.f))
        if fx.gain_sd > 0:
            a = math.exp(-dt / 1.0)
            self._gain = a * self._gain + math.sqrt(1 - a * a) * fx.gain_sd * r.normal()

    def render(self, x: float, y: float, psi: float, t: float = 0.0, v: float = 0.0,
               yaw_rate: float = 0.0) -> np.ndarray:
        """BGR proc-size frame from the camera pose (world metres, heading psi). With an
        exposure time, `v` (m/s) and `yaw_rate` (rad/s, CCW) smear it over the shutter."""
        self._jitter(t)
        W, H = self.size
        cam = self.cam
        if self.micro:
            # first row where some pixel's undistorted ray is safely below the horizon
            rows = np.nonzero(self._vu_rowmax > cam.horizon_y + 1.5)[0]
            y_top = int(rows[0]) if len(rows) else H - 1

            def warp(px, py, ppsi):
                return self._warp_micro(cam, px, py, ppsi, y_top)
        else:
            # first row safely below the horizon (Z there is far beyond the texture: floor colour)
            y_top = int(min(max(math.ceil(cam.horizon_y + 2), 0), H - 1))
            shift = np.array([[1, 0, 0], [0, 1, -y_top], [0, 0, 1]])

            def warp(px, py, ppsi):
                return cv2.warpPerspective(self.tex, shift @ self.homography(cam, px, py, ppsi), (W, H - y_top),
                                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=self.floor)

        out = self.backdrop.copy()
        n = self.fx.blur_poses
        if self.exposure > 0 and abs(v) > 0.05 and n > 1:
            acc = np.zeros((H - y_top, W, 3), np.float32)
            for k in range(n):           # poses back along the motion, shutter closes at t
                dt = self.exposure * k / (n - 1)
                pk = psi - yaw_rate * dt
                acc += warp(x - v * dt * math.cos(psi - yaw_rate * dt / 2),
                            y - v * dt * math.sin(psi - yaw_rate * dt / 2), pk)
            out[y_top:] = (acc * (1.0 / n)).astype(np.uint8)
        else:
            out[y_top:] = warp(x, y, psi)
        if self.blur > 0.3:
            out = cv2.GaussianBlur(out, (0, 0), self.blur)
        if self._gain != 0.0 or self.gamma != 1.0:      # exposure gain, then gamma, as one LUT
            lut = np.clip((np.clip(self._ramp * (1.0 + self._gain), 0, 1) ** self.gamma) * 255.0, 0, 255)
            out = cv2.LUT(out, lut.astype(np.uint8))
        if self.noise_bank:
            n = self.noise_bank[self._k % len(self.noise_bank)]
            self._k += 1
            out = cv2.add(out, n, dtype=cv2.CV_8U)
        return out

    def _warp_micro(self, cam: CameraModel, x: float, y: float, psi: float, y_top: int) -> np.ndarray:
        """Rows y_top.. of the fisheye frame: undistorted ray -> ground -> texture, each pixel from the
        pyramid level matching its lateral ground footprint (texture px per image px = ppm Z / f)."""
        Uu, Vu = self.Uu[y_top:], self.Vu[y_top:]
        hor = cam.horizon_y
        valid = Vu > hor + 1.5
        Hinv = np.linalg.inv(self.homography(cam, x, y, psi))
        den = Hinv[2, 0] * Uu + Hinv[2, 1] * Vu + Hinv[2, 2]
        mx = ((Hinv[0, 0] * Uu + Hinv[0, 1] * Vu + Hinv[0, 2]) / den).astype(np.float32)
        my = ((Hinv[1, 0] * Uu + Hinv[1, 1] * Vu + Hinv[1, 2]) / den).astype(np.float32)
        z = cam.f * cam.height / np.maximum(Vu - hor, 1e-3)              # forward distance, m (pitch ~5 deg)
        fp = self.ppm * z / cam.f
        lev = np.clip(np.floor(np.log2(np.maximum(fp, 1.0))), 0, PYR_LEVELS - 1).astype(np.int8)
        lev[~valid] = -1
        out = self.backdrop[y_top:].copy()
        for L in range(PYR_LEVELS):
            m = lev == L
            if not m.any():
                continue
            r = np.nonzero(m.any(axis=1))[0]
            r0, r1 = int(r[0]), int(r[-1]) + 1
            s = 1.0 / (1 << L)
            img = cv2.remap(self.pyr[L], mx[r0:r1] * s, my[r0:r1] * s, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=self.floor)
            sub = out[r0:r1]
            mm = m[r0:r1]
            sub[mm] = img[mm]
        return out

    def render_pose(self, veh, t: float = 0.0) -> np.ndarray:
        """Frame seen by a `Vehicle` (camera `cam_forward_m` ahead of the rear axle)."""
        p = veh.point(self.cam_forward)
        yaw_rate = -veh.v * math.tan(veh.delta) / veh.p.wheelbase_m    # + delta = right = clockwise
        return self.render(float(p[0]), float(p[1]), float(veh.psi), t, veh.v, yaw_rate)


def micro_camera(car: CarParams, size: tuple[int, int], lane_width: float) -> CameraModel:
    """S14b: the measured micro-car camera in METRES (undistorted pinhole part of the fisheye lens):
    calibrated principal point, focal length scaled by the car's drawn hfov, pitch from the horizon
    row `cam_vp_y` with the calibrated focal length (S13b: 4.6 deg above the horizon), height
    `cam_height_m`."""
    W, H = size
    s = W / 640.0
    f = LENS_F * s * math.tan(math.radians(LENS_HFOV_NOM) / 2) / math.tan(math.radians(car.hfov_deg) / 2)
    cy = LENS_CY * s
    pitch = math.atan2(cy - car.cam_vp_y * s, LENS_F * s)
    return CameraModel(W, H, f, LENS_CX * s, cy, pitch, car.cam_height_m, lane_width)
