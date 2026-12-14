"""Flat-ground pinhole camera: image (proc px) <-> ground plane (BEV), stage 3b.

Ground frame: origin under the camera, X to the right, Z forward along the
camera's heading (yaw is taken as 0 until S13 measures it), both in BEV units.
Camera frame: x right, y down, z along the optical axis, pitched down by
`pitch` rad, at `height` above the ground.

    ground (X, Z, 1) -> image ~ K @ M @ (X, Z, 1),
    M = [[1, 0, 0], [0, -sin p, h cos p], [0, cos p, h sin p]]

Calibration without the car (S1 numbers in real.yaml):
- pitch from the vanishing row: the horizon is at v = cy - f tan p, so
  p = atan((cy - vp_y) / f) (~0.2 deg: the camera is close to level);
- focal f from a guessed horizontal FOV (car.yaml hfov 120 deg, range 95-145);
- scale from the lane width: on flat ground the width of a lane of W units in
  px is exactly linear in the row, w(y) = (W cos p / h) * (y - y_horizon), so
  S1's k = 2.47 gives h = W cos p / k. With the physical width unknown, W = 1
  and BEV is in LANE WIDTHS (one lane = centre line to edge line).

Lateral X = (x - cx) * h / (y - y_h) * (1 / cos p) does not depend on f, so the
BEV lateral error equals the image one; forward distances Z (and so heading
and curvature) scale with f, i.e. with the FOV guess. Lens distortion and yaw
wait for S13.

Per-frame pitch: the detector re-fits w(y) = a (y - y0) on every frame where it
matches two lines (bumps and pitch move y0 by up to 60 px, the width by up to
40%). `with_width_model(a, y0)` builds the camera that frame implies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

DEFAULT_HFOV_DEG = 120.0   # car.yaml nominal (guess)
# S13b lens calibration (findings §10, data/raw/s13a/calib12_result.json, fisheye fit): principal point
# row as a fraction of the image height (338.1 / 720: 22 px above the centre at 720p).
MEASURED_CY_FRAC = 338.1 / 720.0


@dataclass(frozen=True)
class CameraModel:
    proc_w: int
    proc_h: int
    f: float                 # focal length, proc px
    cx: float                # principal point = the car's centre column (yaw 0)
    cy: float
    pitch: float             # rad, + = looking down
    height: float            # camera height above the ground, BEV units
    lane_width: float = 1.0  # one lane in BEV units (1.0 = lane-width units; metres once measured)

    # ---------- construction ----------
    @classmethod
    def from_detector(cls, det_cfg, hfov_deg: float = DEFAULT_HFOV_DEG,
                      lane_width: float = 1.0) -> "CameraModel":
        """Nominal camera from the detector geometry (real.yaml VP row and width slope k)."""
        w, h = det_cfg.proc_w, det_cfg.proc_h
        f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        base = cls(w, h, f, w / 2.0, h / 2.0, 0.0, 1.0, lane_width)
        return base.with_width_model(det_cfg.k_width, det_cfg.vp_y)

    @classmethod
    def from_car(cls, car, det_cfg) -> "CameraModel":
        """S14b: the BEV camera of a car profile with a MEASURED camera (`cam_height_m` > 0,
        car_real.yaml) instead of the detector's width slope: pinhole stand-in focal length from the
        profile's `hfov_deg` (the bypass's), the calibrated principal-point row, pitch from the
        measured horizon `cam_vp_y`, height `cam_height_m / lane_w_m` in LANE WIDTHS (BEV units)."""
        w, h = det_cfg.proc_w, det_cfg.proc_h
        f = (w / 2.0) / math.tan(math.radians(car.hfov_deg) / 2.0)
        cy = MEASURED_CY_FRAC * h
        vp = car.cam_vp_y or det_cfg.vp_y
        pitch = math.atan2(cy - vp, f)
        return cls(w, h, f, w / 2.0, cy, pitch, car.cam_height_m / car.lane_w_m, 1.0)

    def with_width_model(self, a: float, y0: float) -> "CameraModel":
        """Camera implied by a width line w(y) = a (y - y0) in px: y0 is the horizon row
        (pitch) and a = W cos p / h (height)."""
        pitch = math.atan2(self.cy - y0, self.f)
        height = self.lane_width * math.cos(pitch) / max(a, 1e-6)
        return replace(self, pitch=pitch, height=height)

    # ---------- geometry ----------
    @property
    def horizon_y(self) -> float:
        return self.cy - self.f * math.tan(self.pitch)

    @property
    def width_slope(self) -> float:
        """k in w(y) = k (y - horizon_y), px per px, for one lane."""
        return self.lane_width * math.cos(self.pitch) / self.height

    def width_px(self, y):
        return self.width_slope * (np.asarray(y, float) - self.horizon_y)

    @property
    def H_g2i(self) -> np.ndarray:
        s, c, h = math.sin(self.pitch), math.cos(self.pitch), self.height
        K = np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]])
        M = np.array([[1.0, 0.0, 0.0], [0.0, -s, h * c], [0.0, c, h * s]])
        return K @ M

    @property
    def H_i2g(self) -> np.ndarray:
        return np.linalg.inv(self.H_g2i)

    def to_ground(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Image px -> ground (X, Z). Rows at or above the horizon give Z <= 0 / inf: callers
        only pass rows of the road mat, which is below it."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        H = self.H_i2g
        u = H[0, 0] * x + H[0, 1] * y + H[0, 2]
        v = H[1, 0] * x + H[1, 1] * y + H[1, 2]
        w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        return u / w, v / w

    def to_image(self, X, Z) -> tuple[np.ndarray, np.ndarray]:
        X, Z = np.asarray(X, float), np.asarray(Z, float)
        H = self.H_g2i
        u = H[0, 0] * X + H[0, 1] * Z + H[0, 2]
        v = H[1, 0] * X + H[1, 1] * Z + H[1, 2]
        w = H[2, 0] * X + H[2, 1] * Z + H[2, 2]
        return u / w, v / w

    def z_of_row(self, y):
        """Forward distance of image row y on the camera's centre column."""
        return self.to_ground(np.full_like(np.asarray(y, float), self.cx), y)[1]
