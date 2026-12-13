"""Bird's-eye-view lane geometry over the image-space detector (stage 3b).

The detector stays in image space; this layer maps its output to the ground
plane through `CameraModel` and returns a `LaneState` with `space="bev"`:
polynomials X(Z) in BEV units (lane widths until the physical width is known),
X to the right of the camera, Z forward.

- `BevProjector.from_detection(det)`: robust fit of the detector's raw centre
  points in BEV (same consensus fit as the image path, same inlier tolerance
  in lane widths). Used by the ground-truth check and the sanity check.
- `BevProjector.from_state(state)`: converts the FILTERED image state (sampled
  at the scan rows) to BEV, which is what the Pure Pursuit controller drives on:
  the filter's hold / coast behaviour carries over unchanged.
- `sanity_check(det)`: are the lines the detector saw parallel in BEV, a
  constant distance apart and about one lane width apart, each on its own side?
  This is what a wrong pitch, a wrong width model or a bad detection (a line
  taken for its neighbour) breaks. "Parallel" means offset curves, so it holds
  on bends too (S8b): one line of a pair is the reference (a quadratic when its
  points support one), and the other line's points are measured by their signed
  normal distance to it. Frames with fewer than two usable lines are
  "untestable" (None), not failures.

Sign conventions match the image `LaneState`: lateral_err + = road centre to the
right, heading_err + = the centre line bends right going forward, curvature +
= bending right; curvature_ahead is curvature * lane width (dimensionless).
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import yaml

from app.vision.camera_model import CameraModel
from app.vision.lane_detector import Detection, DetectorConfig, OFFSETS, fit_degree, robust_polyfit
from app.vision.lane_state import LaneState


@dataclass(frozen=True)
class SanityConfig:
    min_pts: int = 3            # points per line to use it
    min_overlap: float = 0.5    # lane widths of common Z range two lines need
    max_angle: float = 0.15     # rad: rate at which the normal gap changes along the reference (not parallel)
    max_width_change: float = 0.2   # change of the normal gap over the overlap / expected separation
    max_width_err: float = 0.3      # |median normal gap - expected| / expected (about one lane apart, right side)
    # S8b: curved reference only when the points support it (no quadratic through a few close points)
    quad_min_pts: int = 5       # points on the reference line ...
    quad_min_span: float = 0.8  # ... over this Z span (lane widths); otherwise a straight reference
    max_ref_kappa: float = 1.5  # |curvature| * lane width above this is an overfit: straight reference instead
    # S9b: on bends the angle / width-change limits failed ~31 % of frames with CORRECT labels
    # (s9_tuned: mislabel rate 9.6 % on failed bend frames vs 12.0 % on passed ones, so no
    # information), while bend mislabels have small angle / width change. The limits grow with
    # the reference line's |curvature| * lane width (0 = the S8b fixed limits).
    bend_angle_gain: float = 0.0    # rad per unit |kappa * W|
    bend_wchange_gain: float = 0.0  # fraction per unit |kappa * W|

    @classmethod
    def from_yaml(cls, path: Path | str) -> "SanityConfig":
        """The `sanity:` section of a combined controller file (tuned.yaml); defaults if absent."""
        data = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("sanity") or {}
        names = {f.name: f.type for f in fields(cls)}
        unknown = set(data) - set(names)
        if unknown:
            raise ValueError(f"unknown sanity config keys: {sorted(unknown)}")
        return replace(cls(), **{k: (int(v) if names[k] in ("int", int) else float(v)) for k, v in data.items()})

    def judge(self, s: "Sanity") -> bool | None:
        """Pass / fail of measured pair statistics under these limits (None stays None)."""
        if s.ok is None:
            return None
        k = abs(s.kappa)
        return bool(s.angle <= self.max_angle + self.bend_angle_gain * k
                    and s.width_change <= self.max_width_change + self.bend_wchange_gain * k
                    and s.width_err <= self.max_width_err)


@dataclass(frozen=True)
class Sanity:
    ok: bool | None             # None: fewer than two usable lines, not testable
    angle: float = 0.0          # worst pair, rad
    width_change: float = 0.0   # worst pair, fraction
    width_err: float = 0.0      # worst pair, fraction
    kappa: float = 0.0          # largest |curvature| * lane width of a pair's reference line (S9b)


def _poly_stats(p: np.ndarray, z: float) -> tuple[float, float, float]:
    d1 = np.polyder(p)
    d2 = np.polyder(d1)
    s = float(np.polyval(d1, z))
    k = float(np.polyval(d2, z)) / (1.0 + s * s) ** 1.5 if len(d2) else 0.0
    return float(np.polyval(p, z)), s, k


class BevProjector:
    def __init__(self, det_cfg: DetectorConfig, cam: CameraModel | None = None,
                 per_frame_pitch: bool = True, sanity: SanityConfig | None = None,
                 pitch_alpha: float = 0.3):
        self.dc = det_cfg
        self.cam = cam or CameraModel.from_detector(det_cfg)
        self.per_frame_pitch = per_frame_pitch
        self.pitch_alpha = pitch_alpha
        self._wm: np.ndarray | None = None      # smoothed width model (a, y0) for filtered states
        self.sc = sanity or SanityConfig()
        c = det_cfg
        self.sample_rows = np.linspace(c.scan_bottom * c.proc_h, c.scan_top * c.proc_h, 8)
        self.rows3 = np.array([c.near_row, c.mid_row, c.far_row], float)

    @staticmethod
    def _frame_wm(det: Detection | None) -> tuple[float, float] | None:
        """The frame's width model for the camera: the ground-corrected one when there is one
        (S8b: the horizontal one biased the pitch on bends), else the detector's."""
        if det is None:
            return None
        wm = det.ground_width_model or det.width_model
        return wm if wm[0] > 0 else None

    def camera_for(self, det: Detection | None) -> CameraModel:
        """The camera this one frame implies (its own width model), or the nominal one."""
        wm = self._frame_wm(det)
        if self.per_frame_pitch and wm is not None:
            return self.cam.with_width_model(*wm)
        return self.cam

    def reset(self) -> None:
        self._wm = None

    def tracked_camera(self, det: Detection | None) -> CameraModel:
        """Camera for the filtered state: the per-frame width model smoothed with the same
        kind of exponential average the filter uses, so pitch does not jump frame to frame."""
        if not self.per_frame_pitch:
            return self.cam
        if self._frame_wm(det) is not None:
            wm = np.array(self._frame_wm(det), float)
            self._wm = wm if self._wm is None else self._wm + self.pitch_alpha * (wm - self._wm)
        return self.cam if self._wm is None else self.cam.with_width_model(*self._wm)

    # ---------- LaneState in BEV ----------
    def _describe(self, img: LaneState, cam: CameraModel, cpoly, lpoly, rpoly) -> LaneState:
        z3 = cam.z_of_row(self.rows3)
        W = cam.lane_width
        x0, s0, _ = _poly_stats(cpoly, z3[0])
        kap = np.array([_poly_stats(cpoly, z)[2] * W for z in z3])
        return replace(img, center_poly=cpoly, left_poly=lpoly, right_poly=rpoly, lane_width=W,
                       lateral_err=x0 / W, heading_err=float(np.arctan(s0)), curvature_ahead=kap,
                       space="bev")

    def _fit_line(self, y, x, cam: CameraModel, deg: int) -> np.ndarray:
        X, Z = cam.to_ground(x, y)
        return np.polyfit(Z, X, deg)

    def from_state(self, state: LaneState | None, det: Detection | None = None) -> LaneState | None:
        """Filtered image-space state -> BEV state (polys re-fitted through the ground plane)."""
        if state is None:
            return None
        if state.space == "bev":
            return state
        cam = self.tracked_camera(det)
        y = self.sample_rows
        cpoly = self._fit_line(y, np.polyval(state.center_poly, y), cam, 2)
        edges = [self._fit_line(y, np.polyval(p, y), cam, min(2, len(p) - 1)) if p is not None else None
                 for p in (state.left_poly, state.right_poly)]
        return self._describe(state, cam, cpoly, *edges)

    def from_detection(self, det: Detection) -> LaneState | None:
        """Raw detector points -> BEV state, robust fit in the ground plane."""
        if det.state is None or len(det.center_pts) == 0:
            return None
        cam = self.camera_for(det)
        y, x, wt = det.center_pts.T
        X, Z = cam.to_ground(x, y)
        deg = fit_degree(y)
        W = cam.lane_width
        if deg < 0:   # too little: a line parallel to the heading (the image fallback aims at the VP)
            cpoly = np.array([0.0, float(np.average(X, weights=wt))])
        else:
            cpoly = robust_polyfit(Z, X, wt, deg, np.full(len(Z), W))
        edges = []
        for i in (0, 2):
            p = det.line_pts[i]
            edges.append(self._fit_line(p[:, 0], p[:, 1], cam, 1 if np.ptp(p[:, 0]) < 60 else 2)
                         if len(p) >= 3 else None)
        return self._describe(det.state, cam, cpoly, *edges)

    # ---------- sanity check ----------
    def sanity_check(self, det: Detection | None) -> Sanity:
        if det is None or det.state is None:
            return Sanity(None)
        sc = self.sc
        cam = self.camera_for(det)
        W = cam.lane_width
        lines = []
        for off, p in zip(OFFSETS, det.line_pts):
            if len(p) < sc.min_pts:
                continue
            X, Z = cam.to_ground(p[:, 1], p[:, 0])
            if np.ptp(Z) < 1e-6:
                continue
            lines.append((off, X, Z))
        worst = Sanity(True)
        tested = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                m = self._pair(lines[i], lines[j], W)
                if m is None:
                    continue
                tested = True
                worst = Sanity(True, max(worst.angle, m[0]), max(worst.width_change, m[1]), max(worst.width_err, m[2]),
                               max(worst.kappa, m[3]))
        if not tested:
            return Sanity(None)
        return replace(worst, ok=sc.judge(worst))

    def reference_fit(self, X: np.ndarray, Z: np.ndarray, W: float) -> np.ndarray:
        """X(Z) of a reference line: quadratic only with enough points over enough Z span and a
        plausible curvature, else straight (both robust)."""
        sc = self.sc
        if len(Z) >= sc.quad_min_pts and np.ptp(Z) >= sc.quad_min_span * W:
            p = robust_polyfit(Z, X, np.ones(len(Z)), 2, np.full(len(Z), W))
            if abs(2.0 * p[0]) * W <= sc.max_ref_kappa:
                return p
        return robust_polyfit(Z, X, np.ones(len(Z)), 1, np.full(len(Z), W))

    def _pair(self, a, b, W: float) -> tuple[float, float, float, float] | None:
        """(angle, width_change, width_err, |reference curvature| * W) of one pair of lines, or None if they do not overlap.
        The reference is the line with more points (then the longer one); the other line's
        points in the common Z range are measured by their signed normal distance to it
        (+ = right), so concentric arcs of any radius pass and a swapped label fails."""
        sc = self.sc
        lo, hi = max(a[2].min(), b[2].min()), min(a[2].max(), b[2].max())
        if hi - lo < sc.min_overlap * W:
            return None
        ref, oth = sorted((a, b), key=lambda ln: (len(ln[2]), np.ptp(ln[2])), reverse=True)
        p = self.reference_fit(ref[1], ref[2], W)
        zs = np.linspace(ref[2].min() - 0.5 * W, ref[2].max() + 0.5 * W, 160)
        xs = np.polyval(p, zs)
        dx = np.polyval(np.polyder(p), zs)
        nrm = np.hypot(1.0, dx)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(zs)))])
        keep = (oth[2] >= lo) & (oth[2] <= hi)
        PX, PZ = oth[1][keep], oth[2][keep]
        k = ((PX[:, None] - xs[None, :]) ** 2 + (PZ[:, None] - zs[None, :]) ** 2).argmin(axis=1)
        d = ((PX - xs[k]) - dx[k] * (PZ - zs[k])) / nrm[k]        # onto the right-hand normal (1, -dX/dZ)
        expect = (oth[0] - ref[0]) * W
        err = abs(float(np.median(d)) - expect) / abs(expect)
        s_k = arc[k]
        if len(d) >= 2 and np.ptp(s_k) > 1e-6:
            slope = float(np.polyfit(s_k, d, 1)[0])
            change = abs(slope) * float(np.ptp(s_k)) / abs(expect)
        else:
            slope, change = 0.0, 0.0
        kap = abs(float(2.0 * p[0])) * W if len(p) == 3 else 0.0
        return abs(float(np.arctan(slope))), change, err, kap
