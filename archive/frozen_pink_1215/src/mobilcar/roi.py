"""Region of interest (REQ-03).

The road ahead is a trapezoid in the camera image (near = wide, far = narrow).
We warp that trapezoid to a rectangle - a "bird's-eye" (top-down) view - so
that the lane lines become roughly parallel and easy to measure. Everything
outside the trapezoid (room, furniture, people) is thrown away.

v0.2: the trapezoid reaches close to the horizon, so the far road is seen too.
Because the camera tilts a lot (the horizon moves between ~45% and ~80% of the
frame height), the road's far end is found in every frame (find_horizon) and
everything above it is blanked before the warp.

v0.4 (fixed crop): every frame is cut at ONE fixed row, crop_margin_px above
the trapezoid top (crop_row). Nothing above the trapezoid top is ever used by
the detector, so the cut loses nothing for driving; it costs no computation
(a numpy slice), every frame has the same size, and the trapezoid - and so the
bird's-eye scale - is the same in every frame. It replaces the v0.3 per-frame
road-end crop (git history: commit ea2f750).
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import RoiConfig


def road_like(frame_bgr: np.ndarray) -> np.ndarray:
    """Pixels that look like the track mat: dark, or blue (OpenCV hue 100-130)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (v <= 60) | ((h >= 100) & (h <= 130) & (s >= 30) & (v <= 170))


def road_like_adaptive(frame_bgr: np.ndarray, cfg: RoiConfig) -> np.ndarray:
    """Pixels that look like the road right in front of the car (v0.5).
    The reference is the median brightness / saturation of the bottom rows,
    middle half of the width; a pixel is road if it is within horizon_tol_v
    and horizon_tol_s of it. Works by contrast, so it does not depend on the
    road color: the dark blue mat, grey asphalt in the simulator."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    rows = max(1, int(h * 0.15))
    ref = hsv[h - rows:, w // 4: 3 * w // 4].reshape(-1, 3)
    s_ref, v_ref = np.median(ref[:, 1]), np.median(ref[:, 2])
    s, v = hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    return (np.abs(v - v_ref) <= cfg.horizon_tol_v) & (np.abs(s - s_ref) <= cfg.horizon_tol_s)


def trapezoid_vp(cfg: RoiConfig) -> tuple[float, float]:
    """(x, y) fractions where the trapezoid's side lines meet: the vanishing
    point of a straight road for the camera the trapezoid was set for."""
    dl = (cfg.bottom_left_x - cfg.top_left_x) / (cfg.bottom_y - cfg.top_y)
    dr = (cfg.bottom_right_x - cfg.top_right_x) / (cfg.bottom_y - cfg.top_y)
    vy = cfg.top_y + (cfg.top_right_x - cfg.top_left_x) / (dl - dr)
    return cfg.top_left_x + (vy - cfg.top_y) * dl, vy


def move_trapezoid_to_vp(cfg: RoiConfig, vx: float, vy: float,
                         top_gap: float | None = None) -> None:
    """Move the trapezoid (in place) so its sides meet at another vanishing
    point, with the same side angles and the same gap from the vanishing point
    to the top edge unless top_gap is given. For another camera (the
    simulator's) whose horizon is at another row: a trapezoid top too close to
    the horizon stretches the far road and turns straight lines into curves."""
    dl = (cfg.bottom_left_x - cfg.top_left_x) / (cfg.bottom_y - cfg.top_y)
    dr = (cfg.bottom_right_x - cfg.top_right_x) / (cfg.bottom_y - cfg.top_y)
    _, old_vy = trapezoid_vp(cfg)
    gap = cfg.top_y - old_vy if top_gap is None else top_gap
    cfg.top_y = vy + gap
    cfg.top_left_x, cfg.top_right_x = vx + gap * dl, vx + gap * dr
    cfg.bottom_left_x = vx + (cfg.bottom_y - vy) * dl
    cfg.bottom_right_x = vx + (cfg.bottom_y - vy) * dr


def widen_trapezoid(cfg: RoiConfig, k: float) -> None:
    """Widen the trapezoid (in place) by k around its vanishing point: the
    bird's-eye view then covers k times more ground to the sides, so a lane
    that is k times wider (in bird's-eye px) comes out at the usual width."""
    vx, _ = trapezoid_vp(cfg)
    for name in ("top_left_x", "top_right_x", "bottom_left_x", "bottom_right_x"):
        setattr(cfg, name, vx + (getattr(cfg, name) - vx) * k)


def crop_row(cfg: RoiConfig, frame_height: int) -> int:
    """First row kept by the fixed crop: crop_margin_px above the trapezoid top
    (0 = no crop, when crop_enabled is false). One more row is kept if needed
    so the crop height is even: the mp4 encoder needs even sizes, and an odd
    height would be scaled by one row."""
    if not cfg.crop_enabled:
        return 0
    y0 = max(0, int(round(cfg.top_y * frame_height)) - int(cfg.crop_margin_px))
    if (frame_height - y0) % 2:
        y0 = max(0, y0 - 1)
    return y0


class Roi:
    def __init__(self, cfg: RoiConfig, frame_width: int, frame_height: int,
                 src: np.ndarray | None = None):
        self.cfg = cfg
        w, h = frame_width, frame_height
        self.frame_size = (w, h)
        self.bird_size = (cfg.bird_width, cfg.bird_height)
        # Corners in the camera frame: top-left, top-right, bottom-right, bottom-left.
        if src is None:
            src = np.float32([
                [cfg.top_left_x * w, cfg.top_y * h],
                [cfg.top_right_x * w, cfg.top_y * h],
                [cfg.bottom_right_x * w, cfg.bottom_y * h],
                [cfg.bottom_left_x * w, cfg.bottom_y * h],
            ])
        self.src = np.float32(src)
        bw, bh = self.bird_size
        self.dst = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
        self.to_bird = cv2.getPerspectiveTransform(self.src, self.dst)
        self.to_frame = cv2.getPerspectiveTransform(self.dst, self.src)
        self.top_row = int(round(float(self.src[0, 1])))
        self.bottom_row = min(int(round(float(self.src[2, 1]))), h) - 1

    @classmethod
    def cropped(cls, cfg: RoiConfig, frame_width: int, frame_height: int) -> "Roi":
        """The configured trapezoid in the coordinates of the fixed crop
        frame[crop_row:] (the same trapezoid as the full frame, moved up)."""
        y0 = crop_row(cfg, frame_height)
        full = cls(cfg, frame_width, frame_height)
        return cls(cfg, frame_width, frame_height - y0, full.src - np.float32([0, y0]))

    # ---------------- horizon ----------------
    def row_span(self, y: float) -> tuple[int, int]:
        """x range of the trapezoid at frame row y (clipped to the frame)."""
        (tlx, ty), (trx, _), (brx, by), (blx, _) = self.src
        t = 0.0 if by == ty else (y - ty) / (by - ty)
        xl = tlx + t * (blx - tlx)
        xr = trx + t * (brx - trx)
        w = self.frame_size[0]
        return max(0, int(xl)), min(w, int(xr) + 1)

    def find_horizon(self, frame: np.ndarray) -> int:
        """Frame row where the road ends (scan up from the bottom of the ROI).
        Returns the top row of the ROI if the road reaches it."""
        if not self.cfg.horizon_auto:
            return self.top_row
        road = road_like(frame)
        if self.cfg.horizon_adaptive:
            road = road | road_like_adaptive(frame, self.cfg)
        run = 0
        for y in range(self.bottom_row, self.top_row - 1, -1):
            xl, xr = self.row_span(y)
            frac = float(road[y, xl:xr].mean()) if xr > xl else 0.0
            if frac < self.cfg.horizon_road_frac:
                run += 1
                if run >= self.cfg.horizon_run_rows:
                    return min(self.bottom_row, y + run - 1 - self.cfg.horizon_margin_px)
            else:
                run = 0
        return self.top_row

    def visible_top_bird(self, horizon_row: int) -> int:
        """Bird's-eye row that matches the frame row of the horizon."""
        if horizon_row <= self.top_row:
            return 0
        xl, xr = self.row_span(horizon_row)
        p = cv2.perspectiveTransform(np.float32([[[(xl + xr) / 2.0, horizon_row]]]), self.to_bird)[0, 0]
        return int(np.clip(round(p[1]), 0, self.bird_size[1] - 1))

    # ---------------- warp ----------------
    def warp(self, frame: np.ndarray, horizon_row: int | None = None) -> np.ndarray:
        """Camera frame -> bird's-eye image of the trapezoid only. Rows above
        horizon_row (if given) are blanked first."""
        if horizon_row is not None and horizon_row > self.top_row:
            frame = frame.copy()
            frame[:horizon_row] = 0
        return cv2.warpPerspective(frame, self.to_bird, self.bird_size, flags=cv2.INTER_LINEAR)

    def bird_to_frame(self, points: np.ndarray) -> np.ndarray:
        """Convert Nx2 bird's-eye points to camera-frame points."""
        if len(points) == 0:
            return np.zeros((0, 2), np.float32)
        pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.to_frame).reshape(-1, 2)

    def frame_to_bird(self, points: np.ndarray) -> np.ndarray:
        """Convert Nx2 camera-frame points (ground plane) to bird's-eye points."""
        if len(points) == 0:
            return np.zeros((0, 2), np.float32)
        pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.to_bird).reshape(-1, 2)

    def outline(self) -> np.ndarray:
        """Trapezoid corners in the camera frame (int, for drawing)."""
        return self.src.astype(np.int32)
