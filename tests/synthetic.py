"""Synthetic test frames: a dark road with a white dashed center line and
solid white edge lines, drawn top-down and then projected into a camera
frame through the same ROI, so we know the true lane center exactly."""

from __future__ import annotations

import cv2
import numpy as np

from mobilcar.config import Config
from mobilcar.roi import Roi

ROAD = (60, 45, 40)      # dark blue-grey (BGR)
WALL = (170, 185, 195)   # beige room
PAINT = (240, 240, 240)


def true_center(cfg: Config, y: np.ndarray | float, shift: float = 0.0, curve: float = 0.0):
    """True center-line x (bird's-eye px) at row y. curve > 0 bends right far ahead."""
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    return w / 2.0 + shift + curve * ((h - np.asarray(y, float)) / h) ** 2


def bird_road(cfg: Config, shift=0.0, curve=0.0, center=True, left=True, right=True,
              dash_len=40, gap=40, width=8, paint=PAINT, center_paint=None, road=ROAD,
              solid_center=False) -> np.ndarray:
    """center_paint: color of the center line (default: paint); solid_center:
    a solid center line instead of dashes (the simulator draws them so)."""
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    half = cfg.detector.half_lane_px
    img = np.full((h, w, 3), road, np.uint8)
    ys = np.arange(h)
    xc = true_center(cfg, ys, shift, curve)

    def draw(xs, mask_rows, color=paint):
        pts = np.column_stack([xs, ys]).astype(np.int32)
        for i in range(len(pts) - 1):
            if mask_rows[i]:
                cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), color, width)

    if center:
        rows = np.ones(h, bool) if solid_center else ((h - 1 - ys) % (dash_len + gap)) < dash_len
        draw(xc, rows, center_paint or paint)
    if left:
        draw(xc - half, np.ones(h, bool))
    if right:
        draw(xc + half, np.ones(h, bool))
    return img


def camera_frame(cfg: Config, bird: np.ndarray) -> np.ndarray:
    """Project the top-down road into a camera frame (wall around it)."""
    W, H = cfg.video.work_width, cfg.video.work_height
    roi = Roi(cfg.roi, W, H)
    frame = np.full((H, W, 3), WALL, np.uint8)
    warped = cv2.warpPerspective(bird, roi.to_frame, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(bird.shape[:2], 255, np.uint8), roi.to_frame, (W, H))
    frame[mask > 0] = warped[mask > 0]
    return frame


def make_frame(cfg: Config, **kwargs) -> np.ndarray:
    return camera_frame(cfg, bird_road(cfg, **kwargs))


def draw_cone_on_frame(
    frame: np.ndarray,
    roi: Roi,
    bird_x: float,
    bird_y: float,
    width_bird_px: float = 40.0,
    height_frame_px: int = 48,
    color: tuple[int, int, int] = (20, 85, 225),
) -> np.ndarray:
    """Draw a standing traffic cone on a camera frame whose ground-contact base
    projects to [bird_x - width/2, bird_x + width/2] at bird_y."""
    out = frame.copy()
    pts_bird = np.array(
        [[bird_x - width_bird_px / 2.0, bird_y], [bird_x + width_bird_px / 2.0, bird_y]],
        dtype=np.float32,
    )
    pts_f = roi.bird_to_frame(pts_bird)
    xl, yl = float(pts_f[0, 0]), float(pts_f[0, 1])
    xr, yr = float(pts_f[1, 0]), float(pts_f[1, 1])
    if xl > xr:
        xl, xr = xr, xl
    yb = int(round(0.5 * (yl + yr)))
    yt = max(0, yb - int(height_frame_px))
    xc = 0.5 * (xl + xr)
    top_half = max(2.0, 0.18 * (xr - xl))
    poly = np.array(
        [[xl, yb], [xr, yb], [xc + top_half, yt], [xc - top_half, yt]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(out, poly, color)
    return out


def draw_start_line_bird(bird: np.ndarray, y_center: int = 620, band_height: int = 36) -> np.ndarray:
    """Draw a horizontal checkered start/finish stripe across the bird's-eye road."""
    out = bird.copy()
    h, w = out.shape[:2]
    y0 = max(0, y_center - band_height // 2)
    y1 = min(h, y_center + band_height // 2)
    sq = max(12, band_height // 2)
    for r_idx, y in enumerate(range(y0, y1, sq)):
        for c_idx, x in enumerate(range(0, w, sq)):
            color = (240, 240, 240) if (r_idx + c_idx) % 2 == 0 else (25, 25, 25)
            out[y:min(y1, y + sq), x:min(w, x + sq)] = color
    return out


def draw_shadow_on_frame(frame: np.ndarray, y0: int, y1: int, x0: int, x1: int, factor: float = 0.45) -> np.ndarray:
    """Darken a rectangular patch on the camera frame to simulate a road shadow."""
    out = frame.copy()
    out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1].astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return out
