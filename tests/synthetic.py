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
