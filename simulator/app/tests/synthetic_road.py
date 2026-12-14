"""Draw simple synthetic road frames for detector and filter unit tests."""
from __future__ import annotations

import cv2
import numpy as np

from app.vision.lane_detector import DetectorConfig

ASPHALT = (70, 50, 40)      # BGR, inside the real.yaml asphalt HSV range
OFFROAD = (120, 180, 200)   # beige
WHITE = (240, 240, 240)


def road_frame(cfg: DetectorConfig, centre_shift: float = 0.0, slope: float = 0.0,
               lines: tuple[bool, bool, bool] = (True, True, True), size: tuple[int, int] | None = None,
               dash_period: int = 24) -> tuple[np.ndarray, callable]:
    """Straight road through the vanishing point. `centre_shift` moves the road centre at the
    near row by that many lane widths (+ = right). Returns the frame and true centre x(y)."""
    W, H = cfg.proc_w, cfg.proc_h
    vx, vy, k = cfg.vp_x, cfg.vp_y, cfg.k_width
    s = slope + centre_shift * k            # centre: x = vx + s * (y - vy)

    def centre(y):
        return vx + s * (np.asarray(y, float) - vy)

    img = np.full((H, W, 3), OFFROAD, np.uint8)
    top = int(vy) + 4
    ys = np.arange(top, H)
    w = k * (ys - vy)
    left, right = centre(ys) - w, centre(ys) + w
    poly = np.concatenate([np.column_stack([left, ys]), np.column_stack([right, ys])[::-1]])
    cv2.fillPoly(img, [poly.astype(np.int32)], ASPHALT)
    for on, off in zip(lines, (-1.0, 0.0, 1.0)):
        if not on:
            continue
        for y, wy in zip(ys, w):
            if off == 0.0 and (y // dash_period) % 2:
                continue
            x = centre(y) + off * wy
            half = max(1.0, 0.03 * wy)
            cv2.line(img, (int(round(x - half)), int(y)), (int(round(x + half)), int(y)), WHITE, 1)
    if size is not None:
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    return img, centre


PAPER = (235, 238, 240)     # BGR, white paper mat (S9c)
MARKER = (25, 25, 25)       # black marker line
WOOD = (60, 95, 140)        # brown wood floor around the mat


def paper_frame(cfg: DetectorConfig, centre_shift: float = 0.0, k_scale: float = 1.0,
                lines: tuple[bool, bool, bool] = (True, True, True), margin: float = 0.4,
                dash_period: int = 24) -> tuple[np.ndarray, callable]:
    """Hand-drawn race mat (S9c): white paper on a wood floor, black lines, a white margin of
    `margin` lane widths outside each edge line. `k_scale` scales the lane width against
    cfg.k_width (a different camera height). Returns the frame and true centre x(y)."""
    W, H = cfg.proc_w, cfg.proc_h
    vx, vy, k = cfg.vp_x, cfg.vp_y, cfg.k_width * k_scale
    s = centre_shift * k

    def centre(y):
        return vx + s * (np.asarray(y, float) - vy)

    img = np.full((H, W, 3), WOOD, np.uint8)
    top = int(vy) + 4
    ys = np.arange(top, H)
    w = k * (ys - vy)
    m = (1.0 + margin) * w
    poly = np.concatenate([np.column_stack([centre(ys) - m, ys]), np.column_stack([centre(ys) + m, ys])[::-1]])
    cv2.fillPoly(img, [poly.astype(np.int32)], PAPER)
    for on, off in zip(lines, (-1.0, 0.0, 1.0)):
        if not on:
            continue
        for y, wy in zip(ys, w):
            if off == 0.0 and (y // dash_period) % 2:
                continue
            x = centre(y) + off * wy
            half = max(1.0, 0.03 * wy)
            cv2.line(img, (int(round(x - half)), int(y)), (int(round(x + half)), int(y)), MARKER, 1)
    return img, centre


def paper_hairpin_frame(cfg: DetectorConfig, radius: float = 1.5, lead: float = 0.9, x0: float = -0.2,
                        dash_len: float = 0.3, gap_len: float | None = None,
                        thick: int = 3, k_scale: float = 1.0) -> tuple[np.ndarray, callable]:
    """Hand-drawn paper mat with a right hairpin (S9d), drawn on the GROUND through the nominal
    camera (CameraModel.from_detector): a straight lead-in of `lead` lane widths with the road
    centre at X = `x0`, then a half circle of `radius` lane widths. Black edges at +-1 lane width
    (solid), dashed centre (`dash_len` on, `gap_len` off, default = dash_len). Low camera, so
    the solid outer edge runs across many scan rows while the dashes cover few; `k_scale` < 1 is
    a lower camera (the S9c clips: ~0.6). Returns the
    frame and the true centre x(y): the first crossing of row y along the road from the car."""
    from app.vision.camera_model import CameraModel
    cam = CameraModel.from_detector(cfg).with_width_model(k_scale * cfg.k_width, cfg.vp_y)
    gap_len = dash_len if gap_len is None else gap_len
    W, H = cfg.proc_w, cfg.proc_h
    img = np.full((H, W, 3), WOOD, np.uint8)
    img[int(cam.horizon_y) + 3:] = PAPER

    def path(off: float, n: int = 4000):
        """Ground points (X, Z) and arc length along the centre, line offset `off` (+ = left)."""
        s = np.linspace(0.0, lead + np.pi * radius, n)
        th = np.clip((s - lead) / radius, 0.0, np.pi)
        r = radius + off
        X = np.where(s <= lead, x0 - off, x0 + radius - r * np.cos(th))
        Z = np.where(s <= lead, s, lead + r * np.sin(th))
        return X, Z, s

    def draw(X, Z):
        ok = Z > 0.15
        x, y = cam.to_image(X[ok], Z[ok])
        pts = np.column_stack([x, y]).round().astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(img, [pts], False, MARKER, thick)

    for off in (1.0, -1.0):
        draw(*path(off)[:2])
    X, Z, s = path(0.0)
    on = (s % (dash_len + gap_len)) < dash_len
    start = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int)])) == 1)
    end = np.flatnonzero(np.diff(np.concatenate([on.astype(int), [0]])) == -1)
    for a, b in zip(start, end):
        draw(X[a:b + 1], Z[a:b + 1])
    vis = Z > 0.15
    cx, cy = cam.to_image(X[vis], Z[vis])

    def centre(y):
        out = []
        for yy in np.atleast_1d(np.asarray(y, float)):
            hit = cy <= yy                          # first point at or beyond row yy
            if not hit.any() or yy > cy[0]:
                out.append(np.nan)                  # the visible road never crosses this row
                continue
            i = int(np.argmax(hit))
            out.append(np.interp(yy, [cy[i], cy[max(i - 1, 0)]], [cx[i], cx[max(i - 1, 0)]]))
        return np.array(out)

    centre.polyline = np.column_stack([cx, cy])     # the whole visible centre, image px
    return img, centre
