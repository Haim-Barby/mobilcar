"""Overlay drawing (REQ-12, REQ-13): lane center in yellow, Wheel and Speed text.

v0.2 draws the whole visible road as an indicator:
- the lane area (translucent green) between the edge lines,
- the solid edge lines (magenta) and the yellow center line along the whole
  visible road (thick where real line pixels were seen, thinner where the
  path is continued to the end of the visible road),
- the target path in curves (cyan, after hugging the inner line),
- the Pure Pursuit point (red), the far point (blue), the road's end (orange),
- "Ahead: STRAIGHT / CURVE L / CURVE R", Wheel %, Speed %,
- a small bird's-eye debug view.

v0.3 draws on the frame CROPPED to the road (about 640x160-220). The text
keeps the pixel size it had on the 360-row frame (scale from ref_height, not
from the crop height): Ahead near the top of the road, Wheel / Speed on the
road in the lower middle, cue / state at the bottom. Nothing is blacked out.
"""

from __future__ import annotations

import cv2
import numpy as np

from .controller import Command, STRAIGHT
from .lane_detector import Detection, LOST
from .roi import Roi

YELLOW = (0, 255, 255)
GREEN = (80, 255, 80)
RED = (0, 0, 255)
BLUE = (255, 120, 0)
CYAN = (255, 255, 0)
MAGENTA = (255, 0, 255)
ORANGE = (0, 140, 255)


def _poly_points(poly: np.ndarray, y_top: float, y_bottom: float, step: int = 8) -> np.ndarray:
    ys = np.arange(y_bottom, y_top - 1e-6, -step, dtype=np.float32)
    if len(ys) == 0 or ys[-1] != y_top:
        ys = np.append(ys, np.float32(y_top))
    xs = np.polyval(poly, ys).astype(np.float32)
    return np.column_stack([xs, ys])


def _draw_path(img, roi: Roi, poly, y_top, y_bottom, color, thickness):
    if y_bottom - y_top < 1:
        return
    pts = roi.bird_to_frame(_poly_points(poly, y_top, y_bottom))
    cv2.polylines(img, [pts.astype(np.int32)], False, color, thickness, cv2.LINE_AA)


def _text(img, text, org, scale, color, thick=2):
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (2, 2)):   # dark outline, same glyph width
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def lane_borders(det: Detection) -> tuple[np.ndarray, np.ndarray]:
    """Left / right lane borders: the detected edge lines, or center +- half lane."""
    shift = np.array([0.0, 0.0, det.half_lane])
    left = det.left_poly if det.left_poly is not None else det.poly - shift
    right = det.right_poly if det.right_poly is not None else det.poly + shift
    return left, right


def draw_overlay(frame: np.ndarray, roi: Roi, det: Detection | None, cmd: Command | None,
                 show_birdseye: bool = True, horizon_row: int | None = None,
                 ref_height: int | None = None) -> np.ndarray:
    """ref_height = height of the full working frame (360). When the frame is
    shorter (a road crop), the crop layout is used."""
    out = frame.copy()
    h, w = out.shape[:2]
    ref = ref_height or h
    cropped = h < ref
    bh = roi.bird_size[1]
    cv2.polylines(out, [roi.outline()], True, CYAN, 1, cv2.LINE_AA)
    road_row = 0
    if cropped:   # the road end in the crop: the trapezoid top, or margin rows from the top
        road_row = int(min(roi.top_row, roi.cfg.crop_margin_px))
        cv2.line(out, (0, road_row), (w - 1, road_row), ORANGE, 1, cv2.LINE_AA)
    if horizon_row is not None and horizon_row > roi.top_row:
        xl, xr = roi.row_span(horizon_row)
        cv2.line(out, (xl, horizon_row), (xr, horizon_row), ORANGE, 1, cv2.LINE_AA)

    if det is not None and det.poly is not None:
        top = float(det.visible_top)
        bottom = float(bh - 1)
        lost = det.source == LOST
        # Lane area (translucent) along the whole visible road.
        left, right = lane_borders(det)
        poly_pts = np.vstack([_poly_points(left, top, bottom), _poly_points(right, top, bottom)[::-1]])
        area = roi.bird_to_frame(poly_pts).astype(np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [area], ORANGE if lost else (60, 220, 60))
        out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
        for p in (det.left_poly, det.right_poly):
            if p is not None:
                _draw_path(out, roi, p, top, bottom, MAGENTA, 2)
        # Yellow center line (REQ-12): thick where seen, thinner where continued.
        color = ORANGE if lost else YELLOW
        seen_top = float(max(det.support_top, top))
        _draw_path(out, roi, det.poly, seen_top, bottom, color, 6)
        _draw_path(out, roi, det.poly, top, seen_top, color, 3)

    if cmd is not None and cmd.target_poly is not None and cmd.plan is not None and cmd.plan.severity > 0:
        _draw_path(out, roi, cmd.target_poly, float(det.visible_top), float(bh - 1), CYAN, 2)
    if cmd is not None and cmd.lookahead is not None:
        p = roi.bird_to_frame(np.array([cmd.lookahead]))[0]
        cv2.circle(out, (int(p[0]), int(p[1])), 7, RED, -1, cv2.LINE_AA)
    if cmd is not None and cmd.plan is not None and det is not None and det.poly is not None:
        fy = cmd.plan.far_y
        p = roi.bird_to_frame(np.array([[np.polyval(det.poly, fy), fy]]))[0]
        cv2.circle(out, (int(p[0]), int(p[1])), 6, BLUE, -1, cv2.LINE_AA)

    if cmd is not None:                                          # REQ-13
        s = ref / 360.0
        x = int(w * 0.62)
        if cropped:
            cue_y = h - 8
            speed_y = cue_y - int(26 * s)
            wheel_y = speed_y - int(30 * s)
            ahead_y = road_row + int(22 * s)
        else:            # v0.2 layout on the full frame
            cue_y, wheel_y = h - 10, int(h * 0.50)
            speed_y, ahead_y = int(h * 0.50 + 32 * s), int(28 * s)
        _text(out, f"Wheel: {round(cmd.wheel)}%", (x, wheel_y), 0.8 * s, GREEN)
        _text(out, f"Speed: {round(cmd.speed)}%", (x, speed_y), 0.8 * s, GREEN)
        if cmd.plan is not None:
            ahead = cmd.plan.ahead
            label = f"Ahead: {ahead}" if ahead == STRAIGHT else f"Ahead: {ahead} {abs(cmd.plan.curve_deg):.0f}deg"
            _text(out, label, (10, ahead_y), 0.7 * s, GREEN if ahead == STRAIGHT else ORANGE)
        cue = det.source if det is not None else "-"
        _text(out, f"cue: {cue}  state: {cmd.state}", (10, cue_y), 0.5 * s, (255, 255, 255), 1)

    if show_birdseye and det is not None and det.white_mask is not None:
        ih = int(min(ref * 0.45, h * 0.75)) if cropped else int(h * 0.45)
        iw = max(1, int(ih * roi.bird_size[0] / roi.bird_size[1]))
        bird = cv2.cvtColor(det.edge_mask // 3 + det.white_mask // 3 * 2, cv2.COLOR_GRAY2BGR)
        if det.visible_top > 0:
            cv2.line(bird, (0, det.visible_top), (bird.shape[1] - 1, det.visible_top), ORANGE, 3)
        if det.poly is not None:
            pts = _poly_points(det.poly, float(det.visible_top), float(bh - 1)).astype(np.int32)
            cv2.polylines(bird, [pts], False, YELLOW, 4)
        if cmd is not None and cmd.target_poly is not None and cmd.plan is not None and cmd.plan.severity > 0:
            pts = _poly_points(cmd.target_poly, float(det.visible_top), float(bh - 1)).astype(np.int32)
            cv2.polylines(bird, [pts], False, CYAN, 3)
        if cmd is not None and cmd.lookahead is not None:
            cv2.circle(bird, (int(cmd.lookahead[0]), int(cmd.lookahead[1])), 10, RED, -1)
        bird = cv2.resize(bird, (iw, ih))
        out[0:ih, w - iw:w] = bird
        cv2.rectangle(out, (w - iw, 0), (w - 1, ih - 1), CYAN, 1)
    return out
