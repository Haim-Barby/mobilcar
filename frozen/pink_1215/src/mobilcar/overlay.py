"""Overlay drawing (REQ-12, REQ-13): lane boundaries (left/right, measured vs
estimated), lane center in yellow, actual steering path in cyan, obstacle base
segments, Wheel/Speed text, and bird's-eye debug inset."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from .controller import AVOID_NONE, AVOID_STOP, Command, STRAIGHT
from .lane_detector import Detection, LOST, polyline_offset
from .roi import Roi

if TYPE_CHECKING:
    from .obstacle_detector import Obstacle

YELLOW = (0, 255, 255)
GREEN = (80, 255, 80)
RED = (0, 0, 255)
BLUE = (255, 120, 0)
LEFT_BORDER_COLOR = (255, 180, 0)     # bright blue-cyan for left lane boundary
RIGHT_BORDER_COLOR = (255, 0, 255)    # magenta for right lane boundary
OUTER_BORDER_COLOR = (190, 190, 120)  # muted teal for adjacent outer road boundary
CYAN = (255, 255, 0)
MAGENTA = (255, 0, 255)
ORANGE = (0, 140, 255)


def _poly_points(poly: np.ndarray, y_top: float, y_bottom: float, step: int = 8) -> np.ndarray:
    ys = np.arange(y_bottom, y_top - 1e-6, -step, dtype=np.float32)
    if len(ys) == 0 or ys[-1] != y_top:
        ys = np.append(ys, np.float32(y_top))
    xs = np.polyval(poly, ys).astype(np.float32)
    return np.column_stack([xs, ys])


def _draw_path(img, roi: Roi, poly, y_top, y_bottom, color, thickness, dashed: bool = False):
    if y_bottom - y_top < 1:
        return
    pts = roi.bird_to_frame(_poly_points(poly, y_top, y_bottom)).astype(np.int32)
    if not dashed:
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
    else:
        for i in range(0, len(pts) - 1, 2):
            cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), color, thickness, cv2.LINE_AA)


def _draw_bird_path(bird, poly, y_top, y_bottom, color, thickness, dashed: bool = False):
    if y_bottom - y_top < 1:
        return
    pts = _poly_points(poly, y_top, y_bottom, step=16).astype(np.int32)
    if not dashed:
        cv2.polylines(bird, [pts], False, color, thickness, cv2.LINE_AA)
    else:
        for i in range(0, len(pts) - 1, 2):
            cv2.line(bird, tuple(pts[i]), tuple(pts[i + 1]), color, thickness, cv2.LINE_AA)


def _draw_pts_frame(img, roi: Roi, bird_pts: np.ndarray, color, thickness: int, dashed: bool = False):
    if len(bird_pts) < 2:
        return
    pts = roi.bird_to_frame(np.asarray(bird_pts, dtype=np.float32)).astype(np.int32)
    if not dashed:
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
    else:
        for i in range(0, len(pts) - 1, 2):
            cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), color, thickness, cv2.LINE_AA)


def _draw_pts_bird(bird, bird_pts: np.ndarray, color, thickness: int, dashed: bool = False):
    if len(bird_pts) < 2:
        return
    pts = np.round(bird_pts).astype(np.int32)
    if not dashed:
        cv2.polylines(bird, [pts], False, color, thickness, cv2.LINE_AA)
    else:
        for i in range(0, len(pts) - 1, 2):
            cv2.line(bird, tuple(pts[i]), tuple(pts[i + 1]), color, thickness, cv2.LINE_AA)


def _text(img, text, org, scale, color, thick=2):
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (2, 2)):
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
                 ref_height: int | None = None,
                 obstacles: list[Obstacle] | None = None) -> np.ndarray:
    """ref_height = height of the full working frame (360). When the frame is
    shorter (a road crop), the crop layout is used."""
    out = frame.copy()
    h, w = out.shape[:2]
    ref = ref_height or h
    cropped = h < ref
    bh = roi.bird_size[1]
    obs_list = obstacles or []

    cv2.polylines(out, [roi.outline()], True, CYAN, 1, cv2.LINE_AA)
    road_row = 0
    if cropped:
        road_row = int(min(roi.top_row, roi.cfg.crop_margin_px))
        cv2.line(out, (0, road_row), (w - 1, road_row), ORANGE, 1, cv2.LINE_AA)
    if horizon_row is not None and horizon_row > roi.top_row:
        xl, xr = roi.row_span(horizon_row)
        cv2.line(out, (xl, horizon_row), (xr, horizon_row), ORANGE, 1, cv2.LINE_AA)

    use_pts = det is not None and det.path_pts is not None and len(det.path_pts) >= 2
    if det is not None and det.poly is not None:
        top = float(det.visible_top)
        bottom = float(bh - 1)
        lost = det.source == LOST
        left, right = lane_borders(det)
        if use_pts:
            # Use directly traced piecewise border waypoints when measured, else perpendicular offset
            has_left_pts = det.left_pts is not None and len(det.left_pts) >= 2
            has_right_pts = det.right_pts is not None and len(det.right_pts) >= 2
            left_pts = det.left_pts if has_left_pts else polyline_offset(det.path_pts, -det.half_lane)
            right_pts = det.right_pts if has_right_pts else polyline_offset(det.path_pts, +det.half_lane)
            corridor = np.vstack([left_pts, right_pts[::-1]]).astype(np.float32)
            area = roi.bird_to_frame(corridor).astype(np.int32)
            layer = out.copy()
            cv2.fillPoly(layer, [area], ORANGE if lost else (60, 220, 60))
            out = cv2.addWeighted(layer, 0.28, out, 0.72, 0)

            # Adjacent outer road boundaries (e.g. 2-lane DonkeySim) if detected
            if det.outer_left_poly is not None:
                _draw_path(out, roi, det.outer_left_poly, top, bottom, OUTER_BORDER_COLOR, 2, dashed=False)
            if det.outer_right_poly is not None:
                _draw_path(out, roi, det.outer_right_poly, top, bottom, OUTER_BORDER_COLOR, 2, dashed=False)

            # Piecewise left & right lane borders: solid thick + waypoint markers when measured, dashed when estimated
            _draw_pts_frame(out, roi, left_pts, LEFT_BORDER_COLOR, 3 if has_left_pts else 2, dashed=not has_left_pts)
            _draw_pts_frame(out, roi, right_pts, RIGHT_BORDER_COLOR, 3 if has_right_pts else 2, dashed=not has_right_pts)
            for b_pts, b_col, is_m in ((left_pts, LEFT_BORDER_COLOR, has_left_pts), (right_pts, RIGHT_BORDER_COLOR, has_right_pts)):
                if not is_m:
                    continue
                bf = roi.bird_to_frame(np.asarray(b_pts, dtype=np.float32)).astype(np.int32)
                s_b = max(1, len(bf) // 7)
                for idx_b in range(0, len(bf), s_b):
                    pt_b = (int(bf[idx_b][0]), int(bf[idx_b][1]))
                    if 0 <= pt_b[0] < w and 0 <= pt_b[1] < h:
                        cv2.circle(out, pt_b, 2, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(out, pt_b, 3, b_col, 1, cv2.LINE_AA)

            # Yellow lane center along ordered near->far waypoints + visible waypoint markers
            color = ORANGE if lost else YELLOW
            _draw_pts_frame(out, roi, det.path_pts, color, 5, dashed=False)
            # Thin continuation to visible horizon if far tangent points upward (REQ-12)
            p_end = det.path_pts[-1]
            p_prev = det.path_pts[max(0, len(det.path_pts) - 3)]
            tdx, tdy = float(p_end[0] - p_prev[0]), float(p_end[1] - p_prev[1])
            if float(p_end[1]) > top + 2.0 and tdy < -4.0 and abs(tdx / tdy) < 1.8:
                x_top = float(p_end[0]) + (top - float(p_end[1])) * (tdx / tdy)
                cont_pts = np.array([[p_end[0], p_end[1]], [x_top, top]], dtype=np.float32)
                _draw_pts_frame(out, roi, cont_pts, color, 3, dashed=False)
            wp_frame = roi.bird_to_frame(np.asarray(det.path_pts, dtype=np.float32)).astype(np.int32)
            step_dot = max(1, len(wp_frame) // 8)
            for idx_w in range(0, len(wp_frame), step_dot):
                pt_w = (int(wp_frame[idx_w][0]), int(wp_frame[idx_w][1]))
                if 0 <= pt_w[0] < w and 0 <= pt_w[1] < h and pt_w[1] > road_row + 18:
                    cv2.circle(out, pt_w, 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(out, pt_w, 3, (0, 120, 255), 1, cv2.LINE_AA)
        else:
            # Shade the full drivable road (including adjacent lane when its outer white edge is detected).
            road_l = det.outer_left_poly if det.outer_left_poly is not None else left
            road_r = det.outer_right_poly if det.outer_right_poly is not None else right
            if det.outer_left_poly is not None or det.outer_right_poly is not None:
                full_pts = np.vstack([_poly_points(road_l, top, bottom), _poly_points(road_r, top, bottom)[::-1]])
                full_area = roi.bird_to_frame(full_pts).astype(np.int32)
                layer_full = out.copy()
                cv2.fillPoly(layer_full, [full_area], (120, 200, 60))
                out = cv2.addWeighted(layer_full, 0.20, out, 0.80, 0)
            poly_pts = np.vstack([_poly_points(left, top, bottom), _poly_points(right, top, bottom)[::-1]])
            area = roi.bird_to_frame(poly_pts).astype(np.int32)
            layer = out.copy()
            cv2.fillPoly(layer, [area], ORANGE if lost else (60, 220, 60))
            out = cv2.addWeighted(layer, 0.28, out, 0.72, 0)

            # Draw adjacent outer road boundaries if detected (solid teal so the whole white road is clear).
            if det.outer_left_poly is not None:
                _draw_path(out, roi, det.outer_left_poly, top, bottom, OUTER_BORDER_COLOR, 2, dashed=False)
            if det.outer_right_poly is not None:
                _draw_path(out, roi, det.outer_right_poly, top, bottom, OUTER_BORDER_COLOR, 2, dashed=False)

            # Left and right boundaries of chosen lane: solid thick = measured, dashed thin = estimated.
            left_is_measured = det.left_poly is not None
            right_is_measured = det.right_poly is not None
            _draw_path(out, roi, left, top, bottom, LEFT_BORDER_COLOR, 3 if left_is_measured else 2,
                       dashed=not left_is_measured)
            _draw_path(out, roi, right, top, bottom, RIGHT_BORDER_COLOR, 3 if right_is_measured else 2,
                       dashed=not right_is_measured)

            # Yellow lane center (REQ-12): thick where seen, thinner where continued.
            color = ORANGE if lost else YELLOW
            seen_top = float(max(det.support_top, top))
            _draw_path(out, roi, det.poly, seen_top, bottom, color, 5)
            _draw_path(out, roi, det.poly, top, seen_top, color, 2)

    # Actual steering path (cyan): shown during curves (poly mode) and obstacle avoidance.
    show_target = (
        cmd is not None and cmd.target_poly is not None and det is not None
        and ((not use_pts and cmd.plan is not None and cmd.plan.severity > 0) or cmd.avoid_state != AVOID_NONE)
    )
    if show_target:
        _draw_path(out, roi, cmd.target_poly, float(det.visible_top), float(bh - 1), CYAN, 3)
    if cmd is not None and cmd.target_pts is not None:
        _draw_pts_frame(out, roi, cmd.target_pts, CYAN, 2, dashed=False)

    # Obstacles: mark ground-contact base segment and bounding box.
    for obs in obs_list:
        ocolor = RED if obs.in_path else ORANGE
        p1 = (int(round(obs.base_left_frame[0])), int(round(obs.base_left_frame[1])))
        p2 = (int(round(obs.base_right_frame[0])), int(round(obs.base_right_frame[1])))
        bx, by, bw_f, bh_f = obs.bbox_frame
        if bw_f > 0 and bh_f > 0:
            cv2.rectangle(out, (bx, by), (bx + bw_f, by + bh_f), ocolor, 1, cv2.LINE_AA)
        cv2.line(out, p1, p2, ocolor, 4, cv2.LINE_AA)
        cv2.circle(out, p1, 4, ocolor, -1, cv2.LINE_AA)
        cv2.circle(out, p2, 4, ocolor, -1, cv2.LINE_AA)

    if cmd is not None and cmd.lookahead is not None:
        p = roi.bird_to_frame(np.array([cmd.lookahead]))[0]
        cv2.circle(out, (int(p[0]), int(p[1])), 7, RED, -1, cv2.LINE_AA)
    if cmd is not None and cmd.plan is not None and det is not None and det.poly is not None:
        if cmd.plan.far_pt is not None:
            p = roi.bird_to_frame(np.array([cmd.plan.far_pt], dtype=np.float32))[0]
        else:
            fy = cmd.plan.far_y
            p = roi.bird_to_frame(np.array([[np.polyval(det.poly, fy), fy]]))[0]
        cv2.circle(out, (int(p[0]), int(p[1])), 6, BLUE, -1, cv2.LINE_AA)

    if cmd is not None:
        s = ref / 360.0
        x = int(w * 0.62)
        if cropped:
            cue_y = h - 8
            speed_y = cue_y - int(26 * s)
            wheel_y = speed_y - int(30 * s)
            ahead_y = road_row + int(22 * s)
        else:
            cue_y, wheel_y = h - 10, int(h * 0.50)
            speed_y, ahead_y = int(h * 0.50 + 32 * s), int(28 * s)
        _text(out, f"Wheel: {round(cmd.wheel)}%", (x, wheel_y), 0.8 * s, GREEN)
        _text(out, f"Speed: {round(cmd.speed)}%", (x, speed_y), 0.8 * s, RED if cmd.avoid_state == AVOID_STOP else GREEN)
        if cmd.plan is not None:
            ahead = cmd.plan.ahead
            label = f"Ahead: {ahead}" if ahead == STRAIGHT else f"Ahead: {ahead} {abs(cmd.plan.curve_deg):.0f}deg"
            _text(out, label, (10, ahead_y), 0.7 * s, GREEN if ahead == STRAIGHT else ORANGE)
        cue = det.source if det is not None else "-"
        avoid_txt = f"  avoid: {cmd.avoid_state}" if cmd.avoid_state != AVOID_NONE else ""
        _text(out, f"cue: {cue}  state: {cmd.state}{avoid_txt}", (10, cue_y), 0.5 * s, (255, 255, 255), 1)

    if show_birdseye and det is not None and det.white_mask is not None:
        ih = int(min(ref * 0.45, h * 0.75)) if cropped else int(h * 0.45)
        iw = max(1, int(ih * roi.bird_size[0] / roi.bird_size[1]))
        bird = cv2.cvtColor(det.edge_mask // 3 + det.white_mask // 3 * 2, cv2.COLOR_GRAY2BGR)
        if det.visible_top > 0:
            cv2.line(bird, (0, det.visible_top), (bird.shape[1] - 1, det.visible_top), ORANGE, 3)
        if det.poly is not None:
            if use_pts:
                has_lp = det.left_pts is not None and len(det.left_pts) >= 2
                has_rp = det.right_pts is not None and len(det.right_pts) >= 2
                lp_b = det.left_pts if has_lp else polyline_offset(det.path_pts, -det.half_lane)
                rp_b = det.right_pts if has_rp else polyline_offset(det.path_pts, +det.half_lane)
                _draw_pts_bird(bird, lp_b, LEFT_BORDER_COLOR, 4 if has_lp else 2, dashed=not has_lp)
                _draw_pts_bird(bird, rp_b, RIGHT_BORDER_COLOR, 4 if has_rp else 2, dashed=not has_rp)
                _draw_pts_bird(bird, det.path_pts, YELLOW, 4)
            else:
                left, right = lane_borders(det)
                _draw_bird_path(bird, left, float(det.visible_top), float(bh - 1),
                                LEFT_BORDER_COLOR, 4 if det.left_poly is not None else 2,
                                dashed=det.left_poly is None)
                _draw_bird_path(bird, right, float(det.visible_top), float(bh - 1),
                                RIGHT_BORDER_COLOR, 4 if det.right_poly is not None else 2,
                                dashed=det.right_poly is None)
                _draw_bird_path(bird, det.poly, float(det.visible_top), float(bh - 1), YELLOW, 4)
        if show_target:
            _draw_bird_path(bird, cmd.target_poly, float(det.visible_top), float(bh - 1), CYAN, 3)
        if cmd is not None and cmd.target_pts is not None:
            _draw_pts_bird(bird, cmd.target_pts, CYAN, 2)
        for obs in obs_list:
            ocolor = RED if obs.in_path else ORANGE
            cv2.line(bird, (int(round(obs.left_x)), int(round(obs.bird_y))),
                     (int(round(obs.right_x)), int(round(obs.bird_y))), ocolor, 8)
        if cmd is not None and cmd.lookahead is not None:
            cv2.circle(bird, (int(cmd.lookahead[0]), int(cmd.lookahead[1])), 10, RED, -1)
        bird = cv2.resize(bird, (iw, ih))
        out[0:ih, w - iw:w] = bird
        cv2.rectangle(out, (w - iw, 0), (w - 1, ih - 1), CYAN, 1)
    return out
