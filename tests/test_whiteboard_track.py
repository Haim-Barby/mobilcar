"""Tests for light-surface (whiteboard) AND dark-surface (black) tracks.

Verifies dark_lines mode for any marker color (blue, black, red, green) under
uneven lighting, FOV border rejection, polyline geometry, border refinement,
any-color obstacle detection, closed-loop whiteboard laps, and black-track driving.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import CURVE_LEFT, Controller
from mobilcar.lane_detector import (
    CENTER,
    EDGES,
    MEMORY,
    Blob,
    Detection,
    LaneDetector,
    build_dash_polyline,
    fit_path,
    midpoint_polyline,
    polyline_at_car_dist,
    refine_center_with_borders,
    trace_blob_polyline,
)
from mobilcar.obstacle_detector import ObstacleDetector
from mobilcar.pipeline import LanePipeline
from mobilcar.roi import Roi


def _profile_cfg(name: str) -> str:
    """config/real_car_<name>.json, or its copy in config/archive/ (2026-12-09: unused configs moved there)."""
    import os
    p = f"config/real_car_{name}.json"
    return p if os.path.exists(p) else f"config/archive/real_car_{name}.json"


def _make_whiteboard_bird(
    w: int = 320,
    h: int = 720,
    line_bgr: tuple[int, int, int] = (170, 50, 20),
    two_lanes: bool = True,
    with_shadow_gradient: bool = True,
    with_fov_triangles: bool = True,
) -> np.ndarray:
    img = np.full((h, w, 3), (205, 205, 200), dtype=np.uint8)
    if with_shadow_gradient:
        grad = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        img[:, :, 0] = np.clip(210 - 60 * grad, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(210 - 30 * grad, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(200 + 10 * grad, 0, 255).astype(np.uint8)

    cv2.line(img, (101, 100), (101, h - 1), line_bgr, 6)
    cv2.line(img, (189, 100), (189, h - 1), line_bgr, 6)

    if two_lanes:
        for y in range(120, h - 20, 65):
            cv2.line(img, (145, y), (145, min(h - 1, y + 32)), line_bgr, 5)

    if with_fov_triangles:
        cv2.fillPoly(img, [np.array([[0, h - 120], [0, h - 1], [70, h - 1]])], (0, 0, 0))
        cv2.fillPoly(img, [np.array([[w - 1, h - 120], [w - 1, h - 1], [w - 71, h - 1]])], (0, 0, 0))

    return img


@pytest.mark.parametrize(
    "color_name,bgr",
    [
        ("blue_marker", (175, 55, 25)),
        ("black_marker", (25, 25, 25)),
        ("red_marker", (25, 35, 175)),
        ("green_marker", (35, 130, 30)),
    ],
)
def test_dark_lines_any_marker_color_tracks_center_line(color_name: str, bgr: tuple[int, int, int]):
    cfg = load_config("config/archive/real_car_whiteboard.json")
    bird = _make_whiteboard_bird(line_bgr=bgr, two_lanes=True)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)

    res = det.detect(bird)
    assert res.found, f"Failed to detect {color_name} track"
    assert res.source in (CENTER, EDGES)
    cx = float(np.polyval(res.poly, 600))
    assert 135.0 <= cx <= 155.0, f"{color_name}: expected road center ~145, got {cx:.1f}"


def test_single_lane_fallback_centers_between_outer_boundaries():
    cfg = load_config("config/archive/real_car_whiteboard.json")
    bird = _make_whiteboard_bird(two_lanes=False)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)

    res = det.detect(bird)
    assert res.found
    assert res.source == EDGES
    cx = float(np.polyval(res.poly, 600))
    assert 135.0 <= cx <= 155.0


def test_fov_border_triangles_produce_no_false_mask():
    cfg = load_config("config/archive/real_car_whiteboard.json")
    img = np.full((720, 320, 3), (200, 200, 200), dtype=np.uint8)
    cv2.fillPoly(img, [np.array([[0, 580], [0, 719], [80, 719]])], (0, 0, 0))
    cv2.fillPoly(img, [np.array([[319, 580], [319, 719], [239, 719]])], (0, 0, 0))

    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    white, edge = det.masks(img)
    assert np.count_nonzero(white) == 0
    assert np.count_nonzero(edge) == 0


def test_smooth_wheel_suppresses_zigzag_and_tracks_real_turns():
    cfg = load_config("config/archive/real_car_medium.json")
    ctrl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)

    db = cfg.controller.wheel_deadband
    for raw in (50.0 + db, 50.0 - db, 50.0 + 0.5 * db, 50.0 - 0.5 * db):
        w = ctrl.smooth_wheel(raw, dt=0.04)
        ctrl.last_wheel = w
        assert w == 50.0

    w1 = ctrl.smooth_wheel(10.0, dt=0.04)
    max_step = cfg.controller.max_wheel_rate_per_s * 0.04
    assert (50.0 - max_step - 0.1) <= w1 < 46.0


# v0.7: the real car's camera -> wheels delay was measured at ~0.5 s (12-13 sim frames
# at 25 fps, see docs/ALGORITHM.md); the real-car profiles compensate for it, so the
# closed-loop checks run at that latency. The fast "whiteboard" profile is calibrated
# to the real car's weak steering, which this default simulated car (34 deg lock, 260 px/s)
# does not have: it is checked on the twin of the real car below.
# v0.7c (2026-12-08): every real-car profile now carries the car's physical steering and
# speed (13 cm turning radius / 19 deg lock, ~106 px/s at Speed 50 %) and the v0.7c
# tuning (shorter look-ahead, no sharp-turn lock commit); they complete these laps.
@pytest.mark.parametrize("profile,preset,deadline,latency", [
    ("slow", "unseen_chicanes", 70.0, 12),
    ("slow", "real_whiteboard", 130.0, 12),
    ("slow_turnfix", "real_whiteboard", 90.0, 12),
])
def test_whiteboard_sim_completes_full_lap(profile, preset, deadline, latency):
    from mobilcar.whiteboard_sim import run_whiteboard_sim

    cfg = load_config(_profile_cfg(profile))
    # this simulated car is the generic one (34 deg each way, straight at Wheel 50):
    # give the controller that car's steering instead of the real car's measured one
    cfg.car.steering_center_byte = None
    cfg.controller.steer_map_real_lock = False
    cfg.controller.steer_left_scale = cfg.controller.steer_right_scale = 34.0 / cfg.controller.max_steer_deg
    res, _ = run_whiteboard_sim(cfg, preset=preset, max_seconds=deadline, show=False,
                                latency_frames=latency)
    assert res.lap_completed, f"Did not finish lap: {res.progress_pct:.1f}%"
    assert res.off_track_pct <= 2.0, f"Too much off-track: {res.off_track_pct:.1f}%"
    assert res.jumps_ge_15 == 0


def test_black_track_bright_center_line_closed_loop():
    """Verify the unified algorithm also drives cleanly on a black track with bright center dashes."""
    from mobilcar.whiteboard_sim import WhiteboardCamera, build_whiteboard_track

    cfg = load_config("config/real_car_slow.json")
    cfg.detector.dark_lines = False
    cfg.detector.road_check = True
    cfg.detector.white_v_min = 150
    cfg.detector.tophat_min = 40
    cfg.obstacle.enabled = False
    cfg.roi.horizon_adaptive = True

    track = build_whiteboard_track("unseen_chicanes")
    inv = track.world_bgr.copy()
    x0, y0, x1, y1 = track.board_rect
    board = inv[y0:y1, x0:x1]
    is_line = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY) < 150
    dark_board = np.full_like(board, (45, 48, 52))
    dark_board[is_line] = (240, 240, 240)
    inv[y0:y1, x0:x1] = dark_board
    track.world_bgr = inv

    cam = WhiteboardCamera(cfg.video.work_width, cfg.video.work_height)
    pipe = LanePipeline(cfg)
    x, y, heading = track.start_pose(0)
    dt = 1.0 / 25.0
    center_hits = 0
    errs = []
    for idx in range(200):
        res = pipe.step(cam.render(track, x, y, heading), idx * dt, render=False)
        if res.detection.source == CENTER:
            center_hits += 1
        steer_deg = ((res.command.wheel - 50.0) / 50.0) * 34.0
        v = 160.0 * (res.command.speed / 100.0)
        heading += (v / 75.0) * math.tan(math.radians(steer_deg)) * dt
        x += v * math.sin(heading) * dt
        y -= v * math.cos(heading) * dt
        _, lat, _ = track.project(x, y)
        errs.append(abs(lat))
    assert center_hits >= 190
    assert float(np.mean(errs)) < 10.0


def test_best_chain_rejects_distant_loop_bridge():
    def _dash(cx, cy):
        xs = np.array([cx, cx], dtype=np.int32)
        ys = np.array([cy - 10, cy + 10], dtype=np.int32)
        return Blob(xs, ys, 25.0, 5.0, 0.0, 5.0, (0.0, -1.0), float(cx), float(cy))

    near_chain = [_dash(160, 650), _dash(160, 580), _dash(160, 510)]
    far_unrelated = [_dash(160, 150), _dash(160, 80)]
    kept = LaneDetector.best_chain(near_chain + far_unrelated, max_gap=160.0, expected_fn=lambda y: 160.0)
    assert len(kept) == 3
    assert all(b.cy >= 500 for b in kept)


@pytest.mark.parametrize("obs_name,bgr", [("black_box", (20, 20, 20)), ("green_cup", (30, 140, 30))])
def test_any_color_obstacle_detected_on_whiteboard(obs_name: str, bgr: tuple[int, int, int]):
    cfg = load_config("config/archive/real_car_medium.json")
    roi = Roi.cropped(cfg.roi, cfg.video.work_width, cfg.video.work_height)
    frame = np.full((164, 640, 3), (200, 200, 195), dtype=np.uint8)
    cv2.line(frame, (200, 20), (140, 163), (175, 55, 25), 5)
    cv2.rectangle(frame, (320, 75), (365, 125), bgr, -1)

    od = ObstacleDetector(cfg.obstacle, vehicle_half_corridor_px=27.0)
    od.detect(frame, roi, det=None, horizon_row=roi.top_row)
    confirmed = od.detect(frame, roi, det=None, horizon_row=roi.top_row)
    assert len(confirmed) == 1, f"Expected 1 confirmed {obs_name}, got {len(confirmed)}"


def test_fit_path_is_continuous_across_span_threshold():
    h = 720
    ys_a = np.linspace(500.0, 715.0, 60)
    ys_b = np.linspace(496.0, 715.0, 61)
    xs_a = 160.0 + 0.004 * (ys_a - 620.0) ** 2 - 0.5 * (ys_a - 620.0)
    xs_b = 160.0 + 0.004 * (ys_b - 620.0) ** 2 - 0.5 * (ys_b - 620.0)
    pa = fit_path(xs_a, ys_a, h, allow_curve=True)
    pb = fit_path(xs_b, ys_b, h, allow_curve=True)
    assert abs(float(np.polyval(pb, 620.0)) - float(np.polyval(pa, 620.0))) < 2.0
    assert abs(float(np.polyval(pb, 220.0)) - float(np.polyval(pa, 220.0))) < 15.0


def test_best_chain_prefers_near_chain_over_far_cluster():
    def _dash(cx, cy):
        xs = np.array([cx, cx], dtype=np.int32)
        ys = np.array([cy - 10, cy + 10], dtype=np.int32)
        return Blob(xs, ys, 25.0, 5.0, 0.0, 5.0, (0.0, -1.0), float(cx), float(cy))

    near_chain = [_dash(160, 680), _dash(160, 615), _dash(160, 550), _dash(160, 485)]
    far_cluster = [_dash(160, 340), _dash(160, 285), _dash(160, 230), _dash(160, 175), _dash(160, 120)]
    kept = LaneDetector.best_chain(near_chain + far_cluster, max_gap=135.0, expected_fn=lambda y: 160.0)
    assert len(kept) == 4
    assert max(b.cy for b in kept) >= 650


def test_center_to_edges_rejects_teleport_pair():
    cfg = load_config("config/real_car_slow.json")
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    bird_ok = _make_whiteboard_bird(cfg.roi.bird_width, cfg.roi.bird_height)
    d0 = det.detect(bird_ok)
    assert d0.source == CENTER

    bird_shifted = np.full((cfg.roi.bird_height, cfg.roi.bird_width, 3), (200, 198, 190), dtype=np.uint8)
    cv2.line(bird_shifted, (258, 250), (258, 710), (170, 60, 25), 5)
    cv2.line(bird_shifted, (310, 250), (310, 710), (170, 60, 25), 5)
    d1 = det.detect(bird_shifted)
    assert d1.source == MEMORY
    assert abs(float(np.polyval(d1.poly, 620.0)) - float(np.polyval(d0.poly, 620.0))) < 5.0


def test_dash_polyline_near_waypoints_immune_to_far_s_curve_changes():
    def _dash(cx, cy):
        xs = np.array([cx, cx], dtype=np.int32)
        ys = np.array([cy - 10, cy + 10], dtype=np.int32)
        return Blob(xs, ys, 24.0, 5.0, 0.0, 5.0, (0.0, -1.0), float(cx), float(cy))

    near = [_dash(160, 680), _dash(160, 615), _dash(160, 550), _dash(160, 485)]
    far_left = [_dash(130, 420), _dash(85, 360), _dash(40, 300)]
    far_right = [_dash(190, 420), _dash(235, 360), _dash(280, 300)]

    pts_l = build_dash_polyline(near + far_left, 720, step_px=18.0)
    pts_r = build_dash_polyline(near + far_right, 720, step_px=18.0)
    assert np.max(np.abs(pts_l[:6] - pts_r[:6])) < 1.0


def test_pure_pursuit_circle_intersection_stable_when_bottom_dash_exits():
    ys_full = np.linspace(705.0, 200.0, 35)
    xs_full = 160.0 + 0.0008 * (705.0 - ys_full) ** 2
    pts_full = np.column_stack([xs_full, ys_full])
    pts_trimmed = pts_full[ys_full <= 645.0]

    p_full = polyline_at_car_dist(pts_full, 160.0, 720.0, radius=155.0)
    p_trim = polyline_at_car_dist(pts_trimmed, 160.0, 720.0, radius=155.0)
    assert np.hypot(p_full[0] - p_trim[0], p_full[1] - p_trim[1]) < 1.5


def test_polyline_plan_ahead_detects_sharp_horizontal_hairpin():
    cfg = load_config("config/real_car_slow.json")
    ctrl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    xs = np.linspace(260.0, 20.0, 15)
    ys = np.linspace(660.0, 615.0, 15)
    pts = np.column_stack([xs, ys])
    det = Detection(CENTER, np.array([0.0, -5.0, 3500.0]), visible_top=100, support_top=615, half_lane=44.0, path_pts=pts)
    plan = ctrl.plan_ahead(det)
    assert plan.ahead == CURVE_LEFT
    assert abs(plan.curve_deg) >= 60.0


def test_trace_blob_polyline_follows_90_degree_border():
    canvas = np.zeros((720, 320), dtype=np.uint8)
    cv2.line(canvas, (100, 700), (100, 450), 255, 6)
    cv2.line(canvas, (100, 450), (280, 450), 255, 6)
    ys, xs = np.where(canvas > 0)
    pts = trace_blob_polyline(xs, ys, step_px=18.0)
    assert len(pts) >= 15
    assert pts[0, 1] >= 675.0
    assert pts[-1, 0] >= 250.0
    assert abs(pts[-1, 1] - 450.0) < 12.0


def test_midpoint_polyline_continues_past_shorter_border():
    left = np.column_stack([np.full(6, 110.0), np.linspace(700.0, 600.0, 6)])
    right = np.column_stack([np.full(20, 210.0), np.linspace(700.0, 340.0, 20)])
    mid = midpoint_polyline(left, right, half_lane=50.0, step_px=18.0)
    assert len(mid) >= 15
    assert np.all(np.abs(mid[:, 0] - 160.0) < 3.0)
    assert mid[-1, 1] <= 355.0


def test_refine_center_with_borders_clamps_inside_lane():
    ys = np.linspace(700.0, 400.0, 15)
    left = np.column_stack([np.full(15, 116.0), ys])
    right = np.column_stack([np.full(15, 204.0), ys])
    center = np.column_stack([np.full(15, 160.0), ys])
    center[5, 0] = 200.0
    refined = refine_center_with_borders(center, left, right, half_lane=44.0)
    assert np.all(refined[:, 0] <= 185.0)
    assert np.all(refined[:, 0] >= 135.0)


def test_deadband_rescaling_reaches_full_0_and_100_lock():
    cfg = load_config("config/real_car_slow.json")
    ctrl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    ctrl.last_wheel = 0.0
    assert ctrl.smooth_wheel(0.0, 0.04, sharp_turn=True) == pytest.approx(0.0, abs=1e-6)
    ctrl.last_wheel = 100.0
    assert ctrl.smooth_wheel(100.0, 0.04, sharp_turn=True) == pytest.approx(100.0, abs=1e-6)
    ctrl.last_wheel = 50.0
    assert ctrl.smooth_wheel(51.0, 0.04) == pytest.approx(50.0, abs=1e-6)


@pytest.mark.parametrize("sign", [-1, 1])
def test_first_bend_slows_before_return_leg(sign):
    cfg = load_config("config/real_car_slow.json")
    ctrl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)

    angles = np.radians(sign * np.array([0, 0, 10, 25, 45, 50, 35, 15, 0, 0]))
    steps = 30 * np.column_stack((np.sin(angles), -np.cos(angles)))
    path = [160, 710] + np.vstack(([0, 0], np.cumsum(steps, axis=0)))
    plan = ctrl.plan_ahead(Detection(CENTER, np.array([0.0, 0.0, 160.0]), path_pts=path))
    assert sign * plan.curve_deg > 35
    assert plan.curve_dist_frac < 0.3
    assert plan.speed_plan < cfg.controller.speed_straight_max


def test_dash_chain_cannot_cross_a_measured_border():
    def dash(x, y):
        return Blob(np.array([x]), np.array([y]), 24, 5, 0, 5, (0.0, -1.0), x, y)

    dashes = [dash(140, 600), dash(140, 550), dash(163, 490)]
    border = np.zeros((720, 320), dtype=np.uint8)
    border[:, 152] = 1
    kept = LaneDetector.best_chain(dashes, seed_mask=[True, False, False], border_mask=border)
    assert [b.cy for b in kept] == [600, 550]


@pytest.mark.parametrize("prior", ["one_edge", "edges"])
def test_measured_dashes_reacquired_from_wrong_edge_estimate(prior):
    cfg = load_config("config/real_car_slow.json")
    detector = LaneDetector(cfg.detector, 320, 720)
    detector.prev_poly = np.array([0.0, 0.0, 245.0])
    detector.prev_path_pts = np.array([[245.0, 710.0], [245.0, 200.0]])
    detector.prev_source = prior
    frame = _make_whiteboard_bird()
    corrected = detector.detect(frame)
    assert corrected.source == CENTER
    assert np.max(np.abs(corrected.path_pts[:, 0] - 145)) < 5


def test_distant_board_markings_cannot_start_tracking():
    cfg = load_config("config/real_car_slow.json")
    detector = LaneDetector(cfg.detector, 320, 720)
    frame = _make_whiteboard_bird(with_shadow_gradient=False, with_fov_triangles=False)
    frame[450:] = frame[0, 0]
    assert not detector.detect(frame).found


def test_dark_dotted_carpet_beside_whiteboard_is_ignored():
    """Dotted darker carpet visible beside the poster board must not flood the mask
    or trigger max_mask_blobs rejection when the whiteboard track is in front."""
    cfg = load_config("config/real_car_slow.json")
    bird = _make_whiteboard_bird(with_shadow_gradient=False, with_fov_triangles=False)
    # Paint a darker textured dotted carpet (bg ~125 with dark dots ~70) on the right side
    bird[:, 215:] = (115, 125, 130)
    for y in range(10, 710, 14):
        for x in range(220, 315, 12):
            cv2.circle(bird, (x, y), 3, (55, 60, 65), -1)

    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height).detect(bird)
    assert det.source == CENTER
    assert abs(float(np.polyval(det.poly, 600)) - 145.0) < 10.0


@pytest.mark.parametrize("profile", ["slow", "medium", "whiteboard"])
def test_real_car_twin_on_wide_layout(profile):
    """The simulator set up as the measured real car (whiteboard_sim.REAL_CAR_TWIN_V3:
    v0.7c: 4.4 cm wheelbase, 13 cm turning radius, straight at Wheel ~53 %), on the real-track
    layout enlarged x5 so its curves fit the car's measured lock."""
    from mobilcar.whiteboard_sim import REAL_CAR_TWIN_V3, run_whiteboard_sim

    cfg = load_config(_profile_cfg(profile))
    res, _ = run_whiteboard_sim(cfg, preset="real_whiteboard@5", max_seconds=40.0, show=False,
                                stop_on_lap=False, **REAL_CAR_TWIN_V3)
    assert res.mean_abs_err_px < 6.0
    assert res.off_track_pct == 0.0
    assert res.jumps_ge_15 == 0
