"""v0.2: far look-ahead (curve ahead -> Speed), inner-line hugging, Speed ramp,
horizon (visible road) and the full-length overlay line."""

import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import (CURVE_LEFT, CURVE_RIGHT, STRAIGHT, Controller,
                                 planned_speed)
from mobilcar.lane_detector import CENTER, Detection
from mobilcar.overlay import YELLOW
from mobilcar.pipeline import LanePipeline
from mobilcar.roi import Roi
from synthetic import WALL, make_frame


@pytest.fixture
def cfg():
    return load_config()


def ctl_for(cfg):
    return Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)


def parabola(cfg, curve):
    """x = w/2 + curve * ((h - y) / h)^2 as polyfit coefficients."""
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    ys = np.linspace(0, h, 50)
    return np.polyfit(ys, w / 2 + curve * ((h - ys) / h) ** 2, 2)


def plan_of(cfg, curve, **det_kwargs):
    det = Detection(CENTER, parabola(cfg, curve), **det_kwargs)
    return ctl_for(cfg).plan_ahead(det), det


# ---------------- far zone: what is ahead ----------------
def test_straight_ahead_full_speed(cfg):
    plan, _ = plan_of(cfg, 0.0)
    assert plan.ahead == STRAIGHT
    assert plan.speed_plan == pytest.approx(cfg.controller.speed_straight_max)


def test_simulator_uses_farther_lookahead(cfg):
    from mobilcar.pipeline import apply_sim_settings

    det = Detection(CENTER, parabola(cfg, 100.0))
    car_plan = ctl_for(cfg).plan_ahead(det)
    apply_sim_settings(cfg)
    sim_plan = ctl_for(cfg).plan_ahead(det)

    assert sim_plan.far_y < car_plan.far_y
    assert sim_plan.far_y == pytest.approx(cfg.roi.bird_height * (1.0 - cfg.sim.lookahead_far_frac))


@pytest.mark.parametrize("curve,label", [(300.0, CURVE_RIGHT), (-300.0, CURVE_LEFT)])
def test_curve_ahead_detected_with_direction(cfg, curve, label):
    plan, _ = plan_of(cfg, curve)
    assert plan.ahead == label
    assert plan.speed_plan < cfg.controller.speed_straight_max


def test_sharper_curve_is_slower(cfg):
    speeds = [plan_of(cfg, c)[0].speed_plan for c in (0.0, 150.0, 250.0, 400.0)]
    assert speeds == sorted(speeds, reverse=True) and speeds[0] > speeds[-1]


def test_closer_curve_is_slower_anticipation(cfg):
    """Same curve, closer to the car -> lower Speed (slow down before the curve)."""
    c = cfg.controller
    far = planned_speed(c, severity=0.8, dist_frac=0.9, visible_frac=1.0)
    mid = planned_speed(c, severity=0.8, dist_frac=0.5, visible_frac=1.0)
    near = planned_speed(c, severity=0.8, dist_frac=0.1, visible_frac=1.0)
    assert far > mid > near >= c.speed_curve_min
    assert far < c.speed_straight_max          # a far curve already slows a bit


def test_short_visible_road_limits_speed(cfg):
    c = cfg.controller
    assert planned_speed(c, 0.0, 1.0, visible_frac=0.2) < planned_speed(c, 0.0, 1.0, visible_frac=1.0)


def test_curve_seen_on_edge_line(cfg):
    """Center line only seen near (straight), right edge seen far and bending."""
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    det = Detection(CENTER, np.array([0.0, 0.0, w / 2]), support_top=int(0.6 * h),
                    right_poly=parabola(cfg, 300.0) + np.array([0, 0, 140.0]), right_top=0)
    assert ctl_for(cfg).plan_ahead(det).ahead == CURVE_RIGHT


def test_slanted_linear_fit_still_detects_curve_and_slows(cfg):
    """When only a slanted far segment is visible (degree-1 fit), plan_ahead must
    still detect the turn direction and reduce speed instead of reporting STRAIGHT."""
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    # Straight slanted line pointing ~27 deg right (dx/dy = -0.5)
    poly = np.array([0.0, -0.5, w / 2.0 + 0.5 * h])
    det = Detection(CENTER, poly)
    plan = ctl_for(cfg).plan_ahead(det)
    assert plan.ahead == CURVE_RIGHT
    assert plan.severity > 0.0
    assert plan.speed_plan < cfg.controller.speed_straight_max


def test_left_curve_shifts_into_adjacent_left_lane_when_outer_edge_visible(cfg):
    """When curve_use_inner_lane is enabled and a left curve is detected with the
    adjacent left lane's outer white edge visible, target_path moves across the
    divider into the left lane (staying inside outer_left_poly) for a sharper turn."""
    from mobilcar.pipeline import apply_sim_settings

    apply_sim_settings(cfg)
    assert cfg.controller.curve_use_inner_lane is True
    h = cfg.roi.bird_height
    hl = float(cfg.detector.half_lane_px)
    center = parabola(cfg, -300.0)
    left_div = center - np.array([0.0, 0.0, hl])
    right_edge = center + np.array([0.0, 0.0, hl])
    outer_left = center - np.array([0.0, 0.0, 3.0 * hl])
    det = Detection(
        CENTER, center, left_poly=left_div, right_poly=right_edge,
        half_lane=hl, outer_left_poly=outer_left,
    )
    ctl = ctl_for(cfg)
    plan = ctl.plan_ahead(det)
    target = ctl.target_path(det, plan)
    y = 0.7 * h
    xt = float(np.polyval(target, y))
    x_div = float(np.polyval(left_div, y))
    x_outer = float(np.polyval(outer_left, y))
    assert plan.ahead == CURVE_LEFT and plan.severity > 0.5
    assert x_outer < xt < x_div  # crossed divider into the left lane, safely inside outer white edge

    # When already mid-turn (wheel outside 40..60), do NOT initiate a new lane change
    ctl_mid = ctl_for(cfg)
    ctl_mid.last_wheel = 72.0
    plan_mid = ctl_mid.plan_ahead(det)
    target_mid = ctl_mid.target_path(det, plan_mid)
    assert float(np.polyval(target_mid, y)) > x_div  # stays inside right lane


# ---------------- inner-line hugging ----------------
def test_straight_follows_center(cfg):
    plan, det = plan_of(cfg, 0.0)
    assert np.allclose(ctl_for(cfg).target_path(det, plan), det.poly)


@pytest.mark.parametrize("curve", [300.0, -300.0])
def test_curve_hugs_inner_edge_line(cfg, curve):
    h = cfg.roi.bird_height
    center = parabola(cfg, curve)
    left, right = center - [0, 0, 140.0], center + [0, 0, 140.0]
    det = Detection(CENTER, center, left_poly=left, right_poly=right)
    ctl = ctl_for(cfg)
    plan = ctl.plan_ahead(det)
    target = ctl.target_path(det, plan)
    y = 0.7 * h
    xc, xt = np.polyval(center, y), np.polyval(target, y)
    inner = np.polyval(right if curve > 0 else left, y)
    assert plan.severity > 0
    assert (xt - xc) * np.sign(curve) > 10           # moved toward the inside of the turn
    assert abs(xt - xc) < abs(inner - xc)            # still inside the lane
    assert abs(xt - xc) <= cfg.controller.inner_hug_offset * 140.0 + 1e-6


def test_hug_without_edge_uses_half_lane(cfg):
    plan, det = plan_of(cfg, 300.0)
    target = ctl_for(cfg).target_path(det, plan)
    shift = np.polyval(target, 0) - np.polyval(det.poly, 0)
    assert 0 < shift <= cfg.controller.inner_hug_offset * det.half_lane + 1e-6


def test_hug_can_be_switched_off(cfg):
    cfg.controller.inner_hug_offset = 0.0
    plan, det = plan_of(cfg, 300.0)
    assert np.allclose(ctl_for(cfg).target_path(det, plan), det.poly)


# ---------------- Speed ramp ----------------
def test_speed_ramps_up_slowly_and_drops_fast(cfg):
    c = cfg.controller
    ctl = ctl_for(cfg)
    det = Detection(CENTER, parabola(cfg, 0.0))
    s0 = ctl.update(det, 0.0).speed
    s1 = ctl.update(det, 0.5).speed
    assert s0 == 0.0                                      # starts from standstill
    assert s1 == pytest.approx(min(c.accel_per_s * 0.5, c.speed_straight_max))
    for i in range(2, 80):
        ctl.update(det, i * 0.1)
    fast = ctl.last_speed
    curve = Detection(CENTER, parabola(cfg, 400.0))
    ctl.curve_ema = None
    s2 = ctl.update(curve, 8.0).speed       # dt = 0.1 s
    assert fast - s2 <= c.decel_per_s * 0.1 + 1e-6 and s2 < fast


# ---------------- horizon / visible road ----------------
def test_horizon_full_road_is_roi_top(cfg):
    pipe = LanePipeline(cfg)
    assert pipe.roi.find_horizon(pipe.crop(make_frame(cfg)).frame) == pipe.roi.top_row


def test_horizon_found_when_road_ends_early(cfg):
    frame = make_frame(cfg)
    H = frame.shape[0]
    cut = int(0.75 * H)
    frame[:cut] = WALL                                    # camera tilted up: wall covers the far road
    roi = Roi(cfg.roi, frame.shape[1], H)
    hz = roi.find_horizon(frame)
    assert abs(hz - cut) <= 5
    top = roi.visible_top_bird(hz)
    assert top > 0.3 * cfg.roi.bird_height


def test_overlay_draws_line_along_whole_visible_road(cfg):
    res = LanePipeline(cfg).step(make_frame(cfg), 0.0)
    over = res.overlay
    top = res.horizon_row
    band = over[top:top + 15, :int(over.shape[1] * 0.6)]   # far end of the road (left of the text)
    yellow = np.all(np.abs(band.astype(int) - YELLOW) < 40, axis=2)
    assert yellow.sum() > 5


def test_hug_is_clipped_for_a_bad_edge_fit(cfg):
    """An edge line fitted far away (or on the wrong side) must not pull the
    target out of the lane."""
    h = cfg.roi.bird_height
    center = parabola(cfg, 300.0)
    bad_right = center + [0, 0, 900.0]                     # far outside the road
    det = Detection(CENTER, center, right_poly=bad_right)
    ctl = ctl_for(cfg)
    plan = ctl.plan_ahead(det)
    target = ctl.target_path(det, plan)
    ys = np.linspace(0, h, 10)
    shift = np.polyval(target, ys) - np.polyval(center, ys)
    assert np.all(shift >= -1e-6)
    assert np.all(shift <= cfg.controller.inner_hug_offset * det.half_lane + 1.0)
