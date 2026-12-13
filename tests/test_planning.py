"""Far look-ahead (curve ahead -> Speed), inner-line hugging, Speed ramp,
horizon (visible road) and the full-length overlay line."""

import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import CURVE_LEFT, CURVE_RIGHT, STRAIGHT, Controller, planned_speed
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


def test_straight_ahead_full_speed(cfg):
    plan, _ = plan_of(cfg, 0.0)
    assert plan.ahead == STRAIGHT
    assert plan.speed_plan == pytest.approx(cfg.controller.speed_straight_max)


@pytest.mark.parametrize("curve,label", [(300.0, CURVE_RIGHT), (-300.0, CURVE_LEFT)])
def test_curve_ahead_detected_with_direction(cfg, curve, label):
    plan, _ = plan_of(cfg, curve)
    assert plan.ahead == label
    assert plan.speed_plan < cfg.controller.speed_straight_max


def test_sharper_curve_is_slower(cfg):
    speeds = [plan_of(cfg, c)[0].speed_plan for c in (0.0, 150.0, 250.0, 400.0)]
    assert speeds == sorted(speeds, reverse=True) and speeds[0] > speeds[-1]


def test_closer_curve_is_slower_anticipation(cfg):
    c = cfg.controller
    far = planned_speed(c, severity=0.8, dist_frac=0.9, visible_frac=1.0)
    mid = planned_speed(c, severity=0.8, dist_frac=0.5, visible_frac=1.0)
    near = planned_speed(c, severity=0.8, dist_frac=0.1, visible_frac=1.0)
    assert far > mid > near >= c.speed_curve_min
    assert far < c.speed_straight_max


def test_short_visible_road_limits_speed(cfg):
    c = cfg.controller
    assert planned_speed(c, 0.0, 1.0, visible_frac=0.2) < planned_speed(c, 0.0, 1.0, visible_frac=1.0)


def test_slanted_linear_fit_still_detects_curve_and_slows(cfg):
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    poly = np.array([0.0, -0.5, w / 2.0 + 0.5 * h])
    det = Detection(CENTER, poly)
    plan = ctl_for(cfg).plan_ahead(det)
    assert plan.ahead == CURVE_RIGHT
    assert plan.severity > 0.0
    assert plan.speed_plan < cfg.controller.speed_straight_max


def test_inner_hug_offset_shifts_target_inside_curve(cfg):
    cfg.controller.inner_hug_offset = 0.5
    ctl = ctl_for(cfg)
    det = Detection(CENTER, parabola(cfg, 300.0), half_lane=140.0)
    cmd = ctl.update(det, 0.0)
    assert cmd.target_poly is not None
    shift = float(np.polyval(cmd.target_poly, 500.0) - np.polyval(det.poly, 500.0))
    assert 0.0 < shift <= 0.5 * 140.0 + 1e-6


def test_hug_can_be_switched_off(cfg):
    cfg.controller.inner_hug_offset = 0.0
    ctl = ctl_for(cfg)
    det = Detection(CENTER, parabola(cfg, 300.0), half_lane=140.0)
    cmd = ctl.update(det, 0.0)
    assert np.allclose(cmd.target_poly, det.poly)


def test_speed_ramps_up_slowly_and_drops_fast(cfg):
    c = cfg.controller
    ctl = ctl_for(cfg)
    det = Detection(CENTER, parabola(cfg, 0.0))
    s0 = ctl.update(det, 0.0).speed
    s1 = ctl.update(det, 0.5).speed
    assert s0 == 0.0
    assert s1 == pytest.approx(min(c.accel_per_s * 0.5, c.speed_straight_max))
    for i in range(2, 80):
        ctl.update(det, i * 0.1)
    fast = ctl.last_speed
    curve = Detection(CENTER, parabola(cfg, 400.0))
    ctl.curve_ema = None
    s2 = ctl.update(curve, 8.0).speed
    assert fast - s2 <= c.decel_per_s * 0.1 + 1e-6 and s2 < fast


def test_horizon_full_road_is_roi_top(cfg):
    pipe = LanePipeline(cfg)
    assert pipe.roi.find_horizon(pipe.crop(make_frame(cfg)).frame) == pipe.roi.top_row


def test_horizon_found_when_road_ends_early(cfg):
    frame = make_frame(cfg)
    H = frame.shape[0]
    cut = int(0.75 * H)
    frame[:cut] = WALL
    roi = Roi(cfg.roi, frame.shape[1], H)
    hz = roi.find_horizon(frame)
    assert abs(hz - cut) <= 5
    top = roi.visible_top_bird(hz)
    assert top > 0.3 * cfg.roi.bird_height


def test_overlay_draws_line_along_whole_visible_road(cfg):
    res = LanePipeline(cfg).step(make_frame(cfg), 0.0)
    over = res.overlay
    top = res.horizon_row
    band = over[top:top + 15, :int(over.shape[1] * 0.6)]
    yellow = np.all(np.abs(band.astype(int) - YELLOW) < 40, axis=2)
    assert yellow.sum() > 5
