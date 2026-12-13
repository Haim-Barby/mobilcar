"""Center tracking, turn exits, and forward-only pursuit on folded hairpins."""

import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import Controller, Plan, LOST, TRACKING
from mobilcar.lane_detector import CENTER, LOST as DET_LOST, Detection


def make():
    cfg = load_config("config/real_car_slow.json")
    return Controller(cfg.controller, 320, 720)


def approach(side=-1):
    straight = np.column_stack([np.full(16, 160.0), np.linspace(710.0, 410.0, 16)])
    angle = np.linspace(0.0, np.pi / 2, 20)
    arc = np.column_stack([160.0 + side * 120.0 * (1.0 - np.cos(angle)), 410.0 - 120.0 * np.sin(angle)])
    pts = np.vstack([straight, arc[1:]])
    return Detection(CENTER, np.array([0.0, 0.0, 160.0]), path_pts=pts, half_lane=44.0)


@pytest.mark.parametrize("degrees", [180, 200, 270])
@pytest.mark.parametrize("side", [-1, 1])
def test_hairpin_keeps_first_leg_and_turn_direction(degrees, side):
    ctl = make()
    angle = np.linspace(0.0, np.radians(degrees), 80)
    pts = np.column_stack([160.0 + side * 70.0 * (1.0 - np.cos(angle)), 710.0 - 70.0 * np.sin(angle)])
    det = Detection(CENTER, np.array([0.0, 0.0, 160.0]), path_pts=pts, half_lane=44.0)
    plan = ctl.plan_ahead(det)
    assert plan.curve_deg * side > degrees - 15
    wheel, look = ctl.pure_pursuit(pts, 0.04, plan)
    assert (wheel - 50.0) * side > 10.0 and look[1] < 710.0


def test_nearby_return_leg_cannot_replace_entry_anchor():
    ctl = make()
    pts = np.array([[190.0, 700.0], [190.0, 620.0], [250.0, 560.0], [310.0, 620.0], [310.0, 700.0], [160.0, 710.0]])
    wheel, look = ctl.pure_pursuit(pts, 0.04)
    assert wheel > 60.0 and look[0] >= 190.0 and look[1] < 700.0


def test_opposite_slalom_immediately_tracks_without_lock():
    ctl = make()
    det_l = approach(-1)
    for i in range(15):
        ctl.update(det_l, i * 0.04)
    assert ctl.update(Detection(DET_LOST, det_l.poly, half_lane=44.0), 0.64).state == LOST
    cmd = ctl.update(approach(+1), 0.68)
    assert cmd.state == TRACKING


def test_far_bend_does_not_block_centering_on_straight_exit():
    pts = np.array([[110.0, 710.0], [110.0, 400.0], [110.0, 100.0]])
    straight, _ = make().pure_pursuit(pts, 0.04, Plan())
    future, _ = make().pure_pursuit(pts, 0.04, Plan(curve_deg=80.0, severity=1.0, curve_dist_frac=0.7))
    assert straight < 50.0 and future == pytest.approx(straight)


def test_visible_straight_exit_releases_old_turn_immediately():
    ctl = make()
    ctl.last_wheel = 0.0
    ctl.last_speed = 36.0
    assert ctl.update(Detection(DET_LOST, np.array([0.0, 0.0, 160.0])), 1.04).state == LOST
    pts = np.array([[210.0, 710.0], [210.0, 400.0], [210.0, 100.0]])
    cue = Detection(CENTER, np.array([0.0, 0.0, 210.0]), path_pts=pts, half_lane=44.0, dash_count=4)
    cmd = ctl.update(cue, 1.08)
    assert cmd.state == TRACKING and cmd.wheel > 0.0
    for i in range(1, 10):
        cmd = ctl.update(cue, 1.08 + i * 0.04)
    assert cmd.wheel > 50.0
