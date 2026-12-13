"""v0.13 from the real run 2026-12-08 16:40 (demo14, v0.12): in the U after the S
(43.8-47.0 s) the corner hold let go three ways while the planner saw -40..-126 deg
0.06-0.20 ahead: it followed Pure Pursuit easing to -3 deg, its straight-exit test read the
first 0.13 of the line as straight, and the 95 deg cap is half a U. The wheel averaged
-10 deg of the -16.3 deg lock and the car left the board on the outside.
corner_hold_keep_sharp keeps full lock while a sharp curve the hold's way is close ahead."""

import numpy as np
import pytest

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import Command, Controller, Plan, TRACKING
from mobilcar.lane_detector import CENTER, Detection

V13 = "config/archive/real_car_slow_v13.json"


def ctl_for(path, **kw):
    cfg = load_config(path).controller
    for k, v in kw.items():
        setattr(cfg, k, v)
    return Controller(cfg, 320, 720)


def near_straight_det():
    poly = np.array([0.0, 0.0, 160.0])
    pts = np.array([[160.0, 710.0], [160.0, 610.0], [160.0, 500.0]])
    return Detection(CENTER, poly, path_pts=pts, half_lane=44.0, dash_count=4)


def hold_frames(ctl, d, plans, wheel_pp):
    ctl._hold = {"dir": d, "t0": 0.0, "target": 80.0}
    ctl._sharp_seen = (d, 80.0, 0.0)
    ctl._exit_frames = 0
    out = []
    for i, plan in enumerate(plans):
        cmd = ctl._corner_hold(near_straight_det(), Command(wheel_pp, 50.0, TRACKING, plan=plan), i * 0.04)
        out.append(cmd.wheel)
    return out


def test_off_by_default_on_in_v13():
    assert not ControllerConfig().corner_hold_keep_sharp
    assert not load_config("config/archive/real_car_slow_v12.json").controller.corner_hold_keep_sharp
    c = load_config(V13).controller
    assert c.corner_hold_keep_sharp and c.corner_hold
    v12 = load_config("config/archive/real_car_slow_v12.json").controller
    assert c.steer_curve == v12.steer_curve and c.s_switch_need_heading_deg == v12.s_switch_need_heading_deg


@pytest.mark.parametrize("d", [-1, 1])
def test_sharp_ahead_keeps_full_lock_against_easing_pp_and_false_exit(d):
    """16:40, 44.04-44.27: hold on, PP eased to ~47 %, the near line looked straight (exit
    test True), the plan still -54 deg at 0.20: v12 let go, v13 keeps the lock."""
    sharp = Plan(curve_deg=d * 54.0, severity=1.0, curve_dist_frac=0.20)
    eased = 50.0 + d * 3.0
    v12 = hold_frames(ctl_for("config/archive/real_car_slow_v12.json"), d, [sharp] * 6, eased)
    v13 = hold_frames(ctl_for(V13), d, [sharp] * 6, eased)
    lock = 50.0 + 50.0 * d
    assert any(w != lock for w in v12)                   # the old hold gave the wheel back
    assert all(w == lock for w in v13)


def test_keep_lifts_the_95_deg_cap_but_not_forever():
    ctl = ctl_for(V13)
    sharp = Plan(curve_deg=-80.0, severity=1.0, curve_dist_frac=0.10)
    ctl._hold = {"dir": -1, "t0": 0.0, "target": 95.0}
    ctl._sharp_seen = (-1, 80.0, 0.0)
    ctl._exit_frames = 0
    ctl._cmd_pose = lambda t0, t: (0.0, 0.0, np.radians(-120.0))     # already turned 120 deg
    cmd = ctl._corner_hold(near_straight_det(), Command(47.0, 50.0, TRACKING, plan=sharp), 1.0)
    assert cmd.wheel == 0.0 and ctl._hold is not None
    ctl._cmd_pose = lambda t0, t: (0.0, 0.0, np.radians(-230.0))     # past the safety cap
    cmd = ctl._corner_hold(near_straight_det(), Command(47.0, 50.0, TRACKING, plan=sharp), 1.1)
    assert ctl._hold is None


def test_curve_over_or_far_releases_as_before():
    """Not sharp any more (or the sharp part is far): the v12 rules decide again, so a
    straight center line after the corner still ends the hold after 3 frames."""
    ctl = ctl_for(V13)
    gentle = Plan(curve_deg=-10.0, severity=0.1, curve_dist_frac=0.5)
    out = hold_frames(ctl, -1, [gentle] * 5, 50.0)
    assert out[-1] == 50.0 and ctl._hold is None
    far = Plan(curve_deg=-80.0, severity=1.0, curve_dist_frac=0.6)
    assert not ctl_for(V13)._hold_sharp_ahead(near_straight_det(), far, -1)
    other_way = Plan(curve_deg=80.0, severity=1.0, curve_dist_frac=0.1)
    assert not ctl_for(V13)._hold_sharp_ahead(near_straight_det(), other_way, -1)
