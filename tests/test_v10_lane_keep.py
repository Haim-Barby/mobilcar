"""v0.10 lane keeping from the real run 2026-12-08 14:21 (the S "8"): in the dip's U-turn
the dashed line drifted ~14 cm to the car's outside while the wheel stayed at the right
lock (offset ignored on a bend's outside, turn-in boosts, S-switch / corner hold forcing
lock); the car cut across the board. Beyond a tolerance the line now pulls the car back
and no lock is forced. Off by default; config/archive/real_car_slow_v10.json turns it on."""

import numpy as np

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import AVOID_NONE, Plan
from tests.test_v08_fixes import make, straight

W, H = 320, 720


def right_bend(shift: float) -> np.ndarray:
    """A center line that runs up and bends right, shifted sideways by `shift` px."""
    ang = np.radians(np.concatenate([np.zeros(1), np.linspace(10, 120, 16)]))
    steps = np.column_stack([np.sin(ang), -np.cos(ang)]) * 20.0
    return np.vstack([[W / 2.0 + shift, H], [W / 2.0 + shift, H] + np.cumsum(steps, axis=0)])


def test_v10_is_off_by_default_and_on_in_v10_profile():
    d = ControllerConfig()
    assert d.lane_keep_tol_px == 0.0
    c = load_config("config/archive/real_car_slow_v10.json").controller
    assert c.lane_keep_tol_px > 0.0 and c.lane_keep_force_tol_px >= c.lane_keep_tol_px
    v09 = load_config("config/archive/real_car_slow_v09.json").controller
    assert c.s_switch_snap == v09.s_switch_snap and c.s_switch_pause_s == v09.s_switch_pause_s


def test_line_on_the_outside_of_a_bend_pulls_the_car_back():
    plan = Plan(curve_deg=60.0, severity=1.0, curve_dist_frac=0.1)
    old = make()
    new = make(lane_keep_tol_px=25.0)
    w_old, _ = old.pure_pursuit(right_bend(-30.0), 0.04, plan=plan)
    w_new, _ = new.pure_pursuit(right_bend(-30.0), 0.04, plan=plan)
    assert w_old > 60.0                  # the old law turns in, away from the line 30 px left
    assert w_new < w_old - 20.0          # the new one lets the line pull the car back
    # within the tolerance nothing changes
    a, _ = make().pure_pursuit(right_bend(-15.0), 0.04, plan=plan)
    b, _ = make(lane_keep_tol_px=25.0).pure_pursuit(right_bend(-15.0), 0.04, plan=plan)
    assert abs(a - b) < 1e-9


def test_no_forced_s_switch_lock_while_far_inside():
    det = straight()
    ctl = make(s_switch=True, lane_keep_tol_px=25.0, lane_keep_force_tol_px=35.0)
    ctl.last_wheel, ctl.pp_offset = 10.0, -45.0     # left lock, line 45 px to the left
    right = Plan(curve_deg=60.0, severity=1.0, curve_dist_frac=0.14)
    out = [ctl._s_switch_wheel(20.0, right, det, i * 0.04, AVOID_NONE) for i in range(5)]
    assert ctl._s_switch is not None             # the switch is armed ...
    assert all(w == 20.0 for w in out)           # ... but the wheel is not forced to 100
    ctl.pp_offset = -20.0                        # the car came back toward the line
    assert ctl._s_switch_wheel(20.0, right, det, 0.2, AVOID_NONE) == 100.0


def test_no_snap_or_pause_while_far_inside():
    det = straight()
    ctl = make(s_switch=True, s_switch_snap=True, s_switch_pause_s=0.4,
               lane_keep_tol_px=25.0, lane_keep_force_tol_px=35.0)
    ctl.last_wheel, ctl.pp_offset = 10.0, -45.0
    right = Plan(curve_deg=40.0, severity=1.0, curve_dist_frac=0.14)
    for i in range(5):
        ctl._s_switch_wheel(20.0, right, det, i * 0.04, AVOID_NONE)
    assert not ctl._snapping() and ctl._s_pause_until is None


def test_corner_hold_lets_the_line_pull_back():
    ctl = make(lane_keep_tol_px=25.0, lane_keep_force_tol_px=35.0)
    ctl.pp_offset = -50.0                        # holding right, line 50 px to the left
    assert ctl._off_line_outside(1) and not ctl._off_line_outside(-1)
    ctl.pp_offset = -30.0
    assert not ctl._off_line_outside(1)
