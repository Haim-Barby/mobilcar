"""v0.11 from the real run 2026-12-08 14:36 (demo12, v0.10): in the U-lobes the line sat
30-50 px on the lock's outside, right at lane_keep_force_tol_px 35, so the S-switch / corner
hold lock let go and came back every few frames; in the U after the S the wheel went to
full RIGHT in a left U and the car left the board. Off by default; v11 profile turns it on."""

import numpy as np

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import AVOID_NONE, Plan
from tests.test_v08_fixes import make, straight

V11 = dict(s_switch=True, s_switch_snap=True, s_switch_pause_s=0.4,
           lane_keep_tol_px=25.0, lane_keep_force_tol_px=35.0,
           lane_keep_into_deg=15.0, lane_keep_into_lat_px=35.0, lane_keep_into_min_lock=0.5,
           lane_keep_release_frames=2, lane_keep_reengage_px=32.0,
           s_switch_resnap_unlimited=False, s_switch_pause_cooldown_s=2.5)


def feed(ctl, offset, lat=None, heading=0.0):
    """One measured frame as pure_pursuit would leave it."""
    ctl.pp_offset, ctl.pp_lat, ctl.pp_heading = offset, offset if lat is None else lat, heading
    ctl._lane_keep_track()


def test_off_by_default_and_on_in_v11_profile():
    d = ControllerConfig()
    assert d.lane_keep_into_deg == 0.0 and d.lane_keep_release_frames == 1
    assert d.lane_keep_reengage_px == 0.0 and d.s_switch_resnap_unlimited
    assert d.s_switch_pause_cooldown_s == 0.0
    c = load_config("config/real_car_slow_v11.json").controller
    v10 = load_config("config/archive/real_car_slow_v10.json").controller
    assert c.lane_keep_into_deg > 0.0 and c.lane_keep_release_frames >= 2
    assert 0.0 < c.lane_keep_reengage_px < c.lane_keep_force_tol_px
    assert c.lane_keep_force_tol_px == v10.lane_keep_force_tol_px
    assert not c.s_switch_resnap_unlimited and c.s_switch_pause_cooldown_s > 0.0


def test_v10_behaviour_kept_without_the_new_keys():
    ctl = make(lane_keep_tol_px=25.0, lane_keep_force_tol_px=35.0)
    ctl.pp_offset = -36.0
    assert ctl._off_line_outside(1)
    ctl.pp_offset = -34.0
    assert not ctl._off_line_outside(1)


def test_hysteresis_no_chatter_around_the_tolerance():
    ctl = make(**V11)
    seq = [-34, -36, -34, -36, -34]            # run 14:36 inner lobe: around -35
    rel = []
    for o in seq:
        feed(ctl, o)
        rel.append(ctl._off_line_outside(1))
    assert not any(rel)                         # never 2 frames in a row beyond 35
    feed(ctl, -40); feed(ctl, -41)
    assert ctl._off_line_outside(1)             # 2 frames beyond: let go
    feed(ctl, -33); feed(ctl, -34)
    assert ctl._off_line_outside(1)             # still beyond 32: no re-lock
    feed(ctl, -30); feed(ctl, -28)
    assert not ctl._off_line_outside(1)         # 2 frames within 32: lock again


def test_into_turn_release_eases_but_never_reverses():
    det = straight()
    ctl = make(**V11)
    ctl.last_wheel = 95.0                       # leaving the right lobe at the right lock
    left = Plan(curve_deg=-90.0, severity=1.0, curve_dist_frac=0.13)
    for i in range(4):                          # the S-switch to the left arms and snaps
        feed(ctl, 30.0, lat=18.0, heading=29.0)
        ctl._s_switch_wheel(100.0, left, det, i * 0.04, AVOID_NONE)
    assert ctl._s_switch is not None and ctl._s_switch["snap"]
    # run 14:36, 22.51 s: offset +46, the line near the car and heading +27 to the right
    for i in range(3):
        feed(ctl, 46.0, lat=29.0, heading=35.0)
    assert ctl._off_line_outside(-1) and ctl._into_turn(-1)
    w = ctl._s_switch_wheel(100.0, left, det, 0.2, AVOID_NONE)   # pure pursuit wants full right
    assert w == 25.0                            # half the left lock kept, not 100
    assert not ctl._snapping()                  # and it comes back through the rate limit


def test_lateral_offset_still_lets_the_line_pull_back():
    """Run 14:21 dip / run 14:36 inner lobe: line parallel and far to the side: v0.10 release."""
    det = straight()
    ctl = make(**V11)
    ctl.last_wheel = 10.0
    right = Plan(curve_deg=150.0, severity=1.0, curve_dist_frac=0.14)
    for i in range(5):
        feed(ctl, -45.0, lat=-42.0, heading=3.0)
        w = ctl._s_switch_wheel(5.0, right, det, i * 0.04, AVOID_NONE)
    assert ctl._s_switch is not None and not ctl._into_turn(1)
    assert w == 5.0                             # pure pursuit's left kept: the line pulls back
    # the line far to the side and heading away (run 14:21, 47.2 s): still no gate
    feed(ctl, -65.0, lat=-58.0, heading=-25.0)
    assert not ctl._into_turn(1)


def test_corner_hold_eases_into_turn():
    ctl = make(**V11, corner_hold=True)
    ctl._hold = dict(dir=-1, t0=0.0, target=90.0)
    for _ in range(3):
        feed(ctl, 50.0, lat=28.0, heading=45.0)
    assert ctl._off_line_outside(-1) and ctl._into_turn(-1)
    assert ctl._eased_lock(90.0, -1) == 25.0 and ctl._eased_lock(10.0, -1) == 10.0


def test_one_pause_per_cooldown_and_none_when_already_at_lock():
    det = straight()
    ctl = make(**V11)
    right = Plan(curve_deg=60.0, severity=1.0, curve_dist_frac=0.14)
    ctl.last_wheel = 10.0
    for i in range(5):
        feed(ctl, -10.0)
        ctl._s_switch_wheel(10.0, right, det, i * 0.04, AVOID_NONE)
    assert ctl._s_switch["snap"] and ctl._s_pause_until is not None
    first = ctl._last_pause_t
    # the switch ends and a new one snaps 1.8 s later (run 14:36: 16.08 and 17.91 s)
    ctl._s_switch, ctl._s_pause_until, ctl.last_wheel = None, None, 10.0
    for i in range(5):
        ctl._s_switch_wheel(10.0, right, det, 1.8 + i * 0.04, AVOID_NONE)
    assert ctl._s_switch["snap"] and ctl._s_pause_until is None and ctl._last_pause_t == first
    # 5 s later, but the wheels already stand at the right lock: no pause either
    ctl._s_switch, ctl.last_wheel = None, 98.0
    ctl._s_hits = []
    sw_t = 7.0
    ctl._s_switch = dict(dir=1, t0=sw_t, last=sw_t, snap=False)
    for i in range(4):
        ctl._s_switch_wheel(98.0, right, det, sw_t + i * 0.04, AVOID_NONE)
    assert ctl._s_switch["snap"] and ctl._s_pause_until is None
