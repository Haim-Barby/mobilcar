"""v0.12 (2026-12-08): the real car calibrated with tools/calibrate_car.py (old car, measured before the 2026-12-09 swap; calibration/mine, since deleted):
servo lock-to-lock ~0.04 s, steering dead zone 0x6F-0x84, left lock 16.3 deg (30 cm circle),
right 20.1 deg (24 cm). The S-switch starts only when the line already heads to the new turn's
outside (s_switch_need_heading_deg); no snap, pause or forced release after it started."""

import numpy as np

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import AVOID_NONE, Plan
from tests.test_v08_fixes import make, straight

V12 = "config/archive/real_car_slow_v12.json"


def feed(ctl, offset, lat, heading):
    ctl.pp_offset, ctl.pp_lat, ctl.pp_heading = offset, lat, heading
    ctl._lane_keep_track()


def arm(ctl, plan, offset, lat, heading, frames=4):
    det = straight()
    for i in range(frames):
        feed(ctl, offset, lat, heading)
        ctl._s_switch_wheel(100.0 if plan.curve_deg < 0 else 0.0, plan, det, i * 0.04, AVOID_NONE)
    return ctl._s_switch


def v12_controller_keys():
    c = load_config(V12).controller
    return {k: getattr(c, k) for k in ("s_switch", "s_switch_need_heading_deg", "s_switch_snap", "s_switch_pause_s",
                                       "lane_keep_tol_px", "lane_keep_force_tol_px", "lane_keep_into_deg",
                                       "lane_keep_release_frames", "lane_keep_reengage_px")}


def test_off_by_default():
    assert ControllerConfig().s_switch_need_heading_deg == 0.0
    assert load_config("config/real_car_slow_v11.json").controller.s_switch_need_heading_deg == 0.0


def test_v12_profile_no_snap_pause_or_release():
    c = load_config(V12).controller
    assert c.s_switch and c.s_switch_need_heading_deg == 15.0
    assert not c.s_switch_snap and c.s_switch_pause_s == 0.0
    assert c.lane_keep_force_tol_px >= 1000.0 and c.lane_keep_into_deg == 0.0
    assert c.lane_keep_release_frames == 1 and c.lane_keep_reengage_px == 0.0
    assert c.max_wheel_rate_per_s >= 600.0 and c.kp_offset == 0.2


def test_v12_curve_is_the_measured_car():
    cfg = load_config(V12)
    curve = cfg.controller.steer_curve
    w = [p[0] for p in curve]
    a = [p[1] for p in curve]
    assert all(x < y for x, y in zip(w, w[1:])) and all(x < y for x, y in zip(a, a[1:]))
    lo, hi = cfg.car.steering_min_byte, cfg.car.steering_max_byte
    byte = lambda wheel: lo + (hi - lo) * wheel / 100.0
    assert a[0] == -16.3 and a[-1] == 20.1                     # the two locks (tape)
    ctl = make(**{k: getattr(cfg.controller, k) for k in ("steer_curve",)})
    # straight goes to the middle of the dead zone; a small turn jumps over its edge
    assert 0x6F <= byte(ctl._lin_to_wheel(50.0)) <= 0x84
    assert byte(ctl._lin_to_wheel(52.0)) >= 0x84               # 2 % of the right lock = 0.8 deg
    assert byte(ctl._lin_to_wheel(48.0)) <= 0x6F


def test_u_after_the_s_switches_and_holds():
    """run 14:36, 22.11 s: right lobe at the right lock, the U to the left 0.13 ahead, line
    +32 px and heading +26 deg. The switch starts and is not let go when the line moves out."""
    ctl = make(**v12_controller_keys())
    ctl.last_wheel = 95.0
    sw = arm(ctl, Plan(curve_deg=-90.0, severity=1.0, curve_dist_frac=0.13), 32.0, 20.0, 26.0)
    assert sw is not None and sw["dir"] == -1
    for o in (40.0, 46.0, 52.0):                               # 14:36: the release came here
        feed(ctl, o, 30.0, 35.0)
        assert not ctl._off_line_outside(-1)
        assert ctl._s_switch_wheel(100.0, Plan(curve_deg=-90.0, severity=1.0, curve_dist_frac=0.13),
                                   straight(), 0.3, AVOID_NONE) == 0.0


def test_s_dip_with_a_parallel_line_does_not_switch():
    """run 14:21, 46.06 s: left turn, a +150 deg right curve 0.19 ahead, the line 42 px to the
    left and parallel (+3 deg): switching to the right lock cut the dip."""
    ctl = make(**v12_controller_keys())
    ctl.last_wheel = 10.0
    sw = arm(ctl, Plan(curve_deg=150.0, severity=1.0, curve_dist_frac=0.19), -41.0, -42.0, 3.0, frames=6)
    assert sw is None
    # without the gate (v0.8 rule) the same frames do switch
    keys = v12_controller_keys()
    keys["s_switch_need_heading_deg"] = 0.0
    ctl = make(**keys)
    ctl.last_wheel = 10.0
    assert arm(ctl, Plan(curve_deg=150.0, severity=1.0, curve_dist_frac=0.19), -41.0, -42.0, 3.0, frames=6) is not None
