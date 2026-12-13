"""v0.9 fixes from the real run 2026-12-08 12:45 (the U-turn after the hump failed 2/2):
the S-switch goes to the new lock in one step (no wheel rate limit), the car stands for a
moment while the wheels swing over, and a curve that starts right at the car does not
trigger the switch. All are off by default; config/archive/real_car_slow_v09.json turns them on."""

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import AVOID_NONE, Controller, Plan
from tests.test_v08_fixes import make, straight


def _left(dist: float = 0.14, deg: float = -35.0) -> Plan:
    return Plan(curve_deg=deg, severity=1.0, curve_dist_frac=dist)


def _arm(ctl: Controller, plan: Plan, n: int = 3) -> None:
    det = straight()
    ctl.last_wheel, ctl.pp_offset = 100.0, 25.0     # out of the hump's right lock, line on the right
    for i in range(n):
        ctl._s_switch_wheel(90.0, plan, det, i * 0.04, AVOID_NONE)


def test_v09_features_are_off_by_default_and_on_in_v09_profile():
    d = ControllerConfig()
    assert not d.s_switch_snap and d.s_switch_pause_s == 0.0 and d.s_switch_min_dist == 0.0
    c = load_config("config/archive/real_car_slow_v09.json").controller
    assert c.s_switch and c.s_switch_snap and c.s_switch_pause_s > 0.0 and c.s_switch_min_dist > 0.0
    v08 = load_config("config/archive/real_car_slow_v08.json").controller
    assert c.kp_offset == v08.kp_offset and c.straight_wheel_cap == v08.straight_wheel_cap


def test_curve_starting_at_the_car_does_not_trigger():
    # run 12:45 71.0 s: a false -25 deg at dist 0.02-0.04 in the middle of the hump's right turn
    ctl = make(s_switch=True, s_switch_min_dist=0.08)
    _arm(ctl, _left(dist=0.03), n=6)
    assert ctl._s_switch is None
    ctl = make(s_switch=True, s_switch_min_dist=0.08)
    _arm(ctl, _left(dist=0.14))
    assert ctl._s_switch is not None


def test_snap_and_pause_only_once_the_curve_is_close():
    ctl = make(s_switch=True, s_switch_snap=True, s_switch_pause_s=0.4)
    _arm(ctl, _left(dist=0.19))                     # the hump entry: switch, but no snap yet
    assert ctl._s_switch is not None and not ctl._snapping() and ctl._s_pause_until is None
    ctl._s_switch_wheel(90.0, _left(dist=0.14), straight(), 0.12, AVOID_NONE)
    assert ctl._snapping() and abs(ctl._s_pause_until - 0.52) < 1e-9


def _snap_step(**kw):
    ctl = make(s_switch=True, s_switch_snap=True, **kw)
    _arm(ctl, _left())
    ctl.prev_t, ctl.last_speed = 0.08, 50.0
    ctl.cmd_hist = [(0.08, 100.0, 50.0)]
    ctl.last_wheel = 100.0
    return ctl, ctl.update(straight(), 0.12)


def test_snap_goes_to_full_lock_in_one_frame():
    ctl, cmd = _snap_step()
    assert cmd.wheel <= 1.0                         # 100 -> 0 at once, not 14 % per frame
    slow = make(s_switch=True)
    _arm(slow, _left())
    slow.prev_t, slow.last_speed, slow.cmd_hist = 0.08, 50.0, [(0.08, 100.0, 50.0)]
    slow.last_wheel = 100.0
    assert slow.update(straight(), 0.12).wheel >= 80.0


def test_snap_skips_the_real_car_wheel_rate_limit_too():
    cfg_curve = load_config("config/archive/real_car_slow_v09.json").controller.steer_curve
    ctl, cmd = _snap_step(steer_curve=cfg_curve)
    assert cmd.wheel <= 1.0


def test_pause_stands_then_resumes_at_once():
    ctl = make(s_switch=True, s_switch_snap=True, s_switch_pause_s=0.4)
    _arm(ctl, _left())
    assert ctl._s_pause_until is not None
    ctl.prev_t, ctl.last_speed, ctl.cmd_hist = 0.08, 50.0, [(0.08, 100.0, 50.0)]
    speeds = []
    for i in range(16):
        t = 0.12 + i * 0.04
        if ctl._s_switch is not None:
            ctl._s_switch["last"] = t               # the curve is still seen
        speeds.append(ctl.update(straight(), t).speed)
    stand = [s for i, s in enumerate(speeds) if 0.12 + i * 0.04 < 0.52 - 1e-9]
    after = [s for i, s in enumerate(speeds) if 0.12 + i * 0.04 >= 0.52]
    assert stand and all(s == 0.0 for s in stand)
    assert after[0] >= ctl.cfg.speed_curve_min      # no ramp up through the dead zone


def test_no_snap_while_the_old_corner_was_still_sharp_ahead():
    # run 12:01 19.65 s: mid-hump the center line showed +95 deg (right) 0.3 s before the
    # left switch armed; that switch must not snap the wheel to the left lock
    ctl = make(s_switch=True, s_switch_snap=True, s_switch_pause_s=0.4)
    det = straight()
    ctl.last_wheel, ctl.pp_offset = 100.0, 25.0
    ctl._s_switch_wheel(100.0, Plan(curve_deg=95.0, severity=1.0, curve_dist_frac=0.13), det, 0.0, AVOID_NONE)
    for i in range(1, 5):
        ctl._s_switch_wheel(90.0, _left(), det, i * 0.04, AVOID_NONE)
    assert ctl._s_switch is None or not ctl._snapping()
    assert ctl._s_pause_until is None
