"""v0.8 fixes from the real run 2026-12-08 12:01: S-switch, calm straights, far-end jog
trim and corner-hold arming. All are off by default; config/archive/real_car_slow_v08.json turns
them on."""

import numpy as np

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import AVOID_NONE, Controller, Plan
from mobilcar.lane_detector import CENTER, Detection

W, H = 320, 720


def make(**kw) -> Controller:
    cfg = load_config("config/real_car_slow.json")
    cfg.controller.steer_curve = None
    cfg.controller.latency_s = 0.0
    for k, v in kw.items():
        assert hasattr(cfg.controller, k), k
        setattr(cfg.controller, k, v)
    return Controller(cfg.controller, W, H)


def straight(x_shift: float = 0.0) -> Detection:
    return Detection(CENTER, np.array([0.0, 0.0, W / 2.0 + x_shift]), visible_top=100,
                     support_top=100, half_lane=44.0, dash_count=6)


def line(pts) -> np.ndarray:
    return np.asarray(pts, dtype=float)


# ------------------------------------------------------------------ defaults
def test_v08_features_are_off_by_default_and_on_in_v08_profile():
    d = ControllerConfig()
    assert not d.s_switch and not d.far_jog_trim
    assert d.straight_lookahead_px == 0.0 and d.straight_wheel_cap == 0.0
    assert d.corner_hold_arm_frames == 1
    c = load_config("config/archive/real_car_slow_v08.json").controller
    assert c.s_switch and c.far_jog_trim and c.straight_wheel_cap > 0 and c.straight_lookahead_px > 0
    assert c.corner_hold_arm_frames >= 3 and c.kp_offset <= 0.1 and c.plan_smoothing >= 0.5


# ------------------------------------------------------------------ far-end jog
def test_far_jog_at_the_tail_of_a_straight_is_cut():
    # run 12:01 frame 103.46 s: straight up, then a 35 px sideways jog at the far end
    ys = np.arange(690, 380, -18.0)
    straight_part = [[134.0, y] for y in ys]
    jog = [[137, 355], [146, 340], [156, 326], [167, 312], [168, 294], [168, 276]]
    ctl = make(far_jog_trim=True)
    out = ctl._trim_far_jog(line(straight_part + jog))
    assert len(out) < len(straight_part) + len(jog)
    assert out[-1, 0] < 140.0                       # nothing of the jog is left


def test_real_curve_and_mid_path_wiggle_are_not_cut():
    ctl = make(far_jog_trim=True)
    # a curve that turns right and keeps turning (hump entry, run 12:01 30.3 s)
    ang = np.radians(np.concatenate([np.full(8, 5.0), np.linspace(5, 75, 14)]))
    steps = np.column_stack([np.sin(ang), -np.cos(ang)]) * 18.0
    curve = np.vstack([[160.0, 715.0], [160.0, 715.0] + np.cumsum(steps, axis=0)])
    assert len(ctl._trim_far_jog(curve)) == len(curve)
    # a wiggle in the middle with a long good path after it
    pts = [[160.0, y] for y in np.arange(715, 450, -18.0)]
    pts += [[166, 435], [172, 420], [172, 402]]
    pts += [[172.0, y] for y in np.arange(384, 40, -18.0)]
    assert len(ctl._trim_far_jog(line(pts))) == len(pts)


# ------------------------------------------------------------------ calm straights
def test_straight_cap_limits_the_correction_on_a_straight():
    loose = make()
    calm = make(straight_wheel_cap=25.0, straight_lookahead_px=150.0)
    w_loose = [loose.update(straight(-45.0), i * 0.04).wheel for i in range(5)][-1]
    w_calm = [calm.update(straight(-45.0), i * 0.04).wheel for i in range(5)][-1]
    assert w_loose < 25.0                           # the old law goes (near) full lock for 4 cm
    assert 25.0 - 1e-6 <= w_calm < 50.0             # the new one turns toward it, but gently


# ------------------------------------------------------------------ S-switch
def _sharp_left(dist: float = 0.1, deg: float = -40.0) -> Plan:
    return Plan(curve_deg=deg, severity=1.0, curve_dist_frac=dist)


def test_s_switch_goes_to_the_new_lock_after_enough_frames():
    ctl = make(s_switch=True)
    ctl.last_wheel = 100.0                          # still at the hump's right lock
    ctl.pp_offset = 20.0                            # line right of the car: inside of a left curve
    det = straight()
    out = [ctl._s_switch_wheel(90.0, _sharp_left(), det, i * 0.04, AVOID_NONE) for i in range(4)]
    assert out[0] == 90.0 and out[1] == 90.0        # one or two noisy frames are not enough
    assert out[2] == 0.0 and out[3] == 0.0          # the third sends it to full left lock


def test_s_switch_needs_the_car_on_the_inside_and_the_wheel_the_other_way():
    det = straight()
    outside = make(s_switch=True)
    outside.last_wheel, outside.pp_offset = 100.0, -40.0
    assert all(outside._s_switch_wheel(90.0, _sharp_left(), det, i * 0.04, AVOID_NONE) == 90.0
               for i in range(6))
    same_way = make(s_switch=True)
    same_way.last_wheel, same_way.pp_offset = 10.0, 20.0
    assert all(same_way._s_switch_wheel(20.0, _sharp_left(), det, i * 0.04, AVOID_NONE) == 20.0
               for i in range(6))
    far = make(s_switch=True)
    far.last_wheel, far.pp_offset = 100.0, 20.0
    assert all(far._s_switch_wheel(90.0, _sharp_left(dist=0.4), det, i * 0.04, AVOID_NONE) == 90.0
               for i in range(6))


def test_s_switch_lets_go_on_a_sharp_curve_the_old_way_and_after_release_time():
    det = straight()
    ctl = make(s_switch=True)
    ctl.last_wheel, ctl.pp_offset = 100.0, 20.0
    for i in range(3):
        ctl._s_switch_wheel(90.0, _sharp_left(), det, i * 0.04, AVOID_NONE)
    assert ctl._s_switch is not None
    assert ctl._s_switch_wheel(90.0, _sharp_left(deg=45.0), det, 0.16, AVOID_NONE) == 90.0
    assert ctl._s_switch is None

    ctl = make(s_switch=True)
    ctl.last_wheel, ctl.pp_offset = 100.0, 20.0
    for i in range(3):
        ctl._s_switch_wheel(90.0, _sharp_left(), det, i * 0.04, AVOID_NONE)
    quiet = Plan(curve_deg=0.0, severity=0.0, curve_dist_frac=1.0)
    assert ctl._s_switch_wheel(90.0, quiet, det, 0.2, AVOID_NONE) == 0.0     # still forcing
    assert ctl._s_switch_wheel(90.0, quiet, det, 0.6, AVOID_NONE) == 90.0    # released


def test_s_switch_is_vetoed_by_a_recent_sharp_curve_the_old_way():
    det = straight()
    ctl = make(s_switch=True)
    ctl.last_wheel, ctl.pp_offset = 100.0, 20.0
    ctl._s_switch_wheel(90.0, _sharp_left(deg=50.0), det, 0.0, AVOID_NONE)   # sharp right seen
    out = [ctl._s_switch_wheel(90.0, _sharp_left(), det, (i + 1) * 0.04, AVOID_NONE) for i in range(3)]
    assert out == [90.0, 90.0, 90.0]


# ------------------------------------------------------------------ corner hold arming
def test_corner_hold_arms_only_after_n_frames_in_a_row():
    from mobilcar.controller import Command, TRACKING
    ctl = make(corner_hold=True, corner_hold_arm_frames=3)
    det = straight()
    plan = Plan(curve_deg=-60.0, severity=1.0, curve_dist_frac=0.1)
    for i in range(2):
        ctl._corner_hold(det, Command(50.0, 50.0, TRACKING, None, plan, None, AVOID_NONE), i * 0.04)
    assert ctl._sharp_seen is None
    ctl._corner_hold(det, Command(50.0, 50.0, TRACKING, None, plan, None, AVOID_NONE), 0.08)
    assert ctl._sharp_seen is not None and ctl._sharp_seen[0] == -1
