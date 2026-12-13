"""v0.7: latency compensation (pose prediction from the commands already sent)
and dead reckoning on the last seen path when the line is lost."""

import math

import cv2

import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import LOST, STOPPED, Controller
from mobilcar.lane_detector import CENTER, LOST as DET_LOST, Detection


def _profile_cfg(name: str) -> str:
    """config/real_car_<name>.json, or its copy in config/archive/ (2026-12-09: unused configs moved there)."""
    import os
    p = f"config/real_car_{name}.json"
    return p if os.path.exists(p) else f"config/archive/real_car_{name}.json"


W, H = 320, 720


def make(**kw) -> Controller:
    cfg = load_config("config/archive/real_car_slow_turnfix.json")
    cfg.controller.steer_curve = None   # these tests work in raw Wheel % (no measured curve)
    for k, v in kw.items():
        assert hasattr(cfg.controller, k), k
        setattr(cfg.controller, k, v)
    return Controller(cfg.controller, W, H)


def straight(x_shift: float = 0.0) -> Detection:
    return Detection(CENTER, np.array([0.0, 0.0, W / 2.0 + x_shift]), visible_top=100, support_top=100, half_lane=44.0)


def lost() -> Detection:
    return Detection(DET_LOST, np.array([0.0, 0.0, W / 2.0]), visible_top=100, support_top=100)


def path_det(pts: np.ndarray) -> Detection:
    return Detection(CENTER, np.array([0.0, 0.0, W / 2.0]), path_pts=pts, half_lane=44.0)


def test_real_car_profiles_compensate_the_measured_latency():
    for name in ("slow", "slow_turnfix", "medium", "whiteboard"):
        c = load_config(_profile_cfg(name)).controller
        assert 0.3 <= c.latency_s <= 0.6, name
        assert c.lost_follow_path, name
    assert load_config().controller.latency_s == 0.0      # simulator / default: off


def test_motion_model_straight_and_turning():
    ctl = make(steer_left_scale=1.0, steer_right_scale=1.0, steer_center_deg=0.0)
    c = ctl.cfg
    ctl.cmd_hist = [(0.0, 50.0, 50.0)]
    x, y, th = ctl._cmd_pose(0.0, 1.0)
    assert x == pytest.approx(0.0, abs=1e-6) and th == pytest.approx(0.0, abs=1e-9)
    assert -y == pytest.approx(c.motion_px_s_per_pct * (50.0 - c.motion_dead_pct), rel=1e-6)

    ctl.cmd_hist = [(0.0, 100.0, 50.0)]                    # full right
    x, y, th = ctl._cmd_pose(0.0, 0.5)
    assert th > 0.1 and x > 0.0 and y < 0.0
    ctl.cmd_hist = [(0.0, 0.0, 50.0)]                      # full left: mirror image
    xl, yl, thl = ctl._cmd_pose(0.0, 0.5)
    assert (xl, yl, thl) == pytest.approx((-x, y, -th))

    ctl.cmd_hist = [(0.0, 50.0, c.motion_dead_pct - 1.0)]  # below the dead zone: no motion
    assert ctl._cmd_pose(0.0, 1.0) == (0.0, 0.0, 0.0)


def test_commands_switch_inside_the_interval():
    ctl = make()
    ctl.cmd_hist = [(0.0, 50.0, 50.0), (0.5, 50.0, 0.0)]   # drive 0.5 s, then stop
    _, y_half, _ = ctl._cmd_pose(0.0, 0.5)
    _, y_all, _ = ctl._cmd_pose(0.0, 2.0)
    assert y_all == pytest.approx(y_half)


def test_pose_frame_round_trip():
    ctl = make()
    pose = (12.0, -80.0, math.radians(25.0))
    pts = np.array([[100.0, 300.0], [200.0, 600.0]])
    moved = ctl._to_pose_frame(pts, pose)
    for p, q in zip(pts, moved):
        assert ctl._from_pose_frame(tuple(q), pose) == pytest.approx(tuple(p))
    # the predicted car position itself maps to the car point (w/2, h)
    car = np.array([[W / 2.0 + pose[0], H + pose[1]]])
    assert ctl._to_pose_frame(car, pose)[0] == pytest.approx((W / 2.0, H))


def test_turn_exit_unwinds_earlier_with_latency_compensation():
    """Wheels still turned hard right from the turn (commands not yet acted on),
    road ahead now straight: the compensated controller already steers back."""
    def wheel_after_turn(latency_s):
        ctl = make(latency_s=latency_s, max_wheel_rate_per_s=0.0)
        for i in range(13):                                # 0.5 s of full right lock
            ctl._record_cmd(i * 0.04, 100.0, 50.0)
        ctl.last_wheel, ctl.last_speed = 100.0, 50.0
        ctl.prev_t = 0.48
        return ctl.update(straight(), 0.52).wheel

    plain, comp = wheel_after_turn(0.0), wheel_after_turn(0.5)
    assert comp < plain - 10.0
    assert comp < 50.0                                     # counter-steer: the car will overshoot


def test_lost_follows_the_remembered_path_and_exits_straight():
    """A right curve that leaves the camera: the car finishes the turn it saw and then
    straightens - it does not stay at full lock until the timeout."""
    ctl = make(latency_s=0.0, lost_turn_speed=70.0, lost_turn_timeout_s=3.5, motion_px_s_per_pct=3.0,
               steer_left_scale=1.0, steer_right_scale=1.0, steer_map_real_lock=False)
    s = np.linspace(0.0, 1.0, 20)
    ang = np.radians(60.0) * s                                # 60 deg right bend over ~300 px
    xs = W / 2.0 + np.cumsum(np.sin(ang)) * 15.0
    ys = H - np.cumsum(np.cos(ang)) * 15.0
    det = path_det(np.column_stack([xs, ys]))
    t = 0.0
    for _ in range(5):
        ctl.update(det, t)
        t += 0.04
    wheels = []
    for _ in range(80):                                       # 3.2 s lost (< lost_turn_timeout_s)
        c = ctl.update(lost(), t)
        t += 0.04
        assert c.state == LOST
        wheels.append(c.wheel)
    assert max(wheels[:5]) > 60.0                             # keeps turning right first
    assert abs(wheels[-1] - 50.0) < 12.0                      # ...then leaves the turn straight
    assert min(wheels) > 40.0                                 # never swings to the other side
    assert ctl.update(lost(), t + 1.0).state == STOPPED       # REQ-11 timeout still applies


def test_full_lock_mechanism_still_available_when_follow_is_off():
    ctl = make(lost_follow_path=False, latency_s=0.0)
    for i in range(25):
        ctl.update(straight(90.0), i * 0.04)
    assert ctl.update(lost(), 1.0).wheel == pytest.approx(100.0)


def test_real_lock_is_per_side_and_symmetric():
    """v0.7c: the car turns 13 cm both ways at full lock (turn_circle_test, 2026-12-08);
    the lock is still per side (steer_left_scale / steer_right_scale)."""
    ctl = make()
    c = ctl.cfg
    assert c.steer_map_real_lock
    assert c.steer_left_scale == c.steer_right_scale < 1.0
    ctl.cmd_hist = [(0.0, 0.0, 50.0)]
    _, _, th_left = ctl._cmd_pose(0.0, 0.5)
    ctl.cmd_hist = [(0.0, 100.0, 50.0)]
    _, _, th_right = ctl._cmd_pose(0.0, 0.5)
    assert -th_left == pytest.approx(th_right, rel=0.02)   # same turn both ways


def test_real_lock_mapping_asks_for_more_wheel_in_a_curve():
    """The car turns less than max_steer_deg, so the same wanted turn needs more Wheel."""
    s = np.linspace(0.0, 1.0, 20)
    ang = np.radians(-50.0) * s                             # left bend
    pts = np.column_stack([W / 2.0 + np.cumsum(np.sin(ang)) * 15.0, H - np.cumsum(np.cos(ang)) * 15.0])
    old = make(latency_s=0.0, steer_map_real_lock=False, sharp_commit_frac=0.0).update(path_det(pts), 0.0).wheel
    new = make(latency_s=0.0, sharp_commit_frac=0.0).update(path_det(pts), 0.0).wheel
    assert new < old < 50.0


def test_twin_of_the_real_car_stays_on_a_track_it_can_turn():
    """Whiteboard simulator set up as the measured real car (v0.7b: delay, speed, and the
    measured steering - straight at Wheel ~30 %, weak left), on the real-track layout
    enlarged x5 (curves the measured lock can make)."""
    from mobilcar.whiteboard_sim import REAL_CAR_TWIN_V3, run_whiteboard_sim

    cfg = load_config("config/archive/real_car_slow_turnfix.json")
    res, _ = run_whiteboard_sim(cfg, preset="real_whiteboard@5", max_seconds=40.0, show=False,
                                stop_on_lap=False, **REAL_CAR_TWIN_V3)
    assert res.off_track_pct == 0.0
    assert res.mean_abs_err_px < 6.0
    assert res.progress_pct > 5.0


def test_speed_meter_measures_road_motion():
    """v0.7: phase correlation of consecutive bird frames gives the real speed."""
    import numpy as np
    from mobilcar.odometry import SpeedMeter
    rng = np.random.default_rng(1)
    world = (rng.random((3000, 320)) * 255).astype(np.uint8)
    world = cv2.GaussianBlur(world, (0, 0), 2)
    m = SpeedMeter(720)
    v = None
    for i in range(30):                        # 4 px per frame at 25 fps = 100 px/s
        y = 2000 - 4 * i
        v = m.update(world[y:y + 720], i * 0.04)
    assert v is not None and abs(v - 100.0) < 10.0


def test_measured_speed_scales_model_and_lookahead():
    """A car measured 2x faster than modelled: the motion model doubles, and with
    lookahead_time_s the target point moves farther ahead."""
    cfg = load_config("config/archive/real_car_medium.json")
    c = cfg.controller
    ctl = Controller(c, cfg.roi.bird_width, cfg.roi.bird_height)
    for i in range(80):
        ctl._record_cmd(i * 0.04, 50.0, 52.0)
    v_model = ctl._speed_px_s(52.0)
    for i in range(80, 300):
        t = i * 0.04
        ctl._record_cmd(t, 50.0, 52.0)
        ctl.observe_speed(2.0 * v_model, t)
    assert abs(ctl.motion_scale - 2.0) < 0.1
    pts = np.column_stack([np.full(40, 160.0), np.linspace(720, 0, 40)]) + np.array([[30.0, 0.0]])
    ctl.last_speed = 52.0
    _, far = ctl.pure_pursuit(pts, 0.04)
    ctl.motion_scale = 1.0
    _, near = ctl.pure_pursuit(pts, 0.04)
    assert far[1] < near[1] - 40               # farther up the image


def test_steer_curve_from_center_byte():
    """v0.7b: the servo is linear in the byte; straight at steering_center_byte."""
    from mobilcar.config import derive_steer_curve
    cfg = load_config("config/real_car_slow.json")
    cfg.controller.steer_curve = None
    cfg.car.steering_min_byte = 0x40                  # the old range: left limited at 0x40
    cfg.car.steering_center_byte = 0x66
    curve = derive_steer_curve(cfg)
    (w0, a0), (wc, ac), (w1, a1) = curve
    assert ac == 0.0 and 25.0 < wc < 35.0             # straight around Wheel 30 %
    assert a1 > 2.0 * abs(a0) > 0.0                   # left much weaker than right
    cfg.car.steering_min_byte = 0x10                  # more left travel -> almost symmetric
    (_, a0b), (wcb, _), _ = derive_steer_curve(cfg)
    assert abs(a0b) > 2.0 * abs(a0) and 45.0 < wcb < 52.0


def test_linear_wheel_round_trip_and_straight():
    cfg = load_config("config/real_car_slow.json")
    from mobilcar.config import derive_steer_curve
    cfg.controller.steer_curve = derive_steer_curve(cfg)
    ctl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    straight = ctl._lin_to_wheel(50.0)
    # measured curve (calibrate_motion 2026-12-08 09:45): straight at Wheel ~53 % (~0x75)
    assert abs(ctl._wheel_angle_deg(straight)) < 1e-6 and 50.0 < straight < 56.0
    assert ctl._lin_to_wheel(0.0) == 0.0 and ctl._lin_to_wheel(100.0) == 100.0
    for w in (5.0, 30.0, 49.0, 51.0, 80.0):
        assert abs(ctl._wheel_to_lin(ctl._lin_to_wheel(w)) - w) < 1e-6


def test_sharp_turn_holds_lock_and_never_steers_out():
    """v0.7b: a curve at the car sharper than the lock -> full lock into it, even when
    the near center line is on the outside (the car is on the inside of the turn)."""
    cfg = load_config("config/real_car_slow.json")
    c = cfg.controller
    c.sharp_commit_frac = 0.9    # the feature (off in the real-car profiles since v0.7c: it overturned)
    ctl = Controller(c, cfg.roi.bird_width, cfg.roi.bird_height)
    ctl.last_speed = 50.0
    # center line 25 px to the RIGHT of the car, then a tight LEFT hairpin (R 80 px)
    ang = np.linspace(0.0, np.pi, 40)
    straight = np.column_stack([np.full(6, 185.0), np.linspace(720, 620, 6)])
    arc = np.column_stack([105.0 + 80.0 * np.cos(ang), 620.0 - 80.0 * np.sin(ang)])
    pts = np.vstack([straight, arc[1:]])
    w_on, _ = ctl.pure_pursuit(pts, 0.04)
    c.sharp_commit_frac = 0.0
    w_off, _ = ctl.pure_pursuit(pts, 0.04)
    assert w_off > 50.0          # plain Pure Pursuit goes for the line on the right
    assert w_on <= 1.0           # held full left
