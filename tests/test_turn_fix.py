"""Tests for the unified controller: speed planning, steering smoothing,
and the single simple line-lost / turn-continuation mechanism."""

import numpy as np
import pytest

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import Controller, LOST, STOPPED, TRACKING
from mobilcar.lane_detector import CENTER, EDGES, ONE_EDGE, LOST as DET_LOST, Detection

W, H = 320, 720


def det_at(x_shift: float, source=CENTER) -> Detection:
    """Straight center path shifted x_shift bird px from image center."""
    poly = np.array([0.0, 0.0, W / 2.0 + x_shift])
    return Detection(source, poly, visible_top=100, support_top=100, half_lane=44.0)


def lost_det() -> Detection:
    return Detection(DET_LOST, np.array([0.0, 0.0, W / 2.0]), visible_top=100, support_top=100)


def make(**kw) -> Controller:
    cfg = load_config("config/real_car_slow.json")
    cfg.controller.steer_curve = None   # these tests work in raw Wheel % (no measured curve)
    for k, v in kw.items():
        assert hasattr(cfg.controller, k), k
        setattr(cfg.controller, k, v)
    return Controller(cfg.controller, W, H)


def run(ctl, dets, t0=0.0, dt=0.04):
    return [ctl.update(d, t0 + i * dt) for i, d in enumerate(dets)]


def test_turn_continuation_is_off_by_default():
    c = ControllerConfig()
    assert c.lost_turn_speed == 0.0
    assert c.lost_turn_timeout_s == 0.0


def test_default_lost_behaviour_matches_req10_req22():
    ctl = make(lost_turn_speed=0.0, lost_turn_timeout_s=0.0)
    run(ctl, [det_at(90.0)] * 25)
    w_before = ctl.last_wheel
    out = run(ctl, [lost_det()] * 5, t0=1.0)
    assert out[0].state == LOST and out[0].wheel == pytest.approx(w_before)
    assert out[0].speed == pytest.approx(ctl.lost_ref_speed * ctl.cfg.lost_speed_factor)


def test_speed_slows_in_turns_and_accelerates_cleanly_on_straights():
    straight = run(make(), [det_at(0.0)] * 80)[-1]
    hard = run(make(), [det_at(90.0)] * 80)[-1]
    assert abs(hard.wheel - 50.0) > 25.0
    assert hard.speed < straight.speed - 10.0
    assert straight.speed == pytest.approx(make().cfg.speed_straight_max, abs=1.0)


def test_lost_in_turn_goes_full_lock_into_last_seen_dir_then_stops_at_timeout():
    ctl = make(lost_turn_min_dev=12.0, lost_turn_speed=34.0, lost_turn_timeout_s=1.5,
               lost_follow_path=False)   # the full-lock mechanism (v0.7 configs follow the path)
    run(ctl, [det_at(90.0)] * 25)
    assert ctl.last_wheel > 70.0

    t0 = 1.0
    c0 = ctl.update(lost_det(), t0)
    assert c0.state == LOST
    assert c0.wheel == pytest.approx(100.0)   # full lock right into last seen direction
    assert c0.speed == pytest.approx(34.0)

    # Keeps full lock right at creep speed before timeout
    c1 = ctl.update(lost_det(), t0 + 1.2)
    assert c1.state == LOST
    assert c1.wheel == pytest.approx(100.0)
    assert c1.speed == pytest.approx(34.0)

    # Stops cleanly after timeout
    c2 = ctl.update(lost_det(), t0 + 1.6)
    assert c2.state == STOPPED
    assert c2.speed == 0.0


def test_lost_in_curve_uses_last_seen_line_direction_even_before_hard_wheel():
    """Even if wheel was mild right before a sharp left curve exited the frame,
    last_turn_dir remembers the curve direction and commands full 0% left search."""
    ctl = make(lost_turn_min_dev=20.0, lost_turn_speed=34.0, lost_turn_timeout_s=1.8,
               lost_follow_path=False)
    ys = np.linspace(700.0, 460.0, 15)
    xs = 160.0 - 0.0012 * (700.0 - ys) ** 2
    pts_left = np.column_stack([xs, ys])
    det_curve = Detection(CENTER, np.array([0.0, 0.0, 160.0]), path_pts=pts_left, half_lane=44.0)
    for i in range(6):
        ctl.update(det_curve, i * 0.04)
    assert ctl.last_turn_dir == -1

    c_lost = ctl.update(lost_det(), 0.28)
    assert c_lost.state == LOST
    assert c_lost.wheel == pytest.approx(0.0)
    assert c_lost.speed == pytest.approx(34.0)


def test_lost_in_turn_immediately_resumes_when_road_returns():
    ctl = make(lost_turn_min_dev=15.0, lost_turn_speed=34.0, lost_turn_timeout_s=1.8)
    run(ctl, [det_at(90.0)] * 25)
    c_lost = ctl.update(lost_det(), 1.0)
    assert c_lost.state == LOST

    # Road reappears straight ahead -> immediately exits LOST and steers back toward straight
    c_back = ctl.update(det_at(0.0), 1.04)
    assert c_back.state == TRACKING
    assert c_back.wheel < c_lost.wheel


def test_lost_on_straight_uses_req10_half_speed_not_turn_timeout():
    ctl = make(lost_turn_min_dev=15.0, lost_turn_speed=34.0, lost_turn_timeout_s=2.0)
    run(ctl, [det_at(0.0)] * 40)
    ref = ctl.last_speed
    c0 = ctl.update(lost_det(), 2.0)
    assert c0.state == LOST
    assert abs(c0.wheel - ctl._wheel_for_angle(0.0)) < 3.0     # really straight (servo 1 deg left at 50 %)
    assert c0.speed == pytest.approx(ref * ctl.cfg.lost_speed_factor)
    # Stops at standard REQ-11 timeout (< 1.0 s), not 2.0 s
    c1 = ctl.update(lost_det(), 3.1)
    assert c1.state == STOPPED and c1.speed == 0.0


def test_after_stop_requires_resume_frames_of_confident_cues():
    ctl = make(resume_frames=3, lost_turn_timeout_s=0.5)
    run(ctl, [det_at(80.0)] * 25)
    ctl.update(lost_det(), 1.0)
    assert ctl.update(lost_det(), 1.6).state == STOPPED

    # ONE_EDGE resets count, CENTER builds it to resume_frames
    assert ctl.update(det_at(0.0, ONE_EDGE), 1.64).state == STOPPED
    assert ctl.update(det_at(0.0, CENTER), 1.68).state == STOPPED
    assert ctl.update(det_at(0.0, EDGES), 1.72).state == STOPPED
    resumed = ctl.update(det_at(0.0, CENTER), 1.76)
    assert resumed.state == TRACKING and resumed.speed > 0.0


def test_real_profiles_ordered_slow_medium_fast():
    slow = load_config("config/real_car_slow.json")
    med = load_config("config/archive/real_car_medium.json")
    fast = load_config("config/archive/real_car_whiteboard.json")
    assert slow.controller.speed_straight_max < med.controller.speed_straight_max < fast.controller.speed_straight_max
    assert slow.controller.speed_curve_min < med.controller.speed_curve_min < fast.controller.speed_curve_min
    assert slow.car.throttle_max_byte < med.car.throttle_max_byte < fast.car.throttle_max_byte


def test_border_continues_through_broken_hairpin_pieces():
    """v0.7: the far part of a hairpin border, broken into short pieces, extends the border."""
    import numpy as np
    from mobilcar.lane_detector import chain_border_fragments
    border = np.array([[200.0, 700.0], [200.0, 600.0], [195.0, 500.0], [180.0, 420.0]])
    ang = np.radians(np.arange(0, 181, 2))
    arc = np.column_stack([120 + 60 * np.cos(ang), 420 - 80 * np.sin(ang)])   # turns left over the top
    pieces = []
    for a in range(0, len(arc) - 12, 18):                                      # pieces with gaps
        seg = arc[a:a + 12]
        pieces.append((seg[:, 0], seg[:, 1]))
    dash = (np.array([150.0, 152.0, 154.0]), np.array([520.0, 500.0, 480.0]))  # a center dash: not taken
    used: set[int] = set()
    ext = chain_border_fragments(border, pieces + [dash], used)
    assert len(pieces) not in used
    assert ext[:, 1].min() < 360.0           # reaches over the top of the hairpin
    assert ext[-1, 0] < 140.0                # and comes back down the other side


def _left_corner() -> Detection:
    ys = np.arange(H, 299, -20.0)
    xs = W / 2.0 - (H - ys) ** 2 / 250.0
    return Detection(CENTER, np.polyfit(ys, xs, 2), visible_top=300, support_top=300,
                     half_lane=44.0, dash_count=6)


@pytest.mark.parametrize("hold", [True, False])
def test_corner_hold_keeps_the_lock_when_the_camera_looks_past_the_corner(hold):
    """Run 2026-12-08 11:39: mid-corner the camera looked at the floor past the board's
    edge; one-edge / lost / memory cues released the lock and the car drove off. With
    corner_hold the lock stays until the motion model has turned through the corner."""
    ctl = make(corner_hold=hold)
    cmds = run(ctl, [det_at(0.0)] * 10 + [_left_corner()] * 20)
    assert cmds[-1].wheel <= 5.0, "precondition: the sharp corner puts the wheel at the left lock"
    # the camera now sees an edge to the right that looks straight (would steer right)
    after = run(ctl, [det_at(40.0, source=ONE_EDGE)] * 8 + [lost_det()] * 4, t0=30 * 0.04)
    if hold:
        assert max(c.wheel for c in after) <= 5.0
    else:
        assert max(c.wheel for c in after) > 20.0


def test_corner_hold_ends_after_the_turn():
    """The hold is bounded: after corner_hold_max_deg / max_s it lets normal control back."""
    ctl = make(corner_hold=True)
    run(ctl, [det_at(0.0)] * 10 + [_left_corner()] * 20)
    after = run(ctl, [det_at(40.0, source=CENTER)] * 120, t0=30 * 0.04)
    assert after[-1].wheel > 55.0


def test_corner_hold_lets_go_for_the_next_bend_of_an_s():
    """Run 2026-12-08 11:50: holding the right lock through the dip while
    the camera already showed the sharp left lobe threw the car off. A sharp curve the
    other way ends the hold."""
    ctl = make(corner_hold=True)
    ys = np.arange(H, 299, -20.0)
    right = Detection(CENTER, np.polyfit(ys, W / 2.0 + (H - ys) ** 2 / 250.0, 2), visible_top=300,
                      support_top=300, half_lane=44.0, dash_count=6)
    cmds = run(ctl, [det_at(0.0)] * 10 + [right] * 20)
    assert cmds[-1].wheel >= 95.0
    after = run(ctl, [_left_corner()] * 15, t0=30 * 0.04)
    assert min(c.wheel for c in after) <= 10.0
