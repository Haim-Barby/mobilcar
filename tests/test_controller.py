"""REQ-07, 08, 10, 11, 22: steering sign, speed, and line-lost behaviour."""

import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import Controller, LOST, STOPPED, TRACKING, lost_timeout
from mobilcar.lane_detector import CENTER, EDGES, ONE_EDGE, Detection, LOST as DET_LOST
from mobilcar.pipeline import LanePipeline
from synthetic import make_frame


@pytest.fixture
def cfg():
    return load_config()


def wheel_for(cfg, frames=3, **kwargs):
    """Run a few identical frames (20 fps). Speed ramps up from 0, so tests
    that look at Speed use enough frames for the ramp to finish."""
    pipe = LanePipeline(cfg)
    frame = make_frame(cfg, **kwargs)
    res = None
    for i in range(frames):
        res = pipe.step(frame, i * 0.05)
    return res.command


def test_straight_is_about_50(cfg):
    cmd = wheel_for(cfg, frames=60)          # 3 s: ramp to full speed done
    assert abs(cmd.wheel - 50) < 3
    assert cmd.speed == pytest.approx(cfg.controller.speed_straight_max, abs=3)


def test_line_on_right_steers_right(cfg):
    assert wheel_for(cfg, shift=40.0).wheel > 55


def test_line_on_left_steers_left(cfg):
    assert wheel_for(cfg, shift=-40.0).wheel < 45


def test_curve_right_steers_right_and_slows(cfg):
    cmd = wheel_for(cfg, frames=60, curve=250.0)
    assert cmd.wheel > 55
    assert cmd.speed < cfg.controller.speed_straight_max - 10


def test_commands_in_range(cfg):
    for shift in (-150.0, 150.0):
        cmd = wheel_for(cfg, frames=60, shift=shift)
        assert 0 <= cmd.wheel <= 100
        assert cfg.controller.speed_curve_min <= cmd.speed <= cfg.controller.speed_straight_max


@pytest.mark.parametrize("speed,expected", [(50, 0.5), (100, 0.25), (25, 1.0), (10, 1.0),
                                            (0, 1.0), (200, 0.25), (40, 0.625)])
def test_lost_timeout_formula(cfg, speed, expected):
    assert lost_timeout(cfg.controller, speed) == pytest.approx(expected)


def straight_det(cfg):
    w = cfg.roi.bird_width
    return Detection(CENTER, np.array([0.0, 0.0, w / 2.0 + 30]))  # line a bit to the right


def test_line_lost_slow_down_keep_direction_then_stop(cfg):
    ctl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    ctl.last_speed = 60.0                    # already driving
    tracking = ctl.update(straight_det(cfg), 0.0)
    assert tracking.state == TRACKING and tracking.speed > 0
    lost = Detection(DET_LOST, None)
    timeout = lost_timeout(cfg.controller, tracking.speed)

    first = ctl.update(lost, 0.05)
    assert first.state == LOST
    assert first.speed == pytest.approx(0.5 * tracking.speed)      # REQ-10
    assert first.wheel == pytest.approx(tracking.wheel)            # REQ-22

    before = ctl.update(lost, 0.05 + timeout - 0.01)
    assert before.state == LOST and before.speed > 0

    after = ctl.update(lost, 0.05 + timeout + 0.01)
    assert after.state == STOPPED and after.speed == 0             # REQ-11


def stopped_controller(cfg):
    ctl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    ctl.last_speed = 60.0
    ctl.update(straight_det(cfg), 0.0)
    ctl.update(Detection(DET_LOST, None), 0.1)
    assert ctl.update(Detection(DET_LOST, None), 2.0).state == STOPPED
    return ctl


def test_resume_only_after_n_good_frames(cfg):
    """REQ-26: after a stop, resume_frames frames in a row with the center line."""
    ctl = stopped_controller(cfg)
    n = cfg.controller.resume_frames
    t = 2.0
    for _ in range(n - 1):
        t += 0.05
        cmd = ctl.update(straight_det(cfg), t)
        assert cmd.state == STOPPED and cmd.speed == 0
        assert cmd.lookahead is not None                        # the lane is still shown
    cmd = ctl.update(straight_det(cfg), t + 0.05)
    assert cmd.state == TRACKING
    assert 0 < cmd.speed <= cfg.controller.accel_per_s * 0.05 + 1e-6   # ramps up from 0


def test_resume_count_restarts_on_a_weak_frame(cfg):
    """A frame with only one edge line, or no cue, restarts the count."""
    ctl = stopped_controller(cfg)
    n = cfg.controller.resume_frames
    one_edge = Detection(ONE_EDGE, straight_det(cfg).poly)
    t = 2.0
    for weak in (one_edge, Detection(DET_LOST, None)):
        for _ in range(n - 1):
            t += 0.05
            assert ctl.update(straight_det(cfg), t).state == STOPPED
        t += 0.05
        assert ctl.update(weak, t).state == STOPPED and ctl.good_frames == 0
    for _ in range(n - 1):
        t += 0.05
        assert ctl.update(straight_det(cfg), t).state == STOPPED
    assert ctl.update(straight_det(cfg), t + 0.05).state == TRACKING


def test_both_edges_count_as_good_frames(cfg):
    ctl = stopped_controller(cfg)
    edges = Detection(EDGES, straight_det(cfg).poly)
    cmds = [ctl.update(edges, 2.0 + 0.05 * (i + 1)) for i in range(cfg.controller.resume_frames)]
    assert [c.state for c in cmds] == [STOPPED] * (len(cmds) - 1) + [TRACKING]


def test_no_stop_no_wait(cfg):
    """A short loss (no stop) does not need good frames: tracking at once."""
    ctl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    ctl.last_speed = 60.0
    ctl.update(straight_det(cfg), 0.0)
    assert ctl.update(Detection(DET_LOST, None), 0.05).state == LOST
    assert ctl.update(straight_det(cfg), 0.1).state == TRACKING


def test_lost_from_start_stops_after_1s(cfg):
    """Speed 0 before the loss -> timeout 1.0 s."""
    ctl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    lost = Detection(DET_LOST, None)
    assert ctl.update(lost, 0.0).state == LOST
    assert ctl.update(lost, 0.99).state == LOST
    assert ctl.update(lost, 1.01).state == STOPPED
