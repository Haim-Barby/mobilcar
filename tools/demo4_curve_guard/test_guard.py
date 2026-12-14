"""Offline checks. Run with .venv/bin/python -m pytest tools/demo4_curve_guard."""

import numpy as np
import pytest

from drive import CurveGuard, Demo4Pipeline, PROFILE, asg_engine, demo17
from mobilcar.config import load_config
from mobilcar.curve_lane import CurveResult


def path(angle=0, far=0.0, n=5, turn=0):
    # Sample an arc with the given change of heading between first and last links.
    headings = np.linspace(0, np.radians(angle), n - 1)
    links = 0.02 * np.column_stack([np.sin(headings), np.cos(headings)])
    pts = np.vstack([[0, 0], np.cumsum(links, axis=0)]) + [0, 0.1]
    return CurveResult(chain=pts, centre=pts, source="center", path_turn_deg=angle, e_far=far, turn=turn)


@pytest.fixture
def guard():
    return CurveGuard(demo17.load_demo17(PROFILE))


def approach(g, side=1, wheel=30, far=-0.5):
    for t, angle, n in [(0, 33, 5), (0.08, 13, 3), (0.16, 36, 3)]:
        g.steer(wheel, t, "pass", True, far, 0.2, path(side * angle, -0.2 * side, n))


@pytest.mark.parametrize("side", [1, -1])
def test_moderate_curve_needs_confirmation_then_releases(guard, side):
    # Model the 69.49 s HOLD with no 60-degree cue, and its mirror image.
    approach(guard, side, 50 - 20 * side, -0.5 * side)
    wrong = 50 - 50 * side
    def hold(t, cr):
        return guard.steer(wrong, t, "hold", False, -3 * side, -1.6 * side, cr)
    assert hold(0.2, path(0, 0.16 * side, 3)) == 50 - 5 * side
    assert guard.tag == "/wait"
    assert hold(0.27, path(0, 0.65 * side, 6)) == 100 - wrong
    assert guard.tag == "/arc"
    assert hold(0.9, CurveResult()) == 100 - wrong
    assert guard.steer(43, 1, "pass", True, 0.1, 0, CurveResult()) == 43
    assert hold(1.04, CurveResult()) == wrong


def test_expired_lock(guard):
    approach(guard)
    assert guard.steer(0, 0.2, "hold", False, -3, -1, path(0, 0.7)) == 100
    assert guard.steer(0, 2.21, "hold", False, -3, -1, CurveResult()) == 0


def test_confirmation_expires(guard):
    approach(guard)
    assert guard.steer(0, 0.2, "hold", False, -3, -1, CurveResult()) == 45
    assert guard.steer(0, 0.37, "hold", False, -3, -1, path(0, 0.8)) == 0


@pytest.mark.parametrize("wheel,far,t", [(0, -0.6, 0.2), (30, -2, 0.2), (30, -0.6, 0.5)])
def test_respect_commitment_and_stale_observations(guard, wheel, far, t):
    approach(guard, wheel=wheel, far=far)
    assert guard.steer(0, t, "hold", False, -3, -1, path(0, 0.7)) == 0


@pytest.mark.parametrize("angles", [[30], [30, -30], [15, 15]])
def test_weak_or_mixed_evidence(guard, angles):
    for i, angle in enumerate(angles):
        guard.steer(30, i * 0.04, "pass", True, -0.5, 0, path(angle))
    assert guard.steer(0, 0.1, "hold", False, -3, -1, path(0, 0.7)) == 0


def test_opposite_cue_cancels_wait(guard):
    approach(guard)
    assert guard.steer(0, 0.2, "hold", False, -3, -1, path(-45, 0.6)) == 0
    assert guard.steer(0, 0.25, "hold", False, -3, -1, path(0, 0.6)) == 0


def test_ease_only_while_centered(guard):
    assert guard.steer(77, 0, "pass", True, 0.4, 0, path(-30, -0.3)) == 77
    assert guard.steer(77, 0.04, "pass", True, 0.4, 0, path(-45, -0.7)) == 55
    assert guard.tag == "/ease"
    assert guard.steer(77, 0.08, "pass", True, 0.4, 0.8, path(-45, -0.7)) == 77
    assert guard.steer(20, 0.12, "pass", True, 0.4, 0, path(-45, -0.7)) == 20


def test_demo2_sharp_cue_kept(guard):
    for t in [0, 0.04]:
        guard.steer(30, t, "pass", True, -0.7, 0, path(75, 0.1, turn=1))
    assert guard.steer(0, 0.08, "hold", False, -3, -1, CurveResult()) == 100
    assert guard.tag == "/cside"


def test_local_pipeline_does_not_install_guards_on_other_demos():
    cfg = load_config(PROFILE)
    pipe = Demo4Pipeline(cfg)
    assert type(asg_engine.make_pipeline(cfg)) is asg_engine.AsgPipeline
    assert pipe.hold_flip(70, 0, "pass", True, 2) == 70
    assert pipe.hold_flip(0, 0.04, "hold", False, -3) == 100
    assert pipe.mirror.active


def test_live_launcher_uses_local_pipeline_and_saves_diagnostics(monkeypatch, tmp_path):
    import drive

    original = asg_engine.make_pipeline

    def fake_live(url, cfg, out, *, drive, record):
        assert drive and record and url == cfg.video.rtsp_url
        pipe = asg_engine.make_pipeline(cfg)
        assert isinstance(pipe, Demo4Pipeline)
        result = pipe.step(np.zeros((360, 640, 3), dtype=np.uint8), 0.04, render=False)
        assert result.command.speed == 0
        return tmp_path

    monkeypatch.setattr(drive.pipeline, "run_live", fake_live)
    monkeypatch.setattr(drive.sys, "argv", ["drive.py", "--drive"])
    monkeypatch.setattr(drive.sys, "platform", "linux")  # skip opening Finder
    drive.main()
    assert asg_engine.make_pipeline is original
    assert len((tmp_path / "curve_guard.csv").read_text().splitlines()) == 2


def test_balance_adapts_after_startup_and_does_not_learn_floor():
    from drive import PinkBalance

    wb = PinkBalance()
    grey = np.full((360, 640, 3), 100, np.uint8)
    assert wb.update(grey) is None
    # Measured board colors at startup and after exposure settled in the hallway.
    for color in [(120, 77, 192), (127, 100, 161)]:
        frame = grey.copy()
        frame[:, 80:560] = color
        for _ in range(12):
            gains = wb.update(frame)
        assert np.allclose(gains * color, 200, atol=3)
        assert wb.share == pytest.approx(0.75)
    assert np.array_equal(wb.update(grey), gains)
    assert wb.share == 0


def test_stop_debounces_floor_and_requires_stable_lane_to_restart():
    from drive import BoardStop

    stop = BoardStop()
    assert stop.update(0, 0.8, True)
    assert not stop.update(0.2, 0.8, True)
    assert not stop.update(0.3, 0.02, False)
    assert not stop.update(0.4, 0.7, False)
    assert not stop.update(0.5, 0.1, True)
    assert stop.update(0.7, 0.05, True)
    assert stop.update(0.8, 0.8, False)
    assert stop.update(1.0, 0.8, True)
    assert stop.update(1.1, 0.8, False)
    assert stop.update(1.2, 0.8, True)
    assert not stop.update(1.4, 0.8, True)


def test_sharp_curve_can_ease_before_dashes_cross_center(guard):
    # The first right turn in the 22:25 run was visible while the car still steered left.
    guard.steer(80, 0, "pass", True, -0.2, 0.1, path(62, 0.02, 6, 1))
    assert guard.steer(13, 0.04, "pass", True, -0.48, -0.03, path(65, -0.05, 5, 1)) == 45
    assert guard.tag == "/ease"
    assert guard.steer(13, 0.08, "pass", True, -0.48, -0.03, path(15, -0.05, 5, 1)) == 13


def test_isolated_jump_after_hold_does_not_arm_mirror():
    pipe = Demo4Pipeline(load_config(PROFILE))
    pipe._last_hold, pipe._last_wheel = True, 0.0
    pipe.curve.sample = (1.82, CurveResult())
    pipe.hold_flip(50, 0.0, "pass", True, 3.18)
    pipe.curve.sample = (-1.62, CurveResult())
    assert pipe.hold_flip(0, 0.04, "hold", False, -2.94) == 0
    assert not pipe.mirror.active


def test_lost_track_cannot_restart_on_a_single_frame():
    from drive import BoardStop

    stop = BoardStop()
    stop.update(0, 0.8, True)
    assert not stop.update(0.2, 0.8, True)
    assert stop.update(0.3, 0.8, False, lost=True)
    assert stop.update(0.4, 0.8, True)
    assert stop.update(0.5, 0.8, False)
    assert stop.update(0.6, 0.8, True)
    assert not stop.update(0.8, 0.8, True)
