"""Lap controller v1.0 (src/mobilcar/lap_controller.py): geometry, planning, line handling.

The closed-loop lap itself is checked in the simulator (tools/sim_matrix.py, ASG4_OOP twin of
the car on the home board); these tests pin the pieces it relies on.
"""

from pathlib import Path

import numpy as np
import pytest

from mobilcar.config import Config, load_config
from mobilcar.controller import LOST, STOPPED, TRACKING
from mobilcar.lane_detector import CENTER, EDGES, ONE_EDGE, Detection
from mobilcar.lap_controller import LapController

ROOT = Path(__file__).resolve().parents[1]
W, H = 320, 720


@pytest.fixture
def ctl():
    return LapController(load_config(ROOT / "config/archive/real_car_lap.json"), W, H)


def _det(ctl, pts_m, source=CENTER, left=None, right=None):
    """A detection whose centre line (and edges) are given in metres, car frame."""
    bird = ctl.car_to_bird(np.asarray(pts_m, float))
    d = Detection(source, np.array([0.0, 0.0, W / 2.0]), path_pts=bird)
    if left is not None:
        d.left_pts, d.left_measured = ctl.car_to_bird(np.asarray(left, float)), True
    if right is not None:
        d.right_pts, d.right_measured = ctl.car_to_bird(np.asarray(right, float)), True
    return d


def _straight(y=0.0, x0=0.06, x1=0.45, n=30):
    x = np.linspace(x0, x1, n)
    return np.column_stack([x, np.full(n, y)])


def test_real_config_enables_lap_controller_and_pipeline_uses_it():
    from mobilcar.pipeline import LanePipeline
    cfg = load_config(ROOT / "config/archive/real_car_lap.json")
    assert cfg.lap.enabled
    assert isinstance(LanePipeline(cfg).controller, LapController)


def test_fisheye_mapping_round_trip(ctl):
    pts = np.array([[0.10, 0.0], [0.25, 0.05], [0.40, -0.08], [0.15, 0.10]])
    back = ctl.bird_to_car(ctl.car_to_bird(pts))
    assert np.abs(back - pts).max() < 0.003            # fit + inverse fit: a few mm


def test_bird_view_is_stretched_forward(ctl):
    """Not isotropic: 100 px up the picture is less ground than 100 px sideways near the car."""
    p = ctl.bird_to_car(np.array([[W / 2, H - 1], [W / 2, H - 101], [W / 2 + 100, H - 1]]))
    fwd = p[1, 0] - p[0, 0]
    side = abs(p[2, 1] - p[0, 1])
    assert fwd < side


def test_steer_curve_end_points_are_full_locks(ctl):
    assert ctl.angle_to_wheel(-ctl.left_lock) == pytest.approx(0.0)
    assert ctl.angle_to_wheel(ctl.right_lock) == pytest.approx(100.0)
    straight = float(np.interp(0.0, ctl._ca, ctl._cw))       # the measured curve's straight-ahead Wheel %
    assert ctl.angle_to_wheel(0.0) == pytest.approx(straight)
    assert 40.0 < straight < 60.0
    # the planner counts on less than the full lock, but sends the full lock
    assert ctl.left_lock < ctl.cmd_left_lock and ctl.right_lock < ctl.cmd_right_lock


def test_straight_line_ahead_drives_straight(ctl):
    a, roll = ctl.plan(_straight())
    assert abs(a) <= 3.0
    assert len(roll) and abs(roll[:, 1]).max() < 0.02


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_bend_ahead_turns_its_way(ctl, side):
    th = np.linspace(0.0, 1.5, 60)
    path = np.column_stack([0.15 * np.sin(th) + 0.05, side * 0.15 * (1.0 - np.cos(th))])
    a, roll = ctl.plan(path)
    assert np.sign(roll[-1, 1]) == side                  # the planned motion follows the bend
    assert abs(roll[-1, 1]) > 0.08


def test_line_off_to_the_left_steers_left(ctl):
    """Only wheels near the edge cost (center_weight 0): a line 5 cm left puts the right wheels past it."""
    a, _ = ctl.plan(_straight(y=0.05))
    assert a < 0.0                                       # negative = left


def test_plan_is_fast_enough_for_25_fps(ctl):
    import time
    th = np.linspace(0.0, 2.5, 80)
    path = np.column_stack([0.12 * np.sin(th) + 0.05, 0.12 * (1.0 - np.cos(th))])
    ctl.plan(path)
    t0 = time.perf_counter()
    for _ in range(5):
        ctl.plan(path)
    assert (time.perf_counter() - t0) / 5 < 0.030


def test_latency_prediction_moves_the_car_ahead(ctl):
    """Commands still in flight are played forward: after driving at speed, the pose at which the
    next command acts is ~ v * latency ahead."""
    t = 0.0
    for _ in range(30):
        ctl.update(_det(ctl, _straight()), t)
        t += 0.04
    pose = ctl._predict(t)
    v = ctl.speed_mps(ctl.cfg.speed)
    assert pose[0] == pytest.approx(v * ctl.cfg.latency_s, rel=0.15)
    assert abs(pose[1]) < 0.005


def test_tracking_then_memory_then_stop(ctl):
    t = 0.0
    for _ in range(10):
        cmd = ctl.update(_det(ctl, _straight()), t)
        t += 0.04
    assert cmd.state == TRACKING and cmd.speed > 0
    lost = Detection("lost", None)
    cmd = ctl.update(lost, t)
    assert cmd.state == LOST and cmd.speed > 0           # follows the remembered line
    t += ctl.cfg.memory_s + 0.1
    cmd = ctl.update(lost, t)
    assert cmd.state == STOPPED and cmd.speed == 0.0
    for _ in range(ctl.cfg.resume_frames):
        t += 0.04
        cmd = ctl.update(_det(ctl, _straight()), t)
    assert cmd.speed > 0                                 # resumes once the line is seen again


def test_jump_to_another_line_is_refused(ctl):
    t = 0.0
    for _ in range(10):
        ctl.update(_det(ctl, _straight()), t)
        t += 0.04
    jumps = ctl.jumps
    ctl.update(_det(ctl, _straight(y=0.10)), t)          # the other leg of a U, 10 cm away
    assert ctl.jumps == jumps + 1


def test_start_line_far_beside_the_car_is_reinterpreted_from_its_edges(ctl):
    """Run seeds 7/9/11: at the start the detector took the right edge for the left edge, centre
    10 cm right of the car. The car starts on the line, so the edge shifted the other way wins."""
    right_edge = _straight(y=-0.048)
    other = _straight(y=-0.17)
    det = _det(ctl, _straight(y=-0.10), EDGES, left=right_edge, right=other)
    ctl.update(det, 0.0)
    near = ctl.last_path[ctl.last_path[:, 0] < 0.15]
    assert np.abs(near[:, 1]).max() < 0.01


def test_one_bad_frame_is_outvoted(ctl):
    """robust_s: a frame whose far part is 6 cm off does not move the line the car follows."""
    t = 0.0
    for _ in range(12):
        ctl.update(_det(ctl, _straight()), t)
        t += 0.04
    bad = _straight()
    bad[bad[:, 0] > 0.15, 1] -= 0.06
    ctl.update(_det(ctl, bad), t)
    far = ctl.last_path[ctl.last_path[:, 0] > 0.20]
    assert len(far) and np.abs(far[:, 1]).max() < 0.01


def test_far_dashes_are_replaced_by_the_edge_derived_centre(ctl):
    """dash_trust_m: past 12 cm the centre comes from the edge lines (offset half a lane, metres)."""
    centre = _straight()
    centre[centre[:, 0] > 0.20, 1] += 0.04               # far dashes mixed with an edge piece
    det = _det(ctl, centre, CENTER, left=_straight(y=0.048), right=_straight(y=-0.048))
    ctl.update(det, 0.0)
    far = ctl.last_path[ctl.last_path[:, 0] > 0.25]
    assert len(far) and np.abs(far[:, 1]).max() < 0.008


def test_one_edge_centre_is_offset_in_metres(ctl):
    det = _det(ctl, _straight(), ONE_EDGE, left=_straight(y=0.048))
    det.path_pts = None
    c = ctl._centre_from_one_edge(det)
    assert np.abs(c[:, 1]).max() < 0.004


def test_default_config_still_uses_the_old_controller():
    from mobilcar.controller import Controller
    from mobilcar.pipeline import LanePipeline
    assert isinstance(LanePipeline(Config()).controller, Controller)
