from types import SimpleNamespace

import numpy as np

from mobilcar.asg_engine import AsgCommand
from mobilcar.demo18 import Demo18Drive, Demo18Map


def test_demo18_uses_raw_dash_points_before_two_edge_midpoints():
    learner = Demo18Map(lambda pixels: np.asarray(pixels) / 1000, 0)
    drive = Demo18Drive(learner, None)
    result = SimpleNamespace(
        lane_points=np.array([[0, 100, 1], [4, 140, 1], [40, 115, .8], [40, 170, .8]]),
        command=AsgCommand(50, 22, "TRACKING"),
        confidence=.9,
    )
    line, tier = drive.measure(result)
    assert tier == 0
    np.testing.assert_allclose(line, [[.10, 0], [.14, .004]])
    assert len(drive.pixels) == 2

    result.command.state = "HOLD"
    assert drive.measure(result) == (None, 3)
    assert len(drive.pixels) == 0


def test_demo18_joins_wraparound_gap_from_neighboring_tangents():
    count = 50
    theta = np.arange(count) * 2 * np.pi / count
    truth = .16 * np.column_stack([np.cos(theta), np.sin(theta)])
    missing = np.array([0, 1, 2, 47, 48, 49])
    support = np.setdiff1d(np.arange(count), missing)
    chord = np.column_stack([
        np.interp(np.arange(count), support, truth[support, j], period=count) for j in range(2)
    ])
    completed = Demo18Map(None, 0).bridge_gaps(chord, support, truth)
    np.testing.assert_allclose(completed[support], truth[support])
    assert np.max(np.linalg.norm(completed[missing] - truth[missing], axis=1)) < .006


def test_demo18_preserves_the_original_command_after_the_verified_crossing():
    learner = Demo18Map(None, 0)
    drive = Demo18Drive(learner, None)
    result = SimpleNamespace(command=AsgCommand(54, 23, "TRACKING"), confidence=.9)
    course = np.column_stack([np.arange(21) * .02, np.full(21, .01)])
    assert drive.command(None, result, course, 0, 20) is result.command

    learner.centerline = course
    drive._count_lap(None, 25)
    assert drive.complete_laps == 1
    assert drive.command(None, result, course, 0, 25) is result.command
    assert drive.measure(result) == (None, 3)
