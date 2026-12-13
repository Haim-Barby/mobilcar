from types import SimpleNamespace

import numpy as np

from mobilcar.asg_engine import AsgCommand, make_pipeline
from mobilcar.config import load_config
from mobilcar.lap_map import LapMap
from mobilcar.mapped_drive import MappedDrive


def setup_drive(monkeypatch, *, accelerate):
    learner = LapMap(None, 0)
    params = SimpleNamespace(latency_s=0.2, wheelbase_m=0.044, steer_rad=lambda wheel: 0.3)
    drive = MappedDrive(learner, SimpleNamespace(p=params, v=0.1), accelerate=accelerate)
    pipe = SimpleNamespace(guard_active=False, u_active=False, flip_active=False,
                           u_post=False, u_capped=False, x_active=False)
    result = SimpleNamespace(command=AsgCommand(52.0, 23.0, "TRACKING"), confidence=0.95)
    course = np.column_stack([np.arange(21) * 0.02, np.full(21, 0.004)])
    line = course[4:11]
    monkeypatch.setattr(learner, "local_course", lambda: course if learner.centerline is not None else None)
    return drive, pipe, result, course, line


def test_demo20_learns_then_assists_steering_at_the_original_speed(monkeypatch):
    drive, pipe, result, course, line = setup_drive(monkeypatch, accelerate=False)
    assert drive.command(pipe, result, line, 0, 5.0) is result.command

    drive.learner.centerline = course
    drive.learner.pose[0] = -0.02
    drive._count_lap(None, 24.9)
    assert drive.command(pipe, result, line, 0, 24.9) is result.command
    drive.learner.pose[0] = 0.0
    drive._count_lap(None, 25.0)
    cmd = drive.command(pipe, result, line, 0, 25.0)
    assert drive.complete_laps == 1
    assert cmd.wheel < result.command.wheel
    assert cmd.speed == result.command.speed


def test_live_projection_accepts_optical_flow_points():
    pipe = make_pipeline(load_config("config/real_car_v7_uentry.json"))
    drive = MappedDrive.for_live(pipe, accelerate=False)
    pixels = np.array([[319.0, 280.0], [323.0, 320.0]])
    project = drive.learner.project
    np.testing.assert_allclose(project(pixels[:, None, :]), project(pixels))
    assert project(pixels[:, None, :]).shape == (2, 2)


def test_demo21_boost_grows_only_after_a_verified_return(monkeypatch):
    drive, pipe, result, course, line = setup_drive(monkeypatch, accelerate=True)
    learner = drive.learner
    learner.centerline = np.tile(course, (7, 1))
    drive._count_lap(None, 25.0)
    drive.command(pipe, result, line, 0, 25.0)
    assert drive.command(pipe, result, line, 0, 25.3).speed == 28.0

    learner.distance = 3.0
    monkeypatch.setattr(learner, "start_alignment", lambda frame, t, **kwargs: None)
    drive._count_lap(None, 50.0)
    assert drive.command(pipe, result, line, 0, 50.0).speed == 28.0

    monkeypatch.setattr(learner, "start_alignment", lambda frame, t, **kwargs: np.zeros(3))
    drive._count_lap(None, 50.1)
    assert drive.command(pipe, result, line, 0, 50.4).speed == 33.0

    pipe.u_active = True
    assert drive.command(pipe, result, line, 0, 51.0) is result.command
    pipe.u_active = False
    assert drive.command(pipe, result, line + [0, 0.12], 0, 51.1) is result.command
