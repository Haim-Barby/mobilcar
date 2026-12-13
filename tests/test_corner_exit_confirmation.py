import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import Command, Controller, Plan, TRACKING
from mobilcar.lane_detector import CENTER, ONE_EDGE, Detection


@pytest.mark.parametrize("direction", [-1, 1])
def test_corner_hold_releases_only_after_three_near_straight_center_frames(direction):
    cfg = load_config("config/archive/real_car_slow_v10.json").controller
    ctl = Controller(cfg, 320, 720)
    lock = 50.0 + 50.0 * direction
    ctl._hold = {"dir": direction, "t0": 0.0, "target": 80.0}
    ctl._sharp_seen = (direction, 80.0, 0.0)
    poly = np.array([0.0, 0.0, 160.0])
    near = np.array([[160.0, 710.0], [160.0, 610.0], [160.0, 500.0]])
    for i, (source, pts) in enumerate([
        (CENTER, near), (CENTER, near), (CENTER, near - [0, 100]),
        (CENTER, near), (ONE_EDGE, near), (CENTER, near), (CENTER, near), (CENTER, near),
    ]):
        detection = Detection(source, poly, path_pts=pts, half_lane=44.0, dash_count=4)
        command = Command(50.0, 45.0, TRACKING, plan=Plan())
        cmd = ctl._corner_hold(detection, command, i * 0.04)
        assert cmd.wheel == (lock if i < 7 else 50.0)
    assert ctl._hold is None and ctl._sharp_seen is None
