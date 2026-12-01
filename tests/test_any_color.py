"""v0.5: center line by contrast (any color), solid center line, the
simulator's yellow -> white recolor, and the adaptive horizon."""

import cv2
import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.lane_detector import CENTER, ONE_EDGE
from mobilcar.pipeline import LanePipeline
from mobilcar.roi import Roi, road_like_adaptive
from mobilcar.sim_link import recolor_yellow
from synthetic import camera_frame, bird_road, true_center

YELLOW_PAINT = (30, 200, 230)      # BGR: the simulator's yellow center line
GREY_ROAD = (100, 100, 100)        # BGR: the simulator's asphalt


@pytest.fixture
def cfg():
    return load_config()


def run(cfg, frames=4, **kwargs):
    pipe = LanePipeline(cfg)
    frame = camera_frame(cfg, bird_road(cfg, **kwargs))
    res = None
    for i in range(frames):
        res = pipe.step(frame, i * 0.05)
    return res


def center_error(cfg, res, shift=0.0):
    ys = np.linspace(cfg.roi.bird_height * 0.5, cfg.roi.bird_height - 1, 10)
    return float(np.abs(np.polyval(res.detection.poly, ys) - true_center(cfg, ys, shift)).max())


def test_yellow_dashes_are_the_center_line(cfg):
    res = run(cfg, shift=15.0, center_paint=YELLOW_PAINT)
    assert res.detection.source == CENTER and center_error(cfg, res, 15.0) < 12


def test_white_only_rejects_yellow_dashes(cfg):
    cfg.detector.center_any_color = False                 # the v0.4 behaviour
    res = run(cfg, shift=15.0, center_paint=YELLOW_PAINT)
    assert res.detection.source != CENTER


def test_solid_center_between_two_edges(cfg):
    res = run(cfg, shift=-10.0, solid_center=True)
    assert res.detection.source == CENTER and center_error(cfg, res, -10.0) < 12


def test_single_solid_line_is_not_the_center(cfg):
    """One solid line near the middle, no dashes: an edge line, never the
    center (on the mat that steered onto an edge line)."""
    res = run(cfg, center=False, left=False, right=True, shift=-cfg.detector.half_lane_px)
    assert res.detection.source == ONE_EDGE


def test_recolor_turns_yellow_paint_white_only():
    img = np.full((120, 200, 3), GREY_ROAD, np.uint8)
    img[:, 95:105] = YELLOW_PAINT                          # a yellow line on grey asphalt
    grass = np.full((120, 200, 3), (40, 150, 140), np.uint8)   # yellow-green grass (hue ~33)
    out = recolor_yellow(img)
    line = out[:, 97:103]
    assert np.all(line.min(axis=2) >= 200) and np.ptp(line.astype(int), axis=2).max() == 0   # white
    assert np.array_equal(out[:, :90], img[:, :90])        # the road is unchanged
    assert np.array_equal(recolor_yellow(grass), grass)    # flat grass is not paint


def test_adaptive_horizon_sees_a_grey_road(cfg):
    """Grey asphalt is not 'road' for the fixed mat rule; the adaptive rule
    takes the road colour from just ahead of the car."""
    frame = camera_frame(cfg, bird_road(cfg, road=GREY_ROAD, center_paint=YELLOW_PAINT))
    frame = cv2.resize(frame, (640, 360))
    pipe = LanePipeline(cfg)
    crop = pipe.crop(frame).frame
    assert pipe.roi.find_horizon(crop) > pipe.roi.top_row + 20      # fixed rule: road "ends" early
    cfg.roi.horizon_adaptive = True
    roi = Roi.cropped(cfg.roi, 640, 360)
    assert roi.find_horizon(crop) == roi.top_row                    # adaptive: the whole road
    assert road_like_adaptive(crop, cfg.roi)[-20:].mean() > 0.8


def test_course_defaults_keep_the_car_settings(cfg):
    """The car keeps the v0.4 horizon (it was 0.4% better on a course video);
    only simulator runs turn the adaptive horizon on."""
    assert cfg.roi.horizon_adaptive is False and cfg.sim.adaptive_horizon is True
    assert cfg.detector.center_any_color is True and cfg.detector.solid_center is True
