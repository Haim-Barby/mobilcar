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


def test_sim_lane_center_is_between_yellow_divider_and_road_edge(cfg):
    """The solid yellow divider is one edge of the driven lane, not its center."""
    from mobilcar.lane_detector import EDGES, LaneDetector
    from mobilcar.pipeline import apply_sim_settings

    apply_sim_settings(cfg)
    # The yellow-green turf also falls in the colored-curb hue range.
    bird = bird_road(cfg, road=(40, 125, 140), shift=-100.0, center_paint=YELLOW_PAINT,
                     left=False, right=True, solid_center=True)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height).detect(bird)

    assert not cfg.detector.solid_center
    assert det.source == EDGES
    expected_mid = (cfg.roi.bird_width / 2.0 - 100.0) + cfg.detector.half_lane_px / 2.0
    assert float(np.polyval(det.poly, cfg.roi.bird_height - 1)) == pytest.approx(expected_mid, abs=5.0)


def test_yellow_divider_never_assigned_as_right_edge_even_when_car_drifts_left(cfg):
    """When recolor_yellow is off (sim default), the yellow divider stays yellow and is
    unambiguously assigned as the LEFT boundary of the right lane — never paired as a
    right edge with the far-left white outer road edge."""
    import cv2
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings

    apply_sim_settings(cfg)
    assert cfg.detector.yellow_divider is True
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    bird = np.full((h, w, 3), (40, 125, 140), np.uint8)
    # Far-left white outer edge at x=20, yellow dashed divider to the RIGHT of the car at x=210
    cv2.line(bird, (20, 40), (20, h - 1), (240, 240, 240), 8)
    for y in range(60, h - 40, 110):
        cv2.line(bird, (210, y), (210, y + 55), YELLOW_PAINT, 8)

    det = LaneDetector(cfg.detector, w, h).detect(bird)
    assert det.source == ONE_EDGE
    assert det.left_poly is not None and det.right_poly is None
    assert abs(float(np.polyval(det.left_poly, 0.85 * h)) - 210.0) < 12.0
    assert float(np.polyval(det.poly, 0.85 * h)) > 210.0  # steers back right into the right lane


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


def test_dashed_center_from_a_solid_yellow_line():
    """dash=True: the simulator's solid yellow center line becomes white dashes
    (equal length on the ground: longer near the car), the gaps are road."""
    h, w = 360, 640
    img = np.full((h, w, 3), GREY_ROAD, np.uint8)
    img[200:, 310:330] = YELLOW_PAINT
    out = recolor_yellow(img, dash=True, horizon_y=194.0)
    col = out[200:, 320]
    white = col.min(axis=1) >= 200
    assert 0.25 < white.mean() < 0.75                         # dashes and gaps
    runs = np.diff(np.flatnonzero(np.diff(white.astype(int)) != 0))
    assert len(runs) >= 4 and runs[-1] > runs[0]              # longer near the car (bottom)
    gaps = col[~white]
    assert np.abs(gaps.astype(int) - GREY_ROAD).max() < 25    # gaps filled with road
    assert not np.any((out[..., 0] < 80) & (out[..., 2] > 180))  # no yellow left


def test_start_creep_only_before_any_line(cfg):
    from mobilcar.controller import Controller
    from mobilcar.lane_detector import Detection, LOST
    c = cfg.controller
    c.start_creep_speed, c.start_creep_s = 20.0, 2.0
    ctl = Controller(c, cfg.roi.bird_width, cfg.roi.bird_height)
    lost = Detection(LOST, None)
    assert ctl.update(lost, 0.0).speed == 20 and ctl.update(lost, 1.9).speed == 20
    assert ctl.update(lost, 2.5).speed < 20                   # window over: normal line-lost logic
    ctl2 = Controller(c, cfg.roi.bird_width, cfg.roi.bird_height)
    straight = Detection(CENTER, np.array([0.0, 0.0, cfg.roi.bird_width / 2.0]))
    ctl2.update(straight, 0.0)
    assert ctl2.update(lost, 0.1).speed < 20                  # a line was seen: no creep


def test_sim_settings_do_not_change_the_car_defaults(cfg):
    from mobilcar.pipeline import apply_sim_settings
    car = load_config()
    assert car.controller.start_creep_speed == 0.0            # the car never creeps by default
    apply_sim_settings(cfg)
    assert cfg.controller.start_creep_speed == cfg.sim.start_creep_speed > 0
    assert cfg.detector.white_v_min == cfg.sim.paint_v_min and cfg.roi.horizon_adaptive
    assert load_config().detector.white_v_min == car.detector.white_v_min   # a fresh config is untouched


def test_single_edge_side_is_taken_from_the_car(cfg):
    """v0.6: with no dashes, an edge line to the RIGHT of the car is the right
    edge, even when the previous center estimate drifted to the right of it
    (it used to be called the left edge, and the 'center' landed off the road)."""
    from mobilcar.lane_detector import LaneDetector
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    bird = bird_road(cfg, center=False, left=False, right=True, shift=-40.0)   # right edge at x ~ 260
    det.prev_poly = np.array([0.0, 0.0, w / 2.0 + 120])     # stale estimate, right of that edge
    det.missed = 0
    d = det.detect(bird)
    assert d.source == ONE_EDGE and d.right_poly is not None and d.left_poly is None
    assert float(np.polyval(d.poly, h - 1)) < float(np.polyval(d.right_poly, h - 1))   # center left of it
