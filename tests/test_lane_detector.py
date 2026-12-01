"""REQ-03..06: ROI + lane detection on synthetic frames with a known center."""

import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.lane_detector import CENTER, EDGES, ONE_EDGE, MEMORY, LOST
from mobilcar.pipeline import LanePipeline
from synthetic import make_frame, true_center


@pytest.fixture
def cfg():
    return load_config()


def center_error(cfg, det, shift=0.0, curve=0.0):
    """Max |estimated - true| center x over the lower 2/3 of the bird's-eye view."""
    h = cfg.roi.bird_height
    ys = np.linspace(h / 3, h - 1, 20)
    return float(np.max(np.abs(np.polyval(det.poly, ys) - true_center(cfg, ys, shift, curve))))


def run(cfg, frames):
    pipe = LanePipeline(cfg)
    res = None
    for i, f in enumerate(frames):
        res = pipe.step(f, i * 0.05)
    return res


def test_roi_round_trip(cfg):
    pipe = LanePipeline(cfg)
    pts = np.array([[10.0, 10.0], [160.0, 300.0], [300.0, 50.0]])
    back = pipe.roi.bird_to_frame(pts)
    import cv2
    again = cv2.perspectiveTransform(back.reshape(-1, 1, 2), pipe.roi.to_bird).reshape(-1, 2)
    assert np.allclose(again, pts, atol=0.5)


def test_roi_removes_room(cfg):
    """Everything above the trapezoid (the room) never reaches the detector."""
    frame = make_frame(cfg)
    frame[: int(cfg.roi.top_y * cfg.video.work_height) - 2] = 255   # bright "room"
    res = run(cfg, [frame])
    assert res.detection.source == CENTER
    assert center_error(cfg, res.detection) < 10


@pytest.mark.parametrize("shift", [-40.0, 0.0, 40.0])
def test_dashed_center_line(cfg, shift):
    res = run(cfg, [make_frame(cfg, shift=shift)])
    assert res.detection.source == CENTER
    assert center_error(cfg, res.detection, shift) < 10


def test_curved_center_line(cfg):
    frames = [make_frame(cfg, curve=60.0)] * 5
    res = run(cfg, frames)
    assert res.detection.source == CENTER
    assert center_error(cfg, res.detection, curve=60.0) < 15


def test_fallback_two_edges(cfg):
    res = run(cfg, [make_frame(cfg, shift=20.0, center=False)])
    assert res.detection.source == EDGES
    assert center_error(cfg, res.detection, 20.0) < 15


@pytest.mark.parametrize("side", ["left", "right"])
def test_fallback_one_edge(cfg, side):
    kwargs = dict(center=False, left=(side == "left"), right=(side == "right"))
    res = run(cfg, [make_frame(cfg, **kwargs)])
    assert res.detection.source == ONE_EDGE
    assert center_error(cfg, res.detection) < 20


def test_dash_gap_uses_memory_then_lost(cfg):
    empty = make_frame(cfg, center=False, left=False, right=False)
    pipe = LanePipeline(cfg)
    pipe.step(make_frame(cfg), 0.0)
    sources = [pipe.step(empty, 0.05 * (i + 1)).detection.source for i in range(cfg.detector.memory_frames + 1)]
    assert sources[:-1] == [MEMORY] * cfg.detector.memory_frames
    assert sources[-1] == LOST


def test_empty_road_is_lost(cfg):
    res = run(cfg, [make_frame(cfg, center=False, left=False, right=False)])
    assert res.detection.source == LOST
    assert res.detection.poly is None


def test_light_floor_is_not_a_road(cfg):
    """REQ-04 robustness: white marks on a LIGHT floor (not the dark track) are ignored."""
    import synthetic
    old = synthetic.ROAD
    synthetic.ROAD = (150, 150, 150)
    try:
        frame = make_frame(cfg)
    finally:
        synthetic.ROAD = old
    res = run(cfg, [frame])
    assert res.detection.source == LOST
