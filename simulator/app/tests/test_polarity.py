"""S9c: dark-on-light (hand-drawn white paper mat, black lines) and the polarity switch."""
from dataclasses import replace

import numpy as np
import pytest

from app.tests.synthetic_road import paper_frame, road_frame
from app.vision.lane_detector import TYPE_C, TYPE_I, DetectorConfig, LaneDetector

BASE = DetectorConfig.from_yaml()


def _det(polarity: str) -> LaneDetector:
    return LaneDetector(replace(BASE, polarity=polarity))


def _err(det, state, centre, k):
    ys = np.array([det.cfg.near_row, det.cfg.mid_row, det.cfg.far_row])
    return np.max(np.abs(np.polyval(state.center_poly, ys) - centre(ys)) / (k * (ys - det.cfg.vp_y)))


@pytest.mark.parametrize("shift", [0.0, -0.3, 0.3])
def test_paper_mat_centre(shift):
    det = _det("dark_on_light")
    img, centre = paper_frame(det.cfg, centre_shift=shift)
    s = det.detect(img).state
    assert s is not None and s.fallback_tier == 0
    assert s.visible == (True, True, True)
    assert _err(det, s, centre, det.cfg.k_width) < 0.03


def test_paper_mat_needs_dark_on_light():
    """The dark-mat masks read the paper mat as noise; dark_on_light reads it."""
    img, centre = paper_frame(BASE, centre_shift=0.3)
    s = _det("light_on_dark").detect(img).state
    assert s is None or _err(_det("light_on_dark"), s, centre, BASE.k_width) > 0.1


def test_edges_solid_dashes_centre_on_paper():
    """Paper on both sides of an edge line (the white margin) must not make it a dash:
    connected components type the long edges C and the short dashes I."""
    det = _det("dark_on_light")
    img, centre = paper_frame(det.cfg)
    d = det.detect(img)
    for y, r in zip(d.rows, d.runs):
        w = det.cfg.width_at(y)
        for x, _, t in r:
            off = (x - centre(y)) / w
            if abs(off) > 0.7:
                assert t == TYPE_C, (y, x, t)
            elif abs(off) < 0.2:
                assert t == TYPE_I, (y, x, t)


def test_paper_mat_other_lane_width():
    """A different camera height (k 0.65 x real.yaml, as on the S9c clips) is found per frame."""
    det = _det("dark_on_light")
    img, centre = paper_frame(det.cfg, k_scale=0.65)
    d = det.detect(img)
    assert d.state is not None
    assert d.width_model[0] == pytest.approx(0.65 * det.cfg.k_width, rel=0.1)
    assert _err(det, d.state, centre, 0.65 * det.cfg.k_width) < 0.05


def test_width_prior_used_when_vote_fails():
    """One edge only: no width vote; dark_on_light starts from the filter's width instead of k_width."""
    det = _det("dark_on_light")
    img, _ = paper_frame(det.cfg, k_scale=0.65, lines=(True, False, False))
    c = det.cfg
    prior_w = 0.65 * c.k_width * (c.near_row - c.vp_y)
    with_prior = det.detect(img, width_prior=prior_w).width_model[0]
    without = det.detect(img).width_model[0]
    assert abs(with_prior - 0.65 * c.k_width) < abs(without - 0.65 * c.k_width)


def test_width_prior_ignored_on_dark_mat():
    det = _det("light_on_dark")
    img, _ = road_frame(det.cfg, lines=(True, False, False))
    a = det.detect(img)
    b = det.detect(img, width_prior=50.0)
    assert a.width_model == b.width_model
    np.testing.assert_array_equal(a.center_pts, b.center_pts)


def test_auto_decides_once_and_holds():
    det = _det("auto")
    paper, _ = paper_frame(det.cfg)
    dark, _ = road_frame(det.cfg)
    for _ in range(det.cfg.auto_frames):
        det.detect(paper)
    assert det.polarity == "dark_on_light"
    det.detect(dark)                       # e.g. a dark floor or another mat in view
    assert det.polarity == "dark_on_light"
    det.reset()
    assert det.polarity is None
    for _ in range(det.cfg.auto_frames):
        det.detect(dark)
    assert det.polarity == "light_on_dark"


def test_auto_matches_fixed_polarity_on_dark_mat():
    """auto on the dark mat gives the same detections as light_on_dark (golden behaviour)."""
    fixed, auto = _det("light_on_dark"), _det("auto")
    for shift in (0.0, 0.2, -0.3, 0.1, 0.0, 0.3, -0.1):
        img, _ = road_frame(BASE, centre_shift=shift)
        a, b = fixed.detect(img), auto.detect(img)
        np.testing.assert_array_equal(a.center_pts, b.center_pts)
    assert auto.polarity == "light_on_dark"


def test_bad_polarity_rejected():
    with pytest.raises(ValueError):
        _det("inverted")
