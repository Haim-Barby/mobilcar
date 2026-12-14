"""S9d: the dash chain on the hand-drawn paper mat (sharp bends and hairpins)."""
from dataclasses import replace

import numpy as np
import pytest

from app.tests.synthetic_road import paper_frame, paper_hairpin_frame, road_frame
from app.vision.lane_detector import DetectorConfig, LaneDetector

BASE = DetectorConfig.from_yaml()
K_LOW = 0.6          # the S9c clips: camera lower than the nominal one (k 1.3-1.8 vs 2.47)


def _det(**kw) -> LaneDetector:
    return LaneDetector(replace(BASE, polarity="dark_on_light", **kw))


@pytest.mark.parametrize("radius", [1.2, 1.5, 2.0])
@pytest.mark.parametrize("x0", [-0.3, 0.0, 0.3])
def test_hairpin_chain_is_the_centre_line(radius, x0):
    """Every chained point lies on the dashed centre (not on an edge, not on the return leg),
    and the fitted centre is right at the near and mid rows."""
    img, centre = paper_hairpin_frame(BASE, radius=radius, x0=x0, k_scale=K_LOW)
    det = _det()
    d = det.detect(img)
    a, y0 = d.width_model
    chain = np.array(det._dash_chain(d.width_model))
    assert len(chain) >= 6                       # >= 2 dashes, 3 points each
    # distance to the drawn centre (near the apex the centre runs along the rows, so an x error
    # on the row would overstate it)
    line = centre.polyline
    dist = np.hypot(chain[:, 1, None] - line[None, :, 0], chain[:, 0, None] - line[None, :, 1]).min(axis=1)
    assert np.max(dist / (a * (chain[:, 0] - y0))) < 0.1
    ys = np.array([BASE.near_row, BASE.mid_row])
    w = K_LOW * BASE.k_width * (ys - BASE.vp_y)
    assert np.max(np.abs(np.polyval(d.state.center_poly, ys) - centre(ys)) / w) < 0.06


@pytest.mark.parametrize("dash_len, gap_len", [(0.4, 0.08), (0.3, 0.05)])
def test_broken_solid_line_is_not_a_chain(dash_len, gap_len):
    """A hand-drawn solid line with small breaks is not a dashed line: its pieces never chain
    (the dilation merges them, or the gap rule rejects the link)."""
    img, _ = paper_hairpin_frame(BASE, k_scale=K_LOW, dash_len=dash_len, gap_len=gap_len)
    det = _det()
    d = det.detect(img)
    assert det._dash_chain(d.width_model) == []


def test_chain_on_and_off_agree_on_straight_paper():
    """On a straight paper frame the chain and the S9c three-line result are both right."""
    img, centre = paper_frame(BASE, centre_shift=0.2)
    ys = np.array([BASE.near_row, BASE.mid_row, BASE.far_row])
    w = BASE.k_width * (ys - BASE.vp_y)
    on, off = _det().detect(img).state, _det(dash_chain=False).detect(img).state
    for s in (on, off):
        assert np.max(np.abs(np.polyval(s.center_poly, ys) - centre(ys)) / w) < 0.03


def test_dark_mat_ignores_dash_chain():
    """light_on_dark never runs the chain: same detections with it on or off."""
    img, _ = road_frame(BASE, centre_shift=0.2)
    a = LaneDetector(replace(BASE, polarity="light_on_dark")).detect(img)
    b = LaneDetector(replace(BASE, polarity="light_on_dark", dash_chain=False)).detect(img)
    np.testing.assert_array_equal(a.center_pts, b.center_pts)


def _outer_line_frame():
    """S14v (225805 f1494): the car at the paper's outer line. A straight paper frame with a thick
    black line across the whole image at row 270 (nearly along the scan rows, so few scan rows
    touch it) and dash-like marks beyond it, off to the right (paper border / floor)."""
    import cv2
    img, _ = paper_frame(BASE)
    cv2.line(img, (0, 266), (BASE.proc_w - 1, 276), (20, 20, 20), 5)
    for y, x in ((258, 470), (240, 520), (226, 560)):
        cv2.ellipse(img, (x, y), (14, 3), -20, 0, 360, (20, 20, 20), -1)
    return img


def test_solid_guard_cuts_a_chain_over_the_outer_line():
    """Off: the chain jumps over the line to the marks beyond it. On: no chain point lies beyond."""
    img = _outer_line_frame()
    off, on = _det(), _det(dash_solid_guard=True)
    ch_off = np.array(off._dash_chain(off.detect(img).width_model)).reshape(-1, 2)
    ch_on = np.array(on._dash_chain(on.detect(img).width_model)).reshape(-1, 2)
    assert (ch_off[:, 0] < 262).any()            # the test frame does show the S14t failure
    assert not (ch_on[:, 0] < 262).any()


def test_solid_guard_cuts_a_chain_wholly_beyond_the_line():
    """S14v (f1506): car past the outer line, every chained dash beyond it -> no chain start."""
    import cv2
    img, _ = paper_frame(BASE, lines=(False, False, False))
    cv2.line(img, (0, 330), (BASE.proc_w - 1, 345), (20, 20, 20), 5)
    for y, x in ((310, 560), (270, 590), (240, 610)):
        cv2.ellipse(img, (x, y), (3, 12), 15, 0, 360, (20, 20, 20), -1)
    off, on = _det(), _det(dash_solid_guard=True)
    assert len(off._dash_chain(off.detect(img).width_model)) >= 6
    assert on._dash_chain(on.detect(img).width_model) == []


@pytest.mark.parametrize("radius", [1.2, 2.0])
@pytest.mark.parametrize("x0", [-0.3, 0.3])
def test_solid_guard_keeps_hairpin_and_straight_chains(radius, x0):
    """A real centre chain never crosses an edge: same detection with the guard on or off."""
    for img in (paper_hairpin_frame(BASE, radius=radius, x0=x0, k_scale=K_LOW)[0],
                paper_frame(BASE, centre_shift=x0)[0]):
        a, b = _det().detect(img), _det(dash_solid_guard=True).detect(img)
        np.testing.assert_array_equal(a.center_pts, b.center_pts)


def test_detector_section_of_a_controller_file(tmp_path):
    """S14v: a tuned controller file's `detector:` section reaches the pipeline; absent = real.yaml."""
    from app.web.server import controller_cfgs
    p = tmp_path / "c.yaml"
    p.write_text("pd:\n  kp: 0.2\n", encoding="utf-8")
    assert "det_cfg" not in controller_cfgs(p, "pd")
    p.write_text("pd:\n  kp: 0.2\ndetector:\n  dash_solid_guard: true\n", encoding="utf-8")
    assert controller_cfgs(p, "pd")["det_cfg"].dash_solid_guard
