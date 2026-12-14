"""S14z: coloured lines on white paper (friend's board: blue marker). The dark_on_light line test was
brightness only (V <= line_v_rel x paper), but coloured ink is nearly as bright as the paper; it differs
by saturation. `line_sat_delta` adds: S >= the scan band's median S + delta, hue outside
`line_sat_skip_h` (warm floor / wood / skin). Off by default (the black-only test bit for bit)."""
from dataclasses import replace

import cv2
import numpy as np

from app.tests.synthetic_road import MARKER, WOOD, paper_frame
from app.vision.lane_detector import DetectorConfig, LaneDetector

BASE = replace(DetectorConfig.from_yaml(), polarity="dark_on_light")
CAND = replace(BASE, line_sat_delta=90.0)
# BGR inks about as bright as the paper's V 240 x 0.8 (fail the dark test), saturated
INKS = {"blue": (200, 110, 40), "red": (50, 50, 200), "green": (70, 190, 60)}
NEUTRAL_FLOOR = (200, 202, 205)     # bright grey floor: the synthetic WOOD is saturated and warm


def _ink(img: np.ndarray, bgr) -> np.ndarray:
    out = img.copy()
    out[np.all(img == MARKER, axis=2)] = bgr
    return out


def _centre_err(cfg, img, centre) -> float | None:
    det = LaneDetector(cfg).detect(img)
    if det.state is None:
        return None
    ys = det.rows.astype(float)
    return float(np.abs(np.polyval(det.state.center_poly, ys) - centre(ys)).max() / cfg.width_at(ys).min())


def _line_share(cfg, img) -> float:
    """Share of the inked pixels inside the scan bands that the line mask takes."""
    det = LaneDetector(cfg)
    bands = det.preprocess(img)[det.band_idx.ravel()]
    hsv = cv2.cvtColor(bands, cv2.COLOR_BGR2HSV)
    line, _ = det._paint_masks(hsv, hsv)
    ink = ~np.all(bands == np.array(NEUTRAL_FLOOR, np.uint8), axis=2) & ~np.all(bands == np.array((235, 238, 240), np.uint8), axis=2)
    return float((line > 0)[ink].mean())


def _frame(shift=0.3):
    img, centre = paper_frame(BASE, centre_shift=shift)
    img[np.all(img == WOOD, axis=2)] = NEUTRAL_FLOOR
    return img, centre


def test_default_off_and_black_unchanged():
    assert DetectorConfig().line_sat_delta == 0.0
    img, centre = _frame()
    a, b = LaneDetector(BASE).detect(img), LaneDetector(CAND).detect(img)
    assert a.state is not None and b.state is not None
    np.testing.assert_allclose(a.state.center_poly, b.state.center_poly)


def test_coloured_ink_is_line_only_with_the_option():
    img, _ = _frame()
    for name, bgr in INKS.items():
        col = _ink(img, bgr)
        assert _line_share(BASE, col) < 0.05, name          # the old test misses coloured ink
        assert _line_share(CAND, col) > 0.95, name


def test_coloured_lines_found_like_black():
    img, centre = _frame()
    ref = _centre_err(CAND, img, centre)
    assert ref is not None and ref < 0.15
    for name, bgr in INKS.items():
        err = _centre_err(CAND, _ink(img, bgr), centre)
        assert err is not None and err < 0.15, (name, err)


def test_bluish_paper_is_not_ink():
    """Vignetted / cold-lit paper reads bluish (S ~30-70): the threshold follows the band's own S."""
    img, _ = _frame()
    paper = np.all(img == np.array((235, 238, 240), np.uint8), axis=2)
    blu = img.copy()
    blu[paper] = (240, 200, 185)        # S ~59, hue ~105
    det = LaneDetector(CAND)
    bands = det.preprocess(blu)[det.band_idx.ravel()]
    hsv = cv2.cvtColor(bands, cv2.COLOR_BGR2HSV)
    line, road = det._paint_masks(hsv, hsv)
    pb = paper[det.band_idx.ravel()]
    assert (line > 0)[pb].mean() < 0.01
    assert (road > 0)[pb].mean() > 0.95                 # bluish paper is still road (road_s_max 60 alone fails it)


def test_warm_floor_is_not_ink():
    img, _ = paper_frame(BASE, centre_shift=0.3)        # saturated warm wood floor around the paper
    det = LaneDetector(CAND)
    bands = det.preprocess(img)[det.band_idx.ravel()]
    hsv = cv2.cvtColor(bands, cv2.COLOR_BGR2HSV)
    line, _ = det._paint_masks(hsv, hsv)
    wood = np.all(bands == np.array(WOOD, np.uint8), axis=2)
    assert wood.any() and (line > 0)[wood].mean() < 0.01
