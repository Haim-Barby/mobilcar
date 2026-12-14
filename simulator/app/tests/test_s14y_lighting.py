"""S14y: perception under other lighting. (1) auto polarity voted with absolute median V, so a
paper board with beige floor in view at start-up (095802) became the dark mat; `auto_rule:
contrast` votes with the per-band median / p98 V instead. (2) paper_guard's warm test dropped
warm-lit paper (093559); `guard_warm_dark` drops a warm-only failure only when brightness fails
on a judged row too. Both off by default (the old behaviour bit for bit)."""
from dataclasses import replace

import numpy as np

from app.tests.synthetic_road import PAPER, WOOD, paper_frame, road_frame
from app.tests.test_clutter_guard import WOOD_FLOOR, _off_board
from app.vision.lane_detector import DetectorConfig, LaneDetector

BASE = replace(DetectorConfig.from_yaml(), polarity="dark_on_light")
AUTO = replace(DetectorConfig.from_yaml(), polarity="auto", auto_rule="contrast")
CAND = replace(BASE, paper_guard=True, guard_warm_dark=True)
BEIGE_DIM = (80, 100, 115)      # BGR: beige tiled floor in a dim room (median band V ~100 with it in view)


def _vote(cfg, img) -> str:
    det = LaneDetector(cfg)
    for _ in range(cfg.auto_frames):
        det.detect(img)
    return det.polarity


def _floor_view(img: np.ndarray) -> np.ndarray:
    """Car at the board's right edge, start-up: the right part of the view is dim beige floor."""
    out = img.copy()
    out[:, int(0.62 * out.shape[1]):] = BEIGE_DIM
    out[np.all(out == WOOD, axis=2)] = BEIGE_DIM
    return out


def _gain(img: np.ndarray, g: float) -> np.ndarray:
    return np.clip(img.astype(float) * g, 0, 255).astype(np.uint8)


def _tint(img: np.ndarray, bgr_mul) -> np.ndarray:
    return np.clip(img.astype(float) * np.array(bgr_mul), 0, 255).astype(np.uint8)


def test_defaults_unchanged():
    c = DetectorConfig()
    assert c.auto_rule == "median_v" and c.guard_warm_dark is False and c.guard_rows == 1.0


def test_contrast_votes_paper_with_dim_floor_in_view():
    img = _floor_view(paper_frame(BASE)[0])
    assert _vote(replace(AUTO, auto_rule="median_v"), _gain(img, 0.62)) == "light_on_dark"   # the 09:58 bug
    assert _vote(AUTO, _gain(img, 0.62)) == "dark_on_light"


def test_contrast_votes_paper_under_any_light_and_dark_mat_stays_dark():
    img = paper_frame(BASE)[0]
    for v in (img, _gain(img, 0.45), _tint(img, (0.7, 0.9, 1.0)), _tint(img, (1.0, 0.95, 0.75))):
        assert _vote(AUTO, v) == "dark_on_light"
    dark = road_frame(AUTO)[0]
    for v in (dark, _gain(dark, 0.6)):
        assert _vote(AUTO, v) == "light_on_dark"


def _learnt(cfg) -> LaneDetector:
    """Neutral paper at start-up (warm test on), as in the warm room before heading to the lamp."""
    det = LaneDetector(cfg)
    img = paper_frame(BASE)[0]
    for _ in range(cfg.guard_ref_frames):
        det.detect(img)
    assert not cfg.paper_guard or det._paper_ref < cfg.guard_warm_paper
    return det


def _warm_far(img: np.ndarray) -> np.ndarray:
    """Lamp ahead: the paper reads warm (cream, hue ~20, same brightness) on all but the nearest rows."""
    out = img.copy()
    y0 = int(BASE.vp_y) + 4
    y1 = int(BASE.scan_top * BASE.proc_h + 0.8 * (BASE.scan_bottom - BASE.scan_top) * BASE.proc_h)
    reg = out[y0:y1]
    reg[np.all(reg == PAPER, axis=2)] = (175, 215, 240)
    return out


def test_warm_lit_paper_kept_with_guard_warm_dark():
    img = _warm_far(paper_frame(BASE)[0])
    assert _learnt(replace(CAND, guard_warm_dark=False)).detect(img).state is None     # the 09:36 drop
    s = _learnt(CAND).detect(img).state
    assert s is not None and s.fallback_tier == 0


def test_cold_dim_and_shadowed_paper_kept():
    img = paper_frame(BASE)[0]
    shadow = img.copy()
    y = int(BASE.scan_bottom * BASE.proc_h) - 40
    shadow[y - 25:y + 25] = _gain(shadow[y - 25:y + 25], 0.6)          # a shadow band across the board
    for v in (_tint(img, (1.0, 0.92, 0.8)), _gain(img, 0.5), shadow):
        s = _learnt(CAND).detect(v).state
        assert s is not None and s.fallback_tier == 0


def test_warm_floor_still_dropped():
    """Board edge in view, floor beyond it: wood (warm and darker) is still rejected."""
    img = _off_board(WOOD_FLOOR, shift=0.5, edge=0.3)
    assert _learnt(replace(CAND, paper_guard=False)).detect(img).state is not None
    assert _learnt(CAND).detect(img).state is None


def test_guard_rows_ignores_far_rows():
    """guard_rows < 1: floor beyond the board's far edge (far rows only) no longer drops it."""
    img = paper_frame(BASE)[0]
    y_far = int(BASE.scan_top * BASE.proc_h + 0.3 * (BASE.scan_bottom - BASE.scan_top) * BASE.proc_h)
    img[:y_far] = WOOD_FLOOR
    near = _learnt(replace(CAND, guard_warm_dark=False, guard_rows=0.6)).detect(img)
    assert near.state is not None
