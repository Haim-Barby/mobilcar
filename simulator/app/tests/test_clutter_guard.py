"""S13d-b: race-day clutter guard (`paper_guard`, dark_on_light only). A detection whose road
centre does not lie on the paper is dropped, so the filter holds instead of locking onto the
floor beyond the board edge (S13d: ~10 % of hold-out frames). The guard must not drop the
normal paper-mat detections, and must fall back to brightness only when the paper itself
reads warm (a warm room light)."""
from dataclasses import replace

import cv2
import numpy as np

from app.tests.synthetic_road import MARKER, PAPER, paper_frame
from app.vision.lane_detector import DetectorConfig, LaneDetector

BASE = replace(DetectorConfig.from_yaml(), polarity="dark_on_light")
BRIGHT_FLOOR = (150, 185, 215)      # BGR: beige floor, V 215 = 0.9 x the paper: passes brightness


def _det(guard: bool, **kw) -> LaneDetector:
    return LaneDetector(replace(BASE, paper_guard=guard, **kw))


def _started(guard: bool) -> LaneDetector:
    """A detector that has seen the board for the first frames (the car starts on it), so the
    paper colour is learnt before it faces the floor."""
    det = _det(guard)
    img, _ = paper_frame(BASE)
    for _ in range(det.cfg.guard_ref_frames):
        det.detect(img)
    return det


def _off_board(floor, shift: float = 0.0, edge: float = 0.8) -> np.ndarray:
    """Car facing off the board: a paper strip with the board's left edge line on the left,
    `floor` beyond it (from `edge` lane widths left of the centre), and dark marks on the floor
    where the road centre would be."""
    c = BASE
    img, centre = paper_frame(c, centre_shift=shift)
    k = c.k_width
    for y in range(int(c.vp_y) + 4, c.proc_h):
        w = k * (y - c.vp_y)
        x_floor = int(round(centre(y) - edge * w))       # board edge just right of the left edge line
        img[y, max(x_floor, 0):] = floor
        if (y // 24) % 2 == 0:                          # floor marks, dash-like, at the centre
            x = centre(y)
            half = max(1.0, 0.03 * w)
            cv2.line(img, (int(round(x - half)), y), (int(round(x + half)), y), MARKER, 1)
    return img


def test_guard_keeps_normal_paper_detection():
    for shift in (0.0, -0.3, 0.3):
        img, _ = paper_frame(BASE, centre_shift=shift)
        on, off = _det(True).detect(img), _det(False).detect(img)
        assert on.state is not None and on.state.fallback_tier == 0
        assert np.allclose(on.state.center_poly, off.state.center_poly)


def test_guard_drops_centre_on_bright_warm_floor():
    img = _off_board(BRIGHT_FLOOR)
    off = _started(False).detect(img).state
    assert off is not None                               # without the guard: a false lock
    assert _started(True).detect(img).state is None


def test_warm_test_dropped_when_the_paper_is_warm():
    """Paper under a warm light reads warm itself: the warm test would call it floor, so after
    the reference frames only brightness is used and the normal detection survives."""
    img, _ = paper_frame(BASE, centre_shift=0.0)
    warm = img.copy()
    paper = np.all(img == PAPER, axis=2)
    warm[paper] = (170, 205, 235)                        # cream: hue ~20, S ~70
    det = _det(True)
    states = [det.detect(warm).state for _ in range(det.cfg.guard_ref_frames + 1)]
    assert det._paper_ref is not None
    assert states[-1] is not None and states[-1].fallback_tier == 0


def test_guard_off_by_default_and_reset_relearns():
    assert DetectorConfig().paper_guard is False
    det = _started(True)
    assert det._paper_ref is not None
    det.reset()
    assert det._paper_ref is None and det._paper_refs == []


# ---------- race-day safety: mat type and floor colour (S13d-b review) ----------
WOOD_FLOOR = (60, 95, 140)          # BGR brown wood: warm and darker than the paper
GREY_DARK = (120, 120, 120)         # neutral grey floor, V 0.5 x the paper
GREY_BRIGHT = (220, 220, 220)       # neutral light grey floor, V 0.92 x the paper: looks like paper


def _same(a, b) -> bool:
    if (a.state is None) != (b.state is None):
        return False
    return a.state is None or np.array_equal(a.state.center_poly, b.state.center_poly)


def test_guard_never_runs_on_the_dark_mat():
    """Dark mat (white paint): fixed light_on_dark or auto, the guard computes nothing and the
    detections are bit-identical to the guard off."""
    from app.tests.synthetic_road import road_frame
    for pol in ("light_on_dark", "auto"):
        on = LaneDetector(replace(BASE, polarity=pol, paper_guard=True))
        off = LaneDetector(replace(BASE, polarity=pol, paper_guard=False))
        for shift in (0.0, -0.4, 0.4, 0.0, 0.2, -0.2, 0.0):
            img = road_frame(on.cfg, centre_shift=shift)[0]
            assert _same(on.detect(img), off.detect(img))
            assert on._guard_cum is None and on._paper_refs == []


def test_guard_waits_for_the_auto_decision():
    """auto: while undecided, a bright (paper-looking) frame gets the provisional dark_on_light
    guess; the guard must not run or learn on it."""
    det = LaneDetector(replace(BASE, polarity="auto", paper_guard=True))
    img, _ = paper_frame(det.cfg)
    for _ in range(det.cfg.auto_frames - 1):
        det.detect(img)
        assert det.polarity is None and det._guard_cum is None and det._paper_refs == []
    det.detect(img)                                       # vote complete: paper
    assert det.polarity == "dark_on_light"
    det.detect(img)
    assert det._guard_cum is not None


def test_wood_and_dark_floor_rejected():
    """Board still in view on the left (as in every real off-board frame): wood is warm, the
    dark grey floor is too dark against the local paper level."""
    for floor in (WOOD_FLOOR, GREY_DARK):
        img = _off_board(floor, shift=0.5, edge=0.3)
        assert _started(False).detect(img).state is not None, floor     # a false lock without it
        assert _started(True).detect(img).state is None, floor


def test_no_paper_on_near_rows_uses_the_brightest_band():
    """No paper on the near scan rows: their own level would be the floor's, so a neutral floor
    would pass as paper there. guard_level_floor bounds it by the brightest band (paper on the
    far rows), so the dark grey floor is still rejected; with the bound off the guard does nothing."""
    img = _off_board(GREY_DARK)
    assert _started(False).detect(img).state is not None
    assert _started(True).detect(img).state is None
    det = LaneDetector(replace(BASE, paper_guard=True, guard_level_floor=0.0))
    paper, _ = paper_frame(BASE)
    for _ in range(det.cfg.guard_ref_frames):
        det.detect(paper)
    assert _same(det.detect(img), _started(False).detect(img))


def test_bright_neutral_floor_degrades_to_no_effect():
    """A light grey floor cannot be told from paper: the guard then changes nothing (no
    extra holds), neither off the board nor on it."""
    img = _off_board(GREY_BRIGHT)
    assert _same(_started(True).detect(img), _started(False).detect(img))
    road, _ = paper_frame(BASE, centre_shift=0.2)
    road[np.all(road == (60, 95, 140), axis=2)] = GREY_BRIGHT      # grey instead of the wood around
    on = _started(True).detect(road)
    assert on.state is not None and _same(on, _started(False).detect(road))


def test_start_facing_wood_turns_the_warm_test_off():
    """The car is put down facing mostly wood: the paper reference then reads warm, the warm
    test switches off (brightness only), and normal paper frames are still detected."""
    det = _det(True)
    wood_view = _off_board(BRIGHT_FLOOR)
    wood_view[:] = np.where(np.all(wood_view == PAPER, axis=2)[..., None], BRIGHT_FLOOR, wood_view)
    for _ in range(det.cfg.guard_ref_frames):
        det.detect(wood_view)
    assert det._paper_ref >= det.cfg.guard_warm_paper
    for shift in (0.0, -0.3, 0.3):
        img, _ = paper_frame(BASE, centre_shift=shift)
        s = det.detect(img).state
        assert s is not None and s.fallback_tier == 0
