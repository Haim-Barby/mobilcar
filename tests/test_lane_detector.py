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
    frame = make_frame(cfg, road=(150, 150, 150))
    res = run(cfg, [frame])
    assert res.detection.source == LOST


def test_divider_crossing_center_in_turn_keeps_left_identity(cfg):
    """In a right turn, the left lane divider can cross image center (w/2);
    its LEFT boundary identity must be preserved so lane center stays to its right."""
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings
    from synthetic import bird_road

    apply_sim_settings(cfg)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    h = cfg.roi.bird_height
    hl = float(cfg.detector.half_lane_px)

    # Track both boundaries smoothly while shifting right into a turn
    for shift in (0.0, 0.35 * hl, 0.70 * hl, 1.0 * hl):
        bird = bird_road(cfg, center=False, left=True, right=True, shift=shift, road=(90, 90, 90))
        d = det.detect(bird)
        assert d.source in (EDGES, ONE_EDGE)

    # Now the left divider has crossed x = w/2 and the right edge is out of view.
    bird_turn = bird_road(cfg, center=False, left=True, right=False, shift=1.25 * hl, road=(90, 90, 90))
    d = det.detect(bird_turn)
    assert d.source == ONE_EDGE
    assert d.left_poly is not None and d.left_measured
    assert d.right_poly is None and not d.right_measured
    x_left = float(np.polyval(d.left_poly, 0.85 * h))
    x_center = float(np.polyval(d.poly, 0.85 * h))
    assert x_left > cfg.roi.bird_width / 2.0        # divider really crossed image center
    assert x_center > x_left + 0.5 * d.half_lane    # center stays to the right of the divider


def test_stale_wrong_estimate_does_not_flip_boundary_identity(cfg):
    """Opposite case: when an old boundary/center estimate is stale and wrong,
    a clear right-side boundary must still be assigned as RIGHT."""
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings
    from synthetic import bird_road

    apply_sim_settings(cfg)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    hl = float(cfg.detector.half_lane_px)

    # Inject a stale, wrong prior far from the actual right edge
    det.prev_poly = np.array([0.0, 0.0, w / 2.0 + 1.4 * hl])
    det.prev_left_poly = np.array([0.0, 0.0, 20.0])
    det.left_age = 1
    det.missed = 0

    bird = bird_road(cfg, center=False, left=False, right=True, shift=-0.2 * hl, road=(90, 90, 90))
    d = det.detect(bird)
    assert d.source == ONE_EDGE
    assert d.right_poly is not None and d.right_measured
    assert d.left_poly is None
    assert float(np.polyval(d.poly, 0.85 * h)) < float(np.polyval(d.right_poly, 0.85 * h))


def test_occluded_boundary_recovers_without_lane_jump(cfg):
    """One boundary disappears briefly and returns: estimate stays on the right side
    and converges back to EDGES without jumping to an adjacent lane."""
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings
    from synthetic import bird_road

    apply_sim_settings(cfg)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    h = cfg.roi.bird_height

    both = bird_road(cfg, center=False, left=True, right=True, shift=10.0, road=(90, 90, 90))
    left_only = bird_road(cfg, center=False, left=True, right=False, shift=10.0, road=(90, 90, 90))

    d0 = det.detect(both)
    assert d0.source == EDGES
    c0 = float(np.polyval(d0.poly, 0.85 * h))

    for _ in range(3):
        d_occ = det.detect(left_only)
        assert d_occ.source == ONE_EDGE and d_occ.left_measured and not d_occ.right_measured
        assert abs(float(np.polyval(d_occ.poly, 0.85 * h)) - c0) < 20.0

    d_back = det.detect(both)
    assert d_back.source == EDGES and d_back.left_measured and d_back.right_measured
    assert abs(float(np.polyval(d_back.poly, 0.85 * h)) - c0) < 15.0


def test_ambiguous_single_boundary_drops_confidence_to_memory_then_lost(cfg):
    """An unanchored single boundary right at car center in lane-boundary mode has
    two plausible interpretations -> lower confidence and use MEMORY/LOST."""
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings
    from synthetic import bird_road

    apply_sim_settings(cfg)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    # Single line right at x = w/2 = 160 with no prior tracking
    ambig = bird_road(cfg, center=False, left=False, right=True, shift=-cfg.detector.half_lane_px, road=(90, 90, 90))
    d = det.detect(ambig)
    assert d.source == LOST and d.confidence < 0.5


def test_checkered_start_line_does_not_corrupt_boundaries_or_width(cfg):
    """A horizontal checkered start line must not be treated as a lane boundary
    or shrink half_lane."""
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings
    from synthetic import bird_road, draw_start_line_bird

    apply_sim_settings(cfg)
    det = LaneDetector(cfg.detector, cfg.roi.bird_width, cfg.roi.bird_height)
    h = cfg.roi.bird_height

    bird = bird_road(cfg, center=False, left=True, right=True, shift=0.0, road=(90, 90, 90))
    bird_start = draw_start_line_bird(bird, y_center=620, band_height=36)
    d = det.detect(bird_start)
    assert d.source == EDGES
    assert abs(float(np.polyval(d.poly, 0.85 * h)) - cfg.roi.bird_width / 2.0) < 15.0
    assert abs(d.half_lane - cfg.detector.half_lane_px) < 15.0


def test_fragmented_slanted_edge_in_curve_chains_and_tracks(cfg):
    """In a sharp curve, a solid outer edge can break into short, nearly-vertical
    fragments along a diagonal line in bird's-eye view. Chaining must connect them
    by centroid secant instead of dropping the road to LOST."""
    import cv2
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings

    apply_sim_settings(cfg)
    cfg.detector.half_lane_px = 140
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    det = LaneDetector(cfg.detector, w, h)
    bird = np.full((h, w, 3), (90, 90, 90), np.uint8)
    # Four short, nearly-vertical fragments along a slanted right edge (dx/dy ~ 0.52)
    for cx, cy in ((290, 305), (266, 255), (234, 193), (192, 114)):
        cv2.rectangle(bird, (cx - 5, cy - 16), (cx + 5, cy + 16), (240, 240, 240), -1)
    # One left divider dash lower down
    cv2.line(bird, (80, 465), (112, 558), (240, 240, 240), 10)

    d = det.detect(bird)
    assert d.source == EDGES
    assert d.left_measured and d.right_measured
    assert float(np.polyval(d.left_poly, 0.5 * h)) < float(np.polyval(d.poly, 0.5 * h)) < float(np.polyval(d.right_poly, 0.5 * h))


def test_turn_does_not_jump_to_adjacent_lane_when_outer_edge_appears(cfg):
    """While tracking the right lane (divider on left, outer edge on right), if the
    right edge leaves view during a right turn and the adjacent left lane's outer edge
    appears, the detector must NOT pair (outer_left, divider) and jump into the left lane."""
    import cv2
    from mobilcar.lane_detector import LaneDetector
    from mobilcar.pipeline import apply_sim_settings

    apply_sim_settings(cfg)
    w, h = cfg.roi.bird_width, cfg.roi.bird_height
    cfg.detector.half_lane_px = 90
    cfg.detector.boundary_match_px = 65.0
    det = LaneDetector(cfg.detector, w, h)

    # Establish tracking in the right lane: divider at x=110, right edge at x=290 -> center at 200
    b_init = np.full((h, w, 3), (90, 90, 90), np.uint8)
    cv2.line(b_init, (110, 40), (110, h - 1), (240, 240, 240), 8)
    cv2.line(b_init, (290, 40), (290, h - 1), (240, 240, 240), 8)
    d_init = det.detect(b_init)
    assert d_init.source == EDGES
    assert abs(float(np.polyval(d_init.poly, 0.85 * h)) - 200.0) < 10.0

    # Turn frame: right edge (290) exits view; divider moves 50px right (110 -> 160);
    # adjacent left lane's outer edge enters at x=10 (pair (10, 160) has valid width 150!).
    b_turn = np.full((h, w, 3), (90, 90, 90), np.uint8)
    cv2.line(b_turn, (10, 40), (10, h - 1), (240, 240, 240), 8)
    cv2.line(b_turn, (160, 40), (160, h - 1), (240, 240, 240), 8)
    d_turn = det.detect(b_turn)

    # Must NOT jump to left lane (center=85); must preserve divider (160) as LEFT boundary!
    assert d_turn.source == ONE_EDGE
    assert d_turn.left_poly is not None and d_turn.right_poly is None
    assert abs(float(np.polyval(d_turn.left_poly, 0.85 * h)) - 160.0) < 10.0
    assert float(np.polyval(d_turn.poly, 0.85 * h)) > 190.0
