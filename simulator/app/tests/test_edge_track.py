"""S14p tracked-edge fallback (app/vision/edge_track.py) on synthetic line components.

The line mask is drawn from ground coordinates with the tracker's own camera, so the expected
target (the edge moved half a lane width toward the car) is known exactly."""
import cv2
import numpy as np
import pytest

from app.control.pd_image import PDImageController
from app.vision.edge_track import GRACE, HOLD, PASS, STOP, TRACK, EdgeTrackConfig, EdgeTracker
from app.vision.lane_detector import Detection, DetectorConfig, LaneDetector
from app.vision.lane_state import LaneState

DC = DetectorConfig.from_yaml()
WIDTH = DC.k_width * (DC.near_row - DC.vp_y)        # lane width at near_row (px), nominal pitch
ON = EdgeTrackConfig(enabled=True)


def make():
    det = LaneDetector(DC)
    det._last_polarity = "dark_on_light"
    return det, EdgeTracker(det, ON)


def cam(tr):
    return tr._cam(WIDTH)


def roi(det):
    return int(det.band_idx.min()), int(det.band_idx.max()) + 1


def set_lines(det, tr, lines):
    """Draw ground polylines [(X array, Z array), ...] into the scan region and label them like
    `_mark_solid_cc` does (connected components of the line mask)."""
    y0, y1 = roi(det)
    mask = np.zeros((y1 - y0, DC.proc_w), np.uint8)
    for X, Z in lines:
        x, y = cam(tr).to_image(np.asarray(X, float), np.asarray(Z, float))
        pts = np.column_stack([x, y - y0]).round().astype(np.int32)
        cv2.polylines(mask, [pts], False, 255, 3)
    _, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    det._cc = (lab, stats, cents, y0, np.zeros(len(stats), bool))


def edge_pts(det, tr, X, Z):
    """The edge's points on the detector's scan rows (what the DP path matches)."""
    x, y = cam(tr).to_image(np.asarray(X, float), np.asarray(Z, float))
    o = np.argsort(y)
    ys = det.rows.astype(float)
    xs = np.interp(ys, y[o], x[o])
    ok = (ys >= y.min()) & (ys <= y.max())
    return np.column_stack([ys[ok], xs[ok]])


def state(conf=0.8, tier=0, x_near=None, x_far=None, visible=(True, True, True)):
    x_near = DC.cam_x if x_near is None else x_near
    x_far = DC.cam_x + 0.2 * WIDTH if x_far is None else x_far
    poly = np.polyfit([DC.far_row, DC.near_row], [x_far, x_near], 1)
    return LaneState(t=0.0, center_poly=np.concatenate([[0.0], poly]), left_poly=None, right_poly=None,
                     lane_width=WIDTH, lateral_err=(x_near - DC.cam_x) / WIDTH, heading_err=0.0, curvature_ahead=np.zeros(3),
                     visible=visible, fallback_tier=tier, confidence=conf)


def detection(det, right=None, left=None, st=None):
    e = np.empty((0, 2))
    return Detection(rows=det.rows, runs=[], line_pts=(e if left is None else left, e, e if right is None else right),
                     width_model=(DC.k_width, DC.vp_y), state=st)


Z = np.linspace(0.6, 4.0, 60)
RIGHT_EDGE = (np.full_like(Z, 1.0), Z)                  # straight road, right edge 1 lane right of the car


def trusted_frame(det, tr, t=0.0):
    set_lines(det, tr, [RIGHT_EDGE])
    s = state()
    return tr.step(detection(det, right=edge_pts(det, tr, *RIGHT_EDGE), st=s), s, t, WIDTH), s


def lost_frame(det, tr, t, lines=(RIGHT_EDGE,), filt=None):
    set_lines(det, tr, list(lines))
    filt = filt if filt is not None else state(conf=0.2, tier=3, visible=(False, False, False))
    return tr.step(detection(det, st=None), filt, t, WIDTH)


def test_off_by_default_passes_through():
    det = LaneDetector(DC)
    det._last_polarity = "dark_on_light"
    tr = EdgeTracker(det)
    s = state(conf=0.1, tier=3)
    assert tr.step(detection(det), s, 0.0, WIDTH) is s and tr.mode == PASS


def test_trusted_frame_passes_and_remembers_the_edge():
    det, tr = make()
    out, s = trusted_frame(det, tr)
    assert out is s and tr.mode == PASS
    assert tr.edge is not None and tr.fwd is not None and tr.fwd[1] > 0.9   # along the road, away from the car
    assert tr.turn == 1.0                                                   # trusted centre goes right


def test_untrusted_frame_follows_the_edge_half_a_lane_toward_the_car():
    det, tr = make()
    trusted_frame(det, tr)
    out = lost_frame(det, tr, 0.05)
    assert tr.mode == TRACK and out.confidence == ON.track_conf and out.fallback_tier == 1
    for y in (DC.near_row, DC.far_row):
        zr = float(cam(tr).z_of_row(np.array([y]))[0])
        x_exp = float(cam(tr).to_image(np.array([0.5]), np.array([zr]))[0][0])
        w_y = WIDTH * (y - DC.vp_y) / (DC.near_row - DC.vp_y)
        assert abs(out.center_x(y) - x_exp) < 0.1 * w_y


def test_lone_line_side_is_not_reassigned_while_tracking():
    """S13s fault (3): the filter accepts the tracked RIGHT edge as a LEFT edge (road on its
    right, so the centre one lane to its right); the tracker keeps the road on the car's side."""
    det, tr = make()
    trusted_frame(det, tr)
    wrong = state(conf=0.3, tier=1, x_near=DC.cam_x + 2.0 * WIDTH, x_far=DC.cam_x + 2.0 * WIDTH,
                  visible=(True, False, False))
    set_lines(det, tr, [RIGHT_EDGE])
    det_wrong = detection(det, left=edge_pts(det, tr, *RIGHT_EDGE), st=wrong)
    out = tr.step(det_wrong, wrong, 0.05, WIDTH)
    assert tr.mode == TRACK
    z_near = cam(tr).z_of_row(np.array([DC.near_row]))
    edge_x = float(cam(tr).to_image(np.array([1.0]), z_near)[0][0])
    assert out.center_x(DC.near_row) < edge_x                 # target left of the right edge, on the road


def test_hairpin_follows_the_edge_ahead_not_its_far_side():
    """A right U whose inner edge runs across the image: the target goes right (the way the car
    drove along the edge), never toward the edge's folded-back far side."""
    det, tr = make()
    trusted_frame(det, tr)
    th = np.linspace(np.pi, 0.0, 80)                         # inner edge: half circle around (1.6, 1.4)
    u_edge = (1.6 + 0.6 * np.cos(th), 1.4 + 0.6 * np.sin(th))
    # bridge from the straight edge into the U so the component stays one line
    bridge = (np.full(20, 1.0), np.linspace(0.6, 1.4, 20))
    tr.edge = edge_pts(det, tr, *bridge)
    set_lines(det, tr, [bridge, u_edge])
    out = tr.step(detection(det), state(conf=0.2, tier=3), 0.05, WIDTH)
    assert tr.mode == TRACK
    assert out.center_x(DC.far_row) > DC.cam_x                # steers right, around the U


def test_edge_lost_holds_the_turn_then_stops():
    det, tr = make()
    trusted_frame(det, tr)
    out = lost_frame(det, tr, 0.05, lines=())
    assert tr.mode == HOLD and out.fallback_tier == 3 and out.confidence == ON.hold_conf
    assert out.center_x(DC.near_row) - DC.cam_x == pytest.approx(ON.hold_e * WIDTH)
    assert tr.edge is None                                    # never picked up again from scratch
    lost_frame(det, tr, 0.05 + ON.hold_s / 2, lines=(RIGHT_EDGE,))
    assert tr.mode == HOLD                                    # the line is back, but not re-acquired
    out = lost_frame(det, tr, 0.1 + ON.hold_s, lines=())
    assert tr.mode == STOP and out.confidence == 0.0


def test_tracking_is_limited_since_the_last_trusted_frame():
    det, tr = make()
    trusted_frame(det, tr)
    for t in np.arange(0.05, ON.track_s, 0.25):               # found on every frame
        lost_frame(det, tr, float(t))
        assert tr.mode == TRACK
    lost_frame(det, tr, ON.track_s + 0.01)                    # still found, but too long without trust
    assert tr.mode == HOLD


def test_one_trusted_frame_does_not_end_a_fallback():
    """192342 f915: a single bad tier-0 frame at the apex flipped the held turn."""
    det, tr = make()
    trusted_frame(det, tr)
    lost_frame(det, tr, 0.05, lines=())
    assert tr.mode == HOLD
    turn = tr.turn
    for k in range(ON.trust_frames - 1):
        bad = state(x_far=DC.cam_x - 1.0 * WIDTH)             # trusted-looking, centre to the left
        set_lines(det, tr, [])
        tr.step(detection(det, st=bad), bad, 0.1 + 0.03 * k, WIDTH)
        assert tr.mode == HOLD and tr.turn == turn
    trusted_frame(det, tr, 0.1 + 0.03 * ON.trust_frames)
    assert tr.mode == PASS


def test_switch_is_flagged_and_pd_derivative_resets():
    det, tr = make()
    trusted_frame(det, tr)
    assert not tr.switched
    lost_frame(det, tr, 0.05)
    assert tr.switched
    lost_frame(det, tr, 0.1)
    assert not tr.switched
    pd = PDImageController.for_detector(DC)
    pd.step(state(x_near=DC.cam_x - WIDTH), 0.0)
    pd.step(state(x_near=DC.cam_x), 0.03)
    assert pd._de != 0.0
    pd.reset_derivative()
    assert pd._de == 0.0 and pd._prev_e is None


def test_light_on_dark_is_never_touched():
    det, tr = make()
    det._last_polarity = "light_on_dark"
    s = state(conf=0.1, tier=3)
    assert tr.step(detection(det), s, 0.0, WIDTH) is s and tr.mode == PASS


def test_from_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("pd:\n  kp: 0.2\nedge_track:\n  enabled: true\n  hold_s: 1.0\n  trust_frames: 4\n", encoding="utf-8")
    c = EdgeTrackConfig.from_yaml(p)
    assert c.enabled is True and c.hold_s == 1.0 and c.trust_frames == 4 and isinstance(c.trust_frames, int)
    p.write_text("pd:\n  kp: 0.2\n", encoding="utf-8")
    assert EdgeTrackConfig.from_yaml(p).enabled is False
    p.write_text("edge_track:\n  bogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        EdgeTrackConfig.from_yaml(p)


def test_pipeline_default_is_unchanged():
    from app.pipeline import Pipeline
    pipe = Pipeline()
    assert pipe.edge_track.cfg.enabled is False


# ---- S14q: target continuity + inner-edge preference (drive 224945, top-right corner) ----
LEFT_EDGE = (np.full_like(Z, -1.0), Z)                  # left edge 1 lane left of the car


def test_keep_offset_targets_the_trusted_centre_not_the_outer_lane():
    """The tracker followed the OUTER (left) edge of a right-hand lane: offset 0.5 aimed half a lane off
    it; keep_offset aims at the trusted centre's distance (here 1 lane: the centre is under the car)."""
    det = LaneDetector(DC)
    det._last_polarity = "dark_on_light"
    tr = EdgeTracker(det, EdgeTrackConfig(enabled=True, keep_offset=True))
    set_lines(det, tr, [LEFT_EDGE])
    s = state(x_far=DC.cam_x)                                   # straight, centre under the car
    tr.step(detection(det, left=edge_pts(det, tr, *LEFT_EDGE), st=s), s, 0.0, WIDTH)
    assert tr.offset == pytest.approx(1.0, abs=0.1)
    out = lost_frame(det, tr, 0.05, lines=(LEFT_EDGE,))
    assert tr.mode == TRACK
    w_near = WIDTH
    assert abs(out.center_x(DC.near_row) - DC.cam_x) < 0.15 * w_near


def test_keep_offset_off_keeps_the_old_half_lane():
    det, tr = make()
    trusted_frame(det, tr)
    assert tr.offset == ON.offset


def test_prefer_inner_remembers_the_inside_edge_of_the_turn():
    det = LaneDetector(DC)
    det._last_polarity = "dark_on_light"
    both = (LEFT_EDGE, RIGHT_EDGE)
    for prefer, side in ((False, -1.0), (True, 1.0)):
        tr = EdgeTracker(det, EdgeTrackConfig(enabled=True, prefer_inner=prefer))
        set_lines(det, tr, list(both))
        s = state(x_far=DC.cam_x + 0.3 * WIDTH)                  # turns right: the right edge is inside
        left = edge_pts(det, tr, *LEFT_EDGE)
        right = edge_pts(det, tr, *RIGHT_EDGE)[:-2]             # fewer points than the left (outer) edge
        tr.step(detection(det, left=left, right=right, st=s), s, 0.0, WIDTH)
        X, _ = cam(tr).to_ground(tr.edge[:, 1], tr.edge[:, 0])
        assert np.sign(np.median(X)) == side


def _relock_flip_then_drop(cfg):
    """S14t (drive 225805 f512-515): hold LEFT, 3 trusted frames (the count runs during the hold), the
    third re-locks with the centre to the RIGHT (far leg), the next frame drops out."""
    det = LaneDetector(DC)
    det._last_polarity = "dark_on_light"
    tr = EdgeTracker(det, cfg)
    left = state(x_far=DC.cam_x - 0.5 * WIDTH)
    set_lines(det, tr, [])
    tr.step(detection(det, st=left), left, 0.0, WIDTH)
    assert tr.turn == -1.0
    lost_frame(det, tr, 0.04, lines=())
    assert tr.mode == HOLD
    right = state(x_far=DC.cam_x + 1.0 * WIDTH)
    for k in range(cfg.trust_frames):
        tr.step(detection(det, st=right), right, 0.08 + 0.04 * k, WIDTH)
    assert tr.mode == PASS                                     # a legitimate re-lock
    out = lost_frame(det, tr, 0.08 + 0.04 * cfg.trust_frames, lines=())
    return tr, out


def test_relock_flip_then_dropout_holds_the_old_side_with_turn_confirm():
    tr, out = _relock_flip_then_drop(EdgeTrackConfig(enabled=True, track_s=0.0, turn_confirm=3))
    assert tr.mode == HOLD and tr.turn == -1.0
    assert out.center_x(DC.near_row) < DC.cam_x                # holds left, never full right
    tr, out = _relock_flip_then_drop(EdgeTrackConfig(enabled=True, track_s=0.0))   # pre-S14t: flips
    assert tr.turn == 1.0 and out.center_x(DC.near_row) > DC.cam_x


def test_turn_confirm_takes_a_side_change_that_persists():
    det = LaneDetector(DC)
    det._last_polarity = "dark_on_light"
    tr = EdgeTracker(det, EdgeTrackConfig(enabled=True, track_s=0.0, turn_confirm=3))
    set_lines(det, tr, [])
    left, right = state(x_far=DC.cam_x - 0.5 * WIDTH), state(x_far=DC.cam_x + 0.5 * WIDTH)
    tr.step(detection(det, st=left), left, 0.0, WIDTH)
    for k, want in enumerate((-1.0, -1.0, 1.0)):              # the S: right on 3 trusted frames in a row
        tr.step(detection(det, st=right), right, 0.04 * (k + 1), WIDTH)
        assert tr.turn == want


def test_pipeline_writes_edge_debug_only_when_on():
    from app.pipeline import EDGE_DEBUG, Pipeline, debug_row
    frame = np.full((DC.proc_h, DC.proc_w, 3), 200, np.uint8)
    off = Pipeline()
    assert off.debug_fields() == () and not set(EDGE_DEBUG) & set(debug_row(off.step(frame, 0.0)))
    on = Pipeline(edge_cfg=ON)
    assert on.debug_fields() == EDGE_DEBUG and set(EDGE_DEBUG) <= set(debug_row(on.step(frame, 0.0)))


# ---- S14x: hold grace (block 164301 lap 3: a full-lock hold on the straight just before the bend) ----
GRACE_CFG = EdgeTrackConfig(enabled=True, track_s=0.0, turn_confirm=3, hold_grace=3, grace_ef_max=0.5)


def _grace_tracker(cfg, ef_lw):
    """Trusted bend to the LEFT (turn -1), then trusted frames with the centre at e_far = ef_lw lane widths."""
    det = LaneDetector(DC)
    det._last_polarity = "dark_on_light"
    tr = EdgeTracker(det, cfg)
    set_lines(det, tr, [])
    w_far = WIDTH * tr._far_scale()
    bend = state(x_far=DC.cam_x - 1.3 * w_far)
    tr.step(detection(det, st=bend), bend, 0.0, WIDTH)
    assert tr.turn == -1.0
    s = state(x_far=DC.cam_x + ef_lw * w_far)
    tr.step(detection(det, st=s), s, 0.04, WIDTH)
    return det, tr, s


def test_grace_keeps_the_last_centre_while_the_bend_has_not_started():
    det, tr, s = _grace_tracker(GRACE_CFG, -0.21)
    assert tr.last_ef == pytest.approx(-0.21, abs=1e-6)
    confs = []
    for k in range(GRACE_CFG.hold_grace):
        out = lost_frame(det, tr, 0.08 + 0.04 * k, lines=())
        assert tr.mode == GRACE and out.fallback_tier == 2
        assert out.center_x(DC.near_row) == pytest.approx(s.center_x(DC.near_row))   # no full-lock target
        assert out.center_x(DC.far_row) == pytest.approx(s.center_x(DC.far_row))
        confs.append(out.confidence)
    assert confs[0] == GRACE_CFG.grace_conf and confs == sorted(confs, reverse=True)
    assert max(confs) < GRACE_CFG.conf_trust
    out = lost_frame(det, tr, 0.2, lines=())                    # past the grace: today's hold
    assert tr.mode == HOLD and out.center_x(DC.near_row) < DC.cam_x


def test_one_trusted_frame_ends_the_grace():
    det, tr, s = _grace_tracker(GRACE_CFG, -0.21)
    lost_frame(det, tr, 0.08, lines=())
    assert tr.mode == GRACE
    tr.step(detection(det, st=s), s, 0.12, WIDTH)
    assert tr.mode == PASS                                     # no trust_frames needed after a grace
    lost_frame(det, tr, 0.16, lines=())
    assert tr.mode == GRACE                                    # a new dropout gets a new grace


def test_inside_the_bend_the_hold_starts_at_once():
    det, tr, _ = _grace_tracker(GRACE_CFG, -1.3)
    out = lost_frame(det, tr, 0.08, lines=())
    assert tr.mode == HOLD and out.fallback_tier == 3
    assert out.center_x(DC.near_row) - DC.cam_x == pytest.approx(-GRACE_CFG.hold_e * WIDTH)


def test_grace_off_by_default():
    det, tr, _ = _grace_tracker(EdgeTrackConfig(enabled=True, track_s=0.0, turn_confirm=3), -0.21)
    lost_frame(det, tr, 0.08, lines=())
    assert tr.mode == HOLD
