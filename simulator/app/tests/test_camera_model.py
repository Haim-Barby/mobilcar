"""CameraModel and BEV projection (stage 3b, S7)."""
import numpy as np
import pytest

from app.tests.synthetic_road import road_frame
from app.vision.bev import BevProjector
from app.vision.camera_model import CameraModel
from app.vision.lane_detector import DetectorConfig, LaneDetector


@pytest.fixture(scope="module")
def cfg():
    return DetectorConfig.from_yaml()


@pytest.fixture(scope="module")
def cam(cfg):
    return CameraModel.from_detector(cfg)


def test_nominal_camera_reproduces_real_yaml_width_model(cfg, cam):
    assert cam.horizon_y == pytest.approx(cfg.vp_y, abs=1e-6)
    ys = np.array([210.0, 260.0, 320.0, 355.0])
    assert cam.width_px(ys) == pytest.approx(cfg.width_at(ys), rel=1e-9)
    # one lane on the ground really is one lane width wide in the image
    for y in ys:
        X, Z = cam.to_ground(cam.cx, y)
        x1, _ = cam.to_image(X + cam.lane_width, Z)
        assert x1 - cam.cx == pytest.approx(cfg.width_at(y), rel=1e-6)
    assert abs(np.degrees(cam.pitch)) < 1.0      # the camera is close to level


def test_round_trip(cam):
    x = np.array([10.0, 200.0, 320.0, 630.0])
    y = np.array([200.0, 250.0, 300.0, 359.0])
    X, Z = cam.to_ground(x, y)
    assert (Z > 0).all()
    x2, y2 = cam.to_image(X, Z)
    assert x2 == pytest.approx(x) and y2 == pytest.approx(y)


def test_lateral_error_does_not_depend_on_fov(cfg):
    """BEV lateral distance = image offset / lane width at that row, whatever the focal length."""
    for hfov in (95.0, 120.0, 145.0):
        c = CameraModel.from_detector(cfg, hfov_deg=hfov)
        X, _ = c.to_ground(c.cx + 50.0, 300.0)
        assert X == pytest.approx(50.0 / cfg.width_at(300.0), rel=1e-6)


def test_width_model_moves_the_horizon(cam):
    c2 = cam.with_width_model(2.0, 165.0)
    assert c2.horizon_y == pytest.approx(165.0)
    assert c2.width_slope == pytest.approx(2.0)
    assert c2.pitch > cam.pitch


@pytest.mark.parametrize("shift", [-0.6, 0.0, 0.5])
def test_bev_state_of_straight_road(cfg, shift):
    img, _ = road_frame(cfg, centre_shift=shift)
    det = LaneDetector(cfg).detect(img)
    bp = BevProjector(cfg)
    for b in (bp.from_detection(det), bp.from_state(det.state, det)):
        assert b.space == "bev"
        assert b.lane_width == 1.0
        assert b.lateral_err == pytest.approx(shift, abs=0.06)
        assert abs(np.degrees(b.heading_err)) < 6.0 or shift != 0.0
        assert np.abs(b.curvature_ahead).max() < 0.1
        assert b.lateral_err == pytest.approx(det.state.lateral_err, abs=0.06)
    s = bp.sanity_check(det)
    assert s.ok is True and s.angle < 0.05 and s.width_err < 0.1


def test_heading_sign_matches_image(cfg):
    img, _ = road_frame(cfg, slope=-0.4)    # centre moves right going up the image
    det = LaneDetector(cfg).detect(img)
    b = BevProjector(cfg).from_detection(det)
    assert det.state.heading_err > 0 and b.heading_err > 0


def test_sanity_fails_with_wrong_pitch(cfg):
    img, _ = road_frame(cfg)
    det = LaneDetector(cfg).detect(img)
    wrong = CameraModel.from_detector(cfg).with_width_model(cfg.k_width, cfg.vp_y + 25.0)
    s = BevProjector(cfg, cam=wrong, per_frame_pitch=False).sanity_check(det)
    assert s.ok is False


def test_sanity_untestable_with_one_line(cfg):
    img, _ = road_frame(cfg, lines=(False, True, False))
    det = LaneDetector(cfg).detect(img)
    assert BevProjector(cfg).sanity_check(det).ok is None
    assert BevProjector(cfg).sanity_check(None).ok is None


def test_from_state_none_and_bev_passthrough(cfg):
    bp = BevProjector(cfg)
    assert bp.from_state(None) is None
    img, _ = road_frame(cfg)
    det = LaneDetector(cfg).detect(img)
    b = bp.from_detection(det)
    assert bp.from_state(b) is b


# ---------- S8b: curvature-aware sanity check ----------
def _bend_detection(cfg, cam, R=2.57, z0=1.0, x0=0.0, lines=(-1.0, 0.0, 1.0), rows=slice(None), swap=False):
    """Detection whose line points are a straight road turning left into concentric arcs at
    Z = z0 (centre radius R lane widths; R = 2.57 is the chicane's 0.9 m arc), projected through
    `cam` at the detector's scan rows. `swap` labels the left edge as the right one."""
    det_ref = LaneDetector(cfg).detect(road_frame(cfg)[0])          # any valid state
    scan = det_ref.rows.astype(float)[rows]
    pts = [np.empty((0, 2))] * 3
    for o in lines:
        r = R + o
        z_s = np.linspace(0.0, z0, 60) if z0 > 0 else np.empty(0)
        th = np.linspace(0.0, 1.2, 200)[1:]
        X = np.concatenate([np.full(len(z_s), x0 + o), x0 - R + r * np.cos(th)])
        Z = np.concatenate([z_s, z0 + r * np.sin(th)])
        x, y = cam.to_image(X, Z)
        up = np.concatenate([[True], np.diff(y) < 0])
        x, y = x[np.cumprod(up).astype(bool)], y[np.cumprod(up).astype(bool)]
        xs = np.interp(scan, y[::-1], x[::-1], left=np.nan, right=np.nan)
        ok = ~np.isnan(xs) & (xs >= 0) & (xs < cfg.proc_w)
        k = int(round(o)) + 1
        if swap and k == 0:
            k = 2
        pts[k] = np.column_stack([scan[ok], xs[ok]])
    det_ref.line_pts = tuple(pts)
    det_ref.width_model = (cfg.k_width, cfg.vp_y)
    return det_ref


@pytest.mark.parametrize("z0", [0.6, 1.0, 1.5])
def test_sanity_passes_concentric_arcs_at_bend_entry(cfg, cam, z0):
    """Straight under the car, a tight bend ahead: the old straight-line parallel test failed
    17-26% of these frames in the S8 sim; offset curves must pass."""
    s = BevProjector(cfg, per_frame_pitch=False).sanity_check(_bend_detection(cfg, cam, z0=z0))
    assert s.ok is True, s


@pytest.mark.parametrize("R", [2.57, 3.43])           # chicane 0.9 m, oval 1.2 m arcs
def test_sanity_passes_mid_bend_and_gap_is_normal_not_horizontal(cfg, cam, R):
    det = _bend_detection(cfg, cam, R=R, z0=0.0, x0=0.2)
    s = BevProjector(cfg, per_frame_pitch=False).sanity_check(det)
    assert s.ok is True and s.width_err < 0.1, s


def test_sanity_fails_when_an_edge_takes_the_other_side_label(cfg, cam):
    det = _bend_detection(cfg, cam, lines=(-1.0, 0.0), swap=True)   # left edge labelled right
    assert BevProjector(cfg, per_frame_pitch=False).sanity_check(det).ok is False


@pytest.mark.parametrize("lo, hi", [(2, 10), (1, 12)])
def test_sanity_fails_with_wrong_pitch_on_short_segments(cfg, lo, hi):
    """Only scan rows lo..hi visible (~0.6-1 lane widths of each line): too short for a curved
    reference. A wrong pitch must never pass: it fails, or (horizon too high, so the rows
    cover less ground than min_overlap) the pair is untestable."""
    img, _ = road_frame(cfg)
    det = LaneDetector(cfg).detect(img)
    det.line_pts = tuple(p[(p[:, 0] <= det.rows[lo]) & (p[:, 0] >= det.rows[hi])] for p in det.line_pts)
    assert BevProjector(cfg, per_frame_pitch=False).sanity_check(det).ok is True
    res = {}
    for dy in (25.0, -25.0):
        wrong = CameraModel.from_detector(cfg).with_width_model(cfg.k_width, cfg.vp_y + dy)
        res[dy] = BevProjector(cfg, cam=wrong, per_frame_pitch=False).sanity_check(det).ok
    assert res[25.0] is False and res[-25.0] is not True
    if hi - lo >= 11:
        assert res[-25.0] is False


def test_reference_fit_does_not_curve_through_few_or_close_points(cfg):
    bp = BevProjector(cfg)
    Z = np.array([0.45, 0.5, 0.55, 0.6, 0.65])
    X = np.array([0.0, 0.01, -0.01, 0.02, 0.0])
    assert len(bp.reference_fit(X, Z, 1.0)) == 2                   # span 0.2 < quad_min_span
    Z2 = np.linspace(0.4, 2.0, 4)
    assert len(bp.reference_fit(0.1 * Z2 ** 2, Z2, 1.0)) == 2      # 4 points < quad_min_pts
    Z3 = np.linspace(0.4, 2.0, 8)
    assert len(bp.reference_fit(0.1 * Z3 ** 2, Z3, 1.0)) == 3
