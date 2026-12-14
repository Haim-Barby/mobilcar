"""S14w: wide entry before bends tighter than R_min (PD `wide_entry`), the out-in-out oracle line
(bend_check `oio_offsets`) and the referee's per-segment stats."""
from dataclasses import replace

import numpy as np
import pytest

from app.control.latency_comp import CommandHistory, PredictModel
from app.control.pd_image import PDImageConfig, PDImageController
from app.sim import track_gen
from app.sim.referee import Referee
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
from app.tools.bend_check import oio_offsets
from app.training.benchmark import RunSpec, run_bypass
from app.vision.lane_detector import DetectorConfig
from app.vision.lane_state import LaneState

REAL = CarParams.from_yaml(car_yaml_path("real"))
DET = DetectorConfig.from_yaml()
MODEL = PredictModel.from_car(REAL, DET)
WE = PDImageConfig(wide_entry=1.0, we_r_out_m=0.13, we_inside=1.0, we_max_off_m=0.02, we_rate=1e3)


def _ctrl(cfg=WE):
    c = PDImageController.for_detector(DET, cfg)
    c.history = CommandHistory(MODEL)
    return c


def _width_px(w_m):
    """Lane width in px at the near row for a lane of w_m metres (pixel = h / (y - vp) metres)."""
    return w_m * (DET.near_row - MODEL.vp_y) / MODEL.cam_height_m


def _bend_state(a, w_m=0.05):
    """Image state of a centre line through the camera column at the near row that bends with
    x = cam_x + a (near_row - y)^2 going up (a > 0: bends right)."""
    p = np.array([a, -2 * a * DET.near_row, DET.cam_x + a * DET.near_row ** 2])
    wpx = _width_px(w_m)
    return LaneState(0.0, p, None, None, wpx, 0.0, 0.0, np.zeros(3), (True, True, True), 0, 1.0)


def _settle(c, s):
    """Offset after two frames (the first one has no dt, so the rate limit holds it at 0)."""
    c.wide_entry_offset(s, 0.0)
    return c.wide_entry_offset(s, 0.1)[0]


def _radius(a):
    k, _ = _ctrl().near_curvature(_bend_state(a))
    return 1.0 / abs(k), np.sign(k)


TIGHT, WIDE = 0.02, 0.0005      # image bend strengths (checked against the radius below)


def test_predict_model_carries_the_camera_height():
    assert MODEL.cam_height_m == pytest.approx(0.032)


def test_lane_width_in_metres_from_the_near_row():
    _, w = _ctrl().near_curvature(_bend_state(WIDE, w_m=0.07))
    assert w == pytest.approx(0.07, rel=1e-6)


def test_test_bends_are_on_both_sides_of_rmin():
    r_t, s_t = _radius(TIGHT)
    r_w, s_w = _radius(WIDE)
    assert r_t < 0.13 < 0.3 < r_w and s_t == s_w == 1.0          # a > 0 bends right


def test_offset_inside_on_a_sub_rmin_bend_and_zero_on_a_normal_one():
    assert _settle(_ctrl(), _bend_state(TIGHT)) > 0.0       # right bend: inside is right (+)
    assert _settle(_ctrl(), _bend_state(-TIGHT)) < 0.0
    assert _settle(_ctrl(), _bend_state(WIDE)) == 0.0


def test_offset_is_zero_on_a_narrow_lane_and_grows_with_the_width():
    offs = []
    for w in (0.04, 0.045, 0.05, 0.06, 0.08):
        offs.append(abs(_settle(_ctrl(replace(WE, we_max_off_m=0.03)), _bend_state(TIGHT, w_m=w))))
    assert offs[0] == 0.0                                   # below we_w_min_m
    assert offs[1] == pytest.approx(0.045 - 0.0135 - 0.01)  # W - half track - margin
    assert offs[1] < offs[2] < offs[3] and offs[3] == pytest.approx(0.03) == offs[4]   # capped


def test_offset_is_rate_limited():
    c = _ctrl(replace(WE, we_rate=0.1))
    s = _bend_state(TIGHT)
    o0, _ = c.wide_entry_offset(s, 0.0)
    o1, _ = c.wide_entry_offset(s, 0.04)
    assert o0 == 0.0 and o1 == pytest.approx(0.004)


def test_outside_phase_only_with_r_out_above_r_min():
    a = next(x for x in np.geomspace(WIDE, TIGHT, 60) if _radius(x)[0] < 0.25)   # 0.13 < R < 0.25
    assert _radius(a)[0] > 0.13
    s = _bend_state(a)
    o_strict = _settle(_ctrl(), s)
    o_out = _settle(_ctrl(replace(WE, we_r_out_m=0.3)), s)
    assert o_strict == 0.0 and o_out < 0.0                  # right bend: outside is left (-)


def test_flag_off_is_bit_identical_to_the_baseline():
    """wide_entry 0 (the default) with every other wide-entry field set: the run equals the baseline."""
    base = PDImageConfig.from_yaml("app/control/config/tuned_real_comp.yaml")
    off = run_bypass("m_tight", 100, RunSpec(base, car="real_hard", duration_s=8.0))
    set_ = run_bypass("m_tight", 100, RunSpec(replace(base, we_r_out_m=0.3, we_inside=0.5, we_max_off_m=0.01),
                                              car="real_hard", duration_s=8.0))
    assert set_.we_frames == 0
    assert (set_.distance_total_m, set_.exits, set_.max_abs_cte) == (off.distance_total_m, off.exits, off.max_abs_cte)


def test_strict_trigger_fires_on_a_normal_bend_noise_free():
    """The S14w no-go, pinned: the image quadratic reads the near-row radius too tight, so even with no
    noise the strict trigger (R < 0.13 m) fires on m_oval (tightest bend 0.20 m). If a perception
    change fixes this, this test fails and the wide entry can be re-gated."""
    base = PDImageConfig.from_yaml("app/control/config/tuned_real_comp.yaml")
    on = run_bypass("m_oval", 100, RunSpec(replace(base, **{k: getattr(WE, k) for k in
                                                          ("wide_entry", "we_r_out_m", "we_inside", "we_max_off_m")}),
                                         car="real", duration_s=8.0, noise=False))
    assert on.we_false > 0.2 * on.n_frames


def test_oio_line_is_zero_without_sub_rmin_bends_and_bounded():
    tr = track_gen.get_track("m_holdout", 0.05)
    assert not oio_offsets(tr, 0.13).any()
    tr = track_gen.get_track("m_tight", 0.05)
    o = oio_offsets(tr, 0.13, max_off=0.02)
    assert np.abs(o).max() <= 0.02 + 1e-9 and np.abs(o).max() > 0.015


def test_oio_line_opens_the_s_bend_above_rmin():
    tr = track_gen.get_track("m_tight", 0.05)
    o = oio_offsets(tr, 0.13, max_off=0.0265)
    p = tr.xy + o[:, None] * tr.right

    def r_min(q, h=3):
        a, c = np.roll(q, h, 0), np.roll(q, -h, 0)
        ab, bc, ca = (np.linalg.norm(u, axis=1) for u in (a - q, q - c, c - a))
        cr = np.abs((q - a)[:, 0] * (c - a)[:, 1] - (q - a)[:, 1] * (c - a)[:, 0])
        return float((ab * bc * ca / np.maximum(2 * cr, 1e-12)).min())

    assert r_min(tr.xy) < 0.12 and r_min(p) > 0.13


def test_referee_segments_and_wheel_margin():
    tr = track_gen.get_track("m_uturn", 0.05)
    car = replace(REAL, latency_s=0.0)
    x, y, psi = tr.pose_at(0.0)
    veh = Vehicle(car, x, y, psi)
    ref = Referee(tr, veh)
    ref.update(0.0)
    seg = ref.scores()["segments"]
    assert seg["straight"]["frames"] == 1 and seg["tight"]["frames"] == 0
    # on the centre line, square: margin = lane width - half the wheel track (front wheels)
    assert seg["straight"]["min_margin_m"] == pytest.approx(0.05 - car.track_m / 2, abs=2e-3)
