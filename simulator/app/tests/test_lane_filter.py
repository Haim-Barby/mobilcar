"""Unit tests for the alpha-beta lane filter."""
import numpy as np
import pytest

from app.vision.lane_detector import DetectorConfig
from app.vision.lane_filter import FilterConfig, LaneFilter
from app.vision.lane_state import LaneState

CFG = DetectorConfig()
W_NEAR = float(CFG.width_at(CFG.near_row))


def meas(x_near_shift: float, t: float, conf: float = 0.9, visible=(True, True, True), tier: int = 0) -> LaneState:
    """A straight centre line towards the VP, shifted at the near row by lane widths."""
    s = x_near_shift * W_NEAR / (CFG.near_row - CFG.vp_y)
    slope = (CFG.cam_x - CFG.vp_x) / (CFG.proc_h - CFG.vp_y) + s
    poly = np.array([0.0, slope, CFG.vp_x - slope * CFG.vp_y])
    return LaneState(t=t, center_poly=poly, left_poly=None, right_poly=None, lane_width=W_NEAR,
                     lateral_err=0.0, heading_err=0.0, curvature_ahead=np.zeros(3),
                     visible=visible, fallback_tier=tier, confidence=conf)


def near_x(state):
    return state.center_x(CFG.near_row)


def test_first_measurement_initialises():
    f = LaneFilter(CFG)
    assert f.update(None, 0.0) is None
    m = meas(0.2, 0.0)
    out = f.update(m, 0.0)
    assert near_x(out) == pytest.approx(near_x(m))
    assert out.fallback_tier == 0


def test_converges_to_steady_measurement():
    f = LaneFilter(CFG)
    f.update(meas(0.0, 0.0), 0.0)
    for i in range(1, 40):
        out = f.update(meas(0.3, i * 0.04), i * 0.04)
    assert near_x(out) == pytest.approx(near_x(meas(0.3, 0)), abs=2.0)
    assert out.lateral_err == pytest.approx(meas(0.3, 0).center_x(CFG.near_row) / W_NEAR
                                            - CFG.cam_x / W_NEAR, abs=0.01)


def test_single_outlier_rejected_then_persistent_jump_relocks():
    f = LaneFilter(CFG, FilterConfig(max_rejects=3))
    for i in range(10):
        f.update(meas(0.0, i * 0.04), i * 0.04)
    base = near_x(f.last)
    out = f.update(meas(1.0, 0.40), 0.40)               # one wild frame
    assert out.fallback_tier == 3
    assert near_x(out) == pytest.approx(base, abs=3.0)
    f.update(meas(1.0, 0.44), 0.44)
    out = f.update(meas(1.0, 0.48), 0.48)               # third in a row: accept
    assert near_x(out) == pytest.approx(near_x(meas(1.0, 0)), abs=1.0)


def test_missing_measurements_hold_and_decay_confidence():
    f = LaneFilter(CFG)
    for i in range(10):
        f.update(meas(0.1, i * 0.04), i * 0.04)
    held = near_x(f.last)
    conf0 = f.last.confidence
    t = 0.36
    for _ in range(25):                                 # 1 s with nothing seen
        t += 0.04
        out = f.update(None, t)
    assert out.fallback_tier == 3
    assert out.confidence < 0.2 * conf0
    assert near_x(out) == pytest.approx(held, abs=3.0)


def test_variable_dt_and_prior():
    f = LaneFilter(CFG)
    f.update(meas(0.0, 0.0), 0.0)
    f.update(meas(0.05, 0.033), 0.033)
    f.update(meas(0.10, 0.221), 0.221)                  # 188 ms gap, as in the real videos
    p = f.prior(0.25)
    assert p is not None
    assert abs(np.polyval(p, CFG.near_row) - near_x(f.last)) < 0.1 * W_NEAR


ONE_EDGE = dict(visible=(False, False, True), tier=1)


def test_single_edge_jump_does_not_relock_after_three_frames():
    """S8b, chicane seed 2: on a tight bend only the outer edge was seen and labelled as the
    other side, a jump of ~2 lane widths; three such frames re-locked the filter onto it."""
    f = LaneFilter(CFG, FilterConfig(max_rejects=3, max_rejects_weak=8))
    for i in range(10):
        f.update(meas(0.0, i * 0.04), i * 0.04)
    base = near_x(f.last)
    for i in range(5):
        out = f.update(meas(2.0, 0.40 + i * 0.04, **ONE_EDGE), 0.40 + i * 0.04)
        assert out.fallback_tier == 3 and near_x(out) == pytest.approx(base, abs=3.0)
    out = f.update(meas(0.05, 0.60), 0.60)              # the true line comes back: tracked
    assert out.fallback_tier == 0 and near_x(out) == pytest.approx(near_x(meas(0.05, 0)), abs=0.05 * W_NEAR)


def test_steady_single_edge_still_relocks_a_lost_filter():
    """A delay, not a trap: a filter that is really off (e.g. after a dashed-line gap on the
    real video) re-locks once the single-edge measurement has been steady for max_rejects_weak."""
    f = LaneFilter(CFG, FilterConfig(max_rejects=3, max_rejects_weak=8))
    for i in range(10):
        f.update(meas(0.0, i * 0.04), i * 0.04)
    t = 0.36
    for k in range(8):
        t += 0.04
        out = f.update(meas(1.0, t, **ONE_EDGE), t)
    assert out.fallback_tier == 1 and near_x(out) == pytest.approx(near_x(meas(1.0, 0)), abs=1.0)



def test_rejected_frames_do_not_extrapolate_the_velocity():
    """S8b, s_bend seed 0: during a run of rejected single-edge frames the filter kept
    extrapolating its bend velocity, drifted off the road, and then rejected good frames too."""
    f = LaneFilter(CFG, FilterConfig(max_rejects_weak=8, reject_v_decay=0.5))
    t = 0.0
    for i in range(15):                                  # steady drift: velocity builds up
        t = i * 0.04
        f.update(meas(0.02 * i, t), t)
    x0 = near_x(f.last)
    for k in range(6):
        t += 0.04
        out = f.update(meas(2.0, t, **ONE_EDGE), t)      # rejected
    drift = abs(near_x(out) - x0) / W_NEAR
    assert out.fallback_tier == 3 and drift < 0.05, drift


def test_default_relocks_on_a_steady_single_edge_within_three_frames():
    """S8d: with the single-edge centre now on the ground normal, a filter pulled off by a
    short mislabel must come back on the next three good single-edge frames (default
    config); the S8b 8-frame delay let PD drive off the road on bends (video s3 PP)."""
    f = LaneFilter(CFG, FilterConfig())
    for i in range(10):
        f.update(meas(0.0, i * 0.04), i * 0.04)
    t = 0.36
    for k in range(3):
        t += 0.04
        out = f.update(meas(0.8, t, **ONE_EDGE), t)
    assert out.fallback_tier == 1 and near_x(out) == pytest.approx(near_x(meas(0.8, 0)), abs=1.0)
