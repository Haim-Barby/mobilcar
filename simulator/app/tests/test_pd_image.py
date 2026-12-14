"""PDImageController: symmetry, bounds, forward-only speed, governors."""
import numpy as np
import pytest

from app.control.pd_image import PDImageConfig, PDImageController
from app.vision.lane_state import LaneState

CAM_X, NEAR, FAR, VP_Y, W_NEAR = 320.0, 335.0, 245.0, 179.3, 385.0


def state(offset: float = 0.0, bend: float = 0.0, conf: float = 0.9, kappa=(0.0, 0.0, 0.0)) -> LaneState:
    """Centre `offset` lane widths right of the camera at the near row, plus `bend` px of
    quadratic drift by the far row (positive = road bends right)."""
    a = bend / (FAR - NEAR) ** 2
    # x(y) = cam + offset*w + a*(y-NEAR)^2, expanded to np.polyval order
    c0 = CAM_X + offset * W_NEAR
    poly = np.array([a, -2 * a * NEAR, a * NEAR ** 2 + c0])
    return LaneState(t=0.0, center_poly=poly, left_poly=None, right_poly=None, lane_width=W_NEAR,
                     lateral_err=offset, heading_err=0.0, curvature_ahead=np.array(kappa, float),
                     visible=(True, True, True), fallback_tier=0, confidence=conf)


def ctrl(**kw) -> PDImageController:
    return PDImageController(PDImageConfig(**kw), near_row=NEAR, far_row=FAR, vp_y=VP_Y, cam_x=CAM_X)


def test_centred_straight_drives_straight():
    cmd = ctrl().step(state(), 0.0)
    assert cmd.wheel == pytest.approx(50.0)
    assert cmd.speed == pytest.approx(PDImageConfig().v_max)


@pytest.mark.parametrize("offset,bend", [(0.2, 0.0), (0.0, 40.0), (0.3, -25.0), (1.5, 90.0)])
def test_mirror_symmetry(offset, bend):
    right = ctrl().step(state(offset, bend), 0.0)
    left = ctrl().step(state(-offset, -bend), 0.0)
    assert right.wheel - 50 == pytest.approx(50 - left.wheel)
    assert right.speed == pytest.approx(left.speed)


def test_steers_towards_centre():
    assert ctrl().step(state(0.3), 0.0).wheel > 50     # centre to the right -> steer right
    assert ctrl().step(state(-0.3), 0.0).wheel < 50
    assert ctrl().step(state(0.0, 60.0), 0.0).wheel > 50  # bend right ahead -> feedforward right


@pytest.mark.parametrize("offset", [-50.0, -3.0, 3.0, 50.0])
def test_bounds(offset):
    c = ctrl()
    for t, k in enumerate((0.0, 10.0, -10.0)):
        cmd = c.step(state(offset, 500 * np.sign(offset), kappa=(k, k, k)), t * 0.04)
        assert 0.0 <= cmd.wheel <= 100.0
        assert 0.0 <= cmd.speed <= 100.0


def test_max_deflection_respected():
    cmd = ctrl(max_wheel_deflection=30.0).step(state(5.0), 0.0)
    assert cmd.wheel == pytest.approx(80.0)


def test_no_state_stops_straight():
    cmd = ctrl().step(None, 0.0)
    assert (cmd.wheel, cmd.speed) == (50.0, 0.0)


def test_speed_never_negative_with_extreme_slowdown():
    cmd = ctrl(v_min=0.0, k_curv=1e6).step(state(kappa=(5, 5, 5)), 0.0)
    assert cmd.speed >= 0.0


def test_curvature_and_error_slow_down():
    base = ctrl().step(state(), 0.0).speed
    assert ctrl().step(state(kappa=(0.5, 0.5, 0.5)), 0.0).speed < base
    assert ctrl().step(state(0.5), 0.0).speed < base


def test_confidence_governor():
    cfg = PDImageConfig()
    assert ctrl().step(state(conf=cfg.conf_stop), 0.0).speed == 0.0
    mid = ctrl().step(state(conf=(cfg.conf_stop + cfg.conf_full) / 2), 0.0).speed
    full = ctrl().step(state(conf=1.0), 0.0).speed
    assert 0.0 < mid < full


def test_derivative_opposes_approach():
    """Error shrinking towards 0 -> the D term reduces the command (damping)."""
    c, p = ctrl(kd=0.2), ctrl(kd=0.0)
    for i, e in enumerate((0.5, 0.4, 0.3)):
        wd = c.step(state(e), i * 0.04).wheel
        wp = p.step(state(e), i * 0.04).wheel
    assert wd < wp


def test_from_yaml(tmp_path):
    f = tmp_path / "pd.yaml"
    f.write_text("kp: 0.7\nv_max: 45\n", encoding="utf-8")
    cfg = PDImageConfig.from_yaml(f)
    assert (cfg.kp, cfg.v_max) == (0.7, 45.0)
    f.write_text("nope: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        PDImageConfig.from_yaml(f)


# ---- S13s: speed floor while the lane is held at low confidence ----
def test_hold_floor_off_by_default_keeps_the_governor():
    c = ctrl(v_min=22.0, v_max=30.0)
    c.step(state(conf=0.9), 0.0)
    assert c.step(state(conf=0.15), 0.5).speed < 10.0          # the S-hairpin stall: governor cut


def test_hold_floor_keeps_the_car_moving_then_times_out():
    c = ctrl(v_min=22.0, v_max=30.0, hold_v_floor=18.0, hold_floor_s=2.0)
    assert c.step(state(conf=0.9), 0.0).speed > 18.0           # trusted: unchanged
    assert c.step(state(conf=0.15), 0.5).speed == pytest.approx(18.0)
    assert c.step(state(conf=0.15), 1.9).speed == pytest.approx(18.0)
    assert c.step(state(conf=0.15), 2.5).speed < 10.0          # > hold_floor_s since the last trusted frame
    assert c.step(state(conf=0.9), 3.0).speed > 18.0           # trust back re-arms it
    assert c.step(state(conf=0.15), 3.5).speed == pytest.approx(18.0)


def test_hold_floor_never_overrides_a_stop():
    c = ctrl(v_min=22.0, v_max=30.0, hold_v_floor=18.0)
    c.step(state(conf=0.9), 0.0)
    assert c.step(state(conf=0.04), 0.3).speed == 0.0          # conf <= conf_stop (lifted car)
    assert c.step(None, 0.4).speed == 0.0                      # no lane estimate
    assert c.step(state(conf=0.15), 0.5).speed < 10.0          # reset: needs a trusted frame first
    assert ctrl(v_min=22.0, v_max=30.0, hold_v_floor=18.0).step(state(conf=0.15), 0.0).speed < 10.0   # never trusted


def test_hold_floor_is_capped_by_the_curve_speed():
    c = ctrl(v_min=5.0, v_max=8.0, hold_v_floor=18.0)
    c.step(state(conf=0.9), 0.0)
    assert c.step(state(conf=0.15), 0.5).speed <= 8.0


# ---- S14q: throttle floor at full lock (the scrub stall in the S U, drive 224945) ----
def test_lock_floor_off_by_default():
    assert ctrl(v_min=22.0, v_max=30.0).step(state(offset=3.0, conf=0.15), 0.0).speed < 10.0


def test_lock_floor_applies_at_full_lock_only():
    kw = dict(v_min=22.0, v_max=30.0, lock_v_floor=28.0, lock_knee=0.8)
    lock = ctrl(**kw).step(state(offset=3.0, conf=0.15), 0.0)     # wheel saturated, governor cut
    assert lock.wheel == pytest.approx(100.0) and lock.speed == pytest.approx(28.0)
    plain = ctrl(v_min=22.0, v_max=30.0).step(state(offset=0.3, conf=0.9), 0.0)
    small = ctrl(**kw).step(state(offset=0.3, conf=0.9), 0.0)      # well below the knee: unchanged
    assert abs(small.wheel - 50.0) < 0.8 * 50.0 and small.speed == pytest.approx(plain.speed)


def test_lock_floor_never_moves_a_stopped_car():
    c = ctrl(v_min=22.0, v_max=30.0, lock_v_floor=28.0)
    assert c.step(state(offset=3.0, conf=0.04), 0.0).speed == 0.0   # conf <= conf_stop
    assert c.step(None, 0.1).speed == 0.0


# ---- S14q: inside hold (no outward pull while the car is on the inside of the bend ahead) ----
def _u(c, s):
    return c.step(s, 0.0).u


def test_inside_hold_off_by_default():
    s = state(offset=0.5, bend=-0.6 * W_NEAR * (FAR - VP_Y) / (NEAR - VP_Y))
    assert _u(ctrl(kd=0.0), s) == pytest.approx(_u(ctrl(kd=0.0, inside_hold=0.0), s))


def test_inside_hold_drops_the_near_pull_on_the_inside():
    # centre 0.5 lane widths right at the near row, the road bends left ahead (e_far < 0)
    s = state(offset=0.5, bend=-1.2 * W_NEAR)
    plain, held = ctrl(kd=0.0), ctrl(kd=0.0, inside_hold=1.0)
    e_far = plain.step(s, 0.0).e_far
    assert e_far < 0.0
    assert held.step(s, 0.0).u == pytest.approx(plain.cfg.kf * e_far)        # kp * e dropped
    assert held.step(s, 0.1).u < plain.step(s, 0.1).u                         # turns into the bend sooner


def test_inside_hold_keeps_the_pull_near_the_edge_and_outside():
    edge = state(offset=0.95, bend=-1.2 * W_NEAR)                             # |e| >= inside_e_max
    assert _u(ctrl(kd=0.0, inside_hold=1.0), edge) == pytest.approx(_u(ctrl(kd=0.0), edge))
    outside = state(offset=0.5, bend=0.6 * W_NEAR)                            # bend right, centre right: same side
    assert _u(ctrl(kd=0.0, inside_hold=1.0), outside) == pytest.approx(_u(ctrl(kd=0.0), outside))


def test_inward_cap_pulls_out_past_the_cap_only_on_the_inside():
    # S14k: inside the left bend ahead, past inside_cap the outward pull k_inside * (|e| - cap) is added
    s = state(offset=0.5, bend=-1.2 * W_NEAR)
    held = ctrl(kd=0.0, inside_hold=1.0)
    capped = ctrl(kd=0.0, inside_hold=1.0, inside_cap=0.2, k_inside=2.0)
    c0, c1 = held.step(s, 0.0), capped.step(s, 0.0)
    assert c1.u == pytest.approx(c0.u + 2.0 * (c1.e_near - 0.2))
    within = state(offset=0.1, bend=-1.2 * W_NEAR)                            # |e| < cap: unchanged
    assert _u(capped, within) == pytest.approx(_u(held, within))
    outside = state(offset=0.5, bend=0.6 * W_NEAR)                            # outside of the bend: unchanged
    assert _u(ctrl(kd=0.0, inside_cap=0.2, k_inside=2.0), outside) == pytest.approx(_u(ctrl(kd=0.0), outside))


def test_inward_cap_gate_and_settle():
    # S14k block 15:29: no cap while the bend ahead is unclear (|e_far| < gate) or right after a hold
    s = state(offset=0.5, bend=-1.2 * W_NEAR)
    kw = dict(kd=0.0, inside_hold=1.0, inside_cap=0.2, k_inside=2.0)
    e_far = abs(ctrl(**kw).step(s, 0.0).e_far)
    assert _u(ctrl(**kw, inside_ef_gate=e_far + 0.1), s) == pytest.approx(_u(ctrl(kd=0.0, inside_hold=1.0), s))
    assert _u(ctrl(**kw, inside_ef_gate=e_far - 0.1), s) == pytest.approx(_u(ctrl(**kw), s))
    c, ref = ctrl(**kw, inside_settle_s=0.2), ctrl(kd=0.0, inside_hold=1.0)
    c.step(state(offset=0.5, bend=-1.2 * W_NEAR, conf=0.2), 0.0)            # a held frame
    assert c.step(s, 0.1).u == pytest.approx(ref.step(s, 0.1).u)             # 0.1 s after: no cap yet
    assert c.step(s, 0.25).u > ref.step(s, 0.25).u                           # settled: the outward pull is back


def test_lock_floor_off_while_holding_with_lock_trusted():
    kw = dict(v_min=16.0, v_max=30.0, lock_v_floor=28.0, lock_knee=0.4, hold_v_floor=16.0, conf_full=0.5)
    held = state(offset=-1.5, bend=-2.0 * W_NEAR, conf=0.2)                 # full left lock, untrusted
    plain, gated = ctrl(**kw), ctrl(**kw, lock_trusted=1.0)
    for c in (plain, gated):
        c.step(state(), 0.0)                                                   # trusted before the hold
    a, b = plain.step(held, 0.1), gated.step(held, 0.1)
    assert a.wheel == b.wheel == pytest.approx(0.0)
    assert a.speed == pytest.approx(28.0) and b.speed < 28.0
    trusted = state(offset=-1.5, bend=-2.0 * W_NEAR, conf=0.9)
    assert ctrl(**kw, lock_trusted=1.0).step(trusted, 0.0).speed == pytest.approx(28.0)


def test_inward_cap_share_never_steers_away_from_the_bend():
    s = state(offset=0.6, bend=-0.75 * W_NEAR)                               # well inside, mild bend ahead
    kw = dict(kd=0.0, kp=0.0, inside_hold=1.0, inside_cap=0.03, k_inside=3.0)
    assert _u(ctrl(**kw), s) > 0.0                                           # unclipped: steers right, away
    u = _u(ctrl(**kw, inside_max_share=0.8), s)
    far = _u(ctrl(kd=0.0, kp=0.0, inside_hold=1.0), s)                        # kf * e_far alone (< 0)
    assert far < u < 0.0 and u == pytest.approx(0.2 * far)


def test_look_row_off_by_default_and_reads_farther_when_set():
    """S14u: look_row = 0 keeps the detector's far_row; a smaller row reads e_far farther ahead (a right
    bend reads larger there), and only the controller's read row changes."""
    from app.vision.lane_detector import DetectorConfig
    dc = DetectorConfig()
    assert PDImageController.for_detector(dc, PDImageConfig()).far_row == dc.far_row
    near = PDImageController.for_detector(dc, PDImageConfig(kf=0.3))
    far = PDImageController.for_detector(dc, PDImageConfig(kf=0.3, look_row=225.0))
    assert far.far_row == 225.0 and dc.far_row == 245.0
    s = state(bend=30.0)
    assert far.step(s, 0.0).e_far > near.step(s, 0.0).e_far > 0.0
