"""Pure Pursuit controller and the PP/PD selector (stage 3b, S7)."""
from dataclasses import replace

import numpy as np
import pytest

from app.control.pd_image import PDImageConfig, PDImageController
from app.control.pure_pursuit import PurePursuit, PurePursuitConfig
from app.control.selector import ControllerSelector, SelectorConfig
from app.vision.bev import Sanity
from app.vision.lane_state import LaneState


def bev_state(poly=(0.0, 0.0, 0.0), conf=1.0, kappa=(0.0, 0.0, 0.0), space="bev") -> LaneState:
    p = np.asarray(poly, float)
    return LaneState(t=0.0, center_poly=p, left_poly=None, right_poly=None, lane_width=1.0,
                     lateral_err=float(np.polyval(p, 0.45)), heading_err=0.0,
                     curvature_ahead=np.asarray(kappa, float), visible=(True, True, True),
                     fallback_tier=0, confidence=conf, space=space)


def test_no_state_stops():
    c = PurePursuit().step(None, 0.0)
    assert (c.wheel, c.speed) == (50.0, 0.0)


def test_rejects_image_state():
    with pytest.raises(ValueError):
        PurePursuit().step(bev_state(space="image"), 0.0)


def test_straight_ahead():
    c = PurePursuit().step(bev_state(), 0.0)
    assert c.wheel == pytest.approx(50.0)
    assert c.speed > 0.0


@pytest.mark.parametrize("poly", [(0.0, 0.0, 0.3), (0.0, 0.2, 0.1), (0.15, 0.1, -0.2)])
def test_symmetric(poly):
    a = PurePursuit().step(bev_state(poly), 0.0)
    b = PurePursuit().step(bev_state(-np.asarray(poly)), 0.0)
    assert a.wheel - 50.0 == pytest.approx(50.0 - b.wheel)
    assert a.speed == pytest.approx(b.speed)


def test_centre_to_the_right_steers_right():
    assert PurePursuit().step(bev_state((0.0, 0.0, 0.3)), 0.0).wheel > 50.0
    assert PurePursuit().step(bev_state((0.3, 0.0, 0.0)), 0.0).wheel > 50.0   # bends right ahead


@pytest.mark.parametrize("off", [-20.0, -2.0, 2.0, 20.0])
def test_bounds(off):
    cfg = PurePursuitConfig(max_wheel_deflection=40.0)
    c = PurePursuit(cfg).step(bev_state((0.0, 0.0, off), kappa=(5.0, -5.0, 5.0)), 0.0)
    assert 10.0 <= c.wheel <= 90.0
    assert 0.0 <= c.speed <= 100.0


def test_curvature_and_error_slow_down():
    pp = PurePursuit()
    v0 = pp.step(bev_state(), 0.0).speed
    v_curve = PurePursuit().step(bev_state(kappa=(0.0, 0.5, 1.0)), 0.0).speed
    v_err = PurePursuit().step(bev_state((0.0, 0.0, 0.8)), 0.0).speed
    assert v_curve < v0 and v_err < v0


def test_near_bend_is_slower_than_far_bend():
    """Coast-down: the same curvature closer to the car allows less speed now."""
    near = PurePursuit().step(bev_state(kappa=(1.0, 0.0, 0.0)), 0.0).speed
    far = PurePursuit().step(bev_state(kappa=(0.0, 0.0, 1.0)), 0.0).speed
    assert near < far


def test_confidence_governor():
    assert PurePursuit().step(bev_state(conf=0.0), 0.0).speed == 0.0
    full = PurePursuit().step(bev_state(conf=1.0), 0.0).speed
    half = PurePursuit().step(bev_state(conf=0.275), 0.0).speed
    assert 0.0 < half < full


def test_speed_curve_inverse():
    pp = PurePursuit()
    for pct in (25.0, 40.0, 60.0, 100.0):
        assert pp.pct_of(pp.speed_of(pct)) == pytest.approx(pct)
    assert pp.speed_of(10.0) == 0.0 and pp.pct_of(0.0) == 0.0


def test_longer_lookahead_at_speed():
    pp = PurePursuit()
    s = bev_state((0.2, 0.0, 0.0))
    assert pp.goal(s, 6.0)[2] > pp.goal(s, 0.0)[2]


def test_latency_compensation():
    cfg = PurePursuitConfig(latency_s=0.1)
    s = bev_state((0.0, 0.0, 0.3))
    pp, ref = PurePursuit(cfg), PurePursuit(PurePursuitConfig(latency_s=0.0))
    a, b = pp.step(s, 0.0), ref.step(s, 0.0)
    assert a.wheel == pytest.approx(b.wheel)        # first step: speed estimate 0, no prediction
    # the right turn just commanded will have moved the car towards the centre on the right
    # by the time the next command lands, so less steering is needed
    a, b = pp.step(s, 0.0), ref.step(s, 0.0)
    assert a.wheel < b.wheel
    # straight and centred, no turn in progress: nothing to compensate
    s0 = bev_state()
    pp = PurePursuit(cfg)
    pp.step(s0, 0.0)
    assert pp.step(s0, 0.0).wheel == pytest.approx(50.0)


def test_config_from_yaml(tmp_path):
    f = tmp_path / "pp.yaml"
    f.write_text("L0: 2.0\nspeed_curve: [[10, 0], [100, 5]]\n", encoding="utf-8")
    cfg = PurePursuitConfig.from_yaml(f)
    assert cfg.L0 == 2.0 and cfg.speed_curve == ((10.0, 0.0), (100.0, 5.0))
    f.write_text("nope: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        PurePursuitConfig.from_yaml(f)


# ---------- selector ----------
def image_state() -> LaneState:
    return replace(bev_state(), center_poly=np.array([0.0, 0.0, 320.0]), lane_width=150.0,
                   lateral_err=0.0, space="image")


def selector(mode="pp"):
    return ControllerSelector(PDImageController(), PurePursuit(), SelectorConfig(mode=mode))


def test_selector_pd_mode_never_uses_pp():
    sel = selector("pd")
    r = sel.step(image_state(), bev_state(), Sanity(True), 0.0)
    assert r.active == "pd"


def test_selector_falls_back_and_recovers():
    sel = selector()
    ok, bad, none = Sanity(True), Sanity(False), Sanity(None)
    assert sel.step(image_state(), bev_state(), ok, 0.0).active == "pp"
    for i in range(20):
        sel.step(image_state(), bev_state(), none, 0.0)    # untestable: no change
    assert sel.trust == pytest.approx(1.0)
    seq = [sel.step(image_state(), bev_state(), bad, 0.0).active for _ in range(6)]
    assert seq[0] == "pp" and seq[-1] == "pd"
    assert sel.trust < sel.cfg.trust_off
    seq = [sel.step(image_state(), bev_state(), ok, 1.0).active for _ in range(10)]   # after the PD dwell
    assert seq[0] == "pd" and seq[-1] == "pp"


def test_selector_fallback_is_immediate_but_return_waits_for_dwell():
    sel = selector()
    ok, bad = Sanity(True), Sanity(False)
    t, t_fb = 0.0, None
    for _ in range(6):                                   # falls back as soon as trust drops
        r = sel.step(image_state(), bev_state(), bad, t)
        if r.active == "pd" and t_fb is None:
            t_fb = t
        t += 0.04
    assert r.active == "pd" and t_fb is not None
    actives = []
    while t < t_fb + 1.0:
        actives.append((t, sel.step(image_state(), bev_state(), ok, t).active))
        t += 0.04
    first_pp = next(tt for tt, a in actives if a == "pp")
    assert first_pp - t_fb >= sel.cfg.min_pd_s - 1e-9     # trust recovers in ~2 frames; the dwell holds PD


def test_selector_crossfades_the_wheel_after_a_switch():
    sel = selector()
    ok, bad = Sanity(True), Sanity(False)
    w_pp = sel.step(image_state(), bev_state(), ok, 0.0).cmd.wheel
    left = replace(image_state(), center_poly=np.array([0.0, 0.0, 100.0]), lateral_err=-1.5)   # PD wants hard left
    w_pd_hard = PDImageController().step(left, 0.04).wheel
    ws, t = [], 0.04
    for _ in range(8):
        r = sel.step(left, bev_state(), bad, t)
        ws.append((r.active, r.cmd.wheel, t))
        t += 0.04
    i = next(k for k, (a, _, _) in enumerate(ws) if a == "pd")
    assert abs(ws[i][1] - w_pp) < abs(w_pd_hard - w_pp)                 # no jump on the switch frame
    assert ws[-1][1] == pytest.approx(sel.pd.step(left, t).wheel, abs=1.0)   # blend done after blend_s


def test_selector_without_bev_uses_pd():
    r = selector().step(image_state(), None, Sanity(None), 0.0)
    assert r.active == "pd"


def test_selector_needs_pp_for_pp_mode():
    with pytest.raises(ValueError):
        ControllerSelector(PDImageController(), None, SelectorConfig(mode="pp"))
    with pytest.raises(ValueError):
        ControllerSelector(PDImageController(), None, SelectorConfig(mode="mpc"))


# --- S9 fixes ---------------------------------------------------------------------------------

@pytest.mark.parametrize("dz", [0.0, 3.0, 8.0])
@pytest.mark.parametrize("dw", [-30.0, -5.0, -1.0, 1.0, 5.0, 30.0])
def test_deadzone_compensation_inverts_the_actuator(dz, dw):
    """The sim's actuator (vehicle.steer_rad) turns the compensated command into what was asked."""
    from app.control.pd_image import compensate_deadzone
    from app.sim.vehicle import CarParams
    car = replace(CarParams.from_yaml(), steer_deadzone=dz, steer_bias_deg=0.0)
    want = np.radians(dw / 50.0 * car.max_steer_deg)
    assert car.steer_rad(50.0 + compensate_deadzone(dw, dz)) == pytest.approx(want, abs=1e-9)


def test_deadzone_compensation_is_continuous_at_zero():
    from app.control.pd_image import compensate_deadzone
    assert compensate_deadzone(0.0, 3.0) == 0.0
    assert abs(compensate_deadzone(0.01, 3.0)) < 0.1      # ramps in: no +-dz chatter on straights
    assert compensate_deadzone(-0.01, 3.0) == -compensate_deadzone(0.01, 3.0)


def test_small_commands_are_not_zeroed():
    """Pre-S9 PP zeroed |dw| < deadzone, which added to the actuator's own deadzone."""
    c = PurePursuit(PurePursuitConfig(steer_deadzone=3.0, latency_s=0.0)).step(bev_state((0.0, 0.0, 0.02)), 0.0)
    assert c.wheel > 53.0


def test_track_error_is_zero_on_the_arc():
    """Car on the centre line of a bend: the near-row offset is ~kappa D^2 / 2, track_err ~0,
    so the k_err slow-down does not brake on every bend (S9 fix 4)."""
    pp = PurePursuit()
    D0 = pp.cfg.cam_forward
    k = 0.4                                     # 1 / lane widths, X(z) of an arc tangent at the rear axle
    p = np.array([k / 2, k * D0, k * D0 * D0 / 2])
    s = replace(bev_state(p), lateral_err=float(np.polyval(p, pp.z_samples[0])))
    assert abs(s.lateral_err) > 0.3
    assert abs(pp.track_err(s)) < 0.02
    off = replace(s, center_poly=p + np.array([0, 0, 0.3]))
    assert pp.track_err(off) == pytest.approx(0.3, abs=0.02)
    v_bend = PurePursuit().step(s, 0.0).speed
    v_old = PurePursuit(PurePursuitConfig(err_axle=0.0)).step(s, 0.0).speed
    assert v_bend > v_old


def test_tuned_yaml_sections(tmp_path):
    from app.control.pd_image import PDImageConfig
    f = tmp_path / "tuned.yaml"
    f.write_text("pd:\n  kp: 0.9\npp:\n  L0: 2.2\n", encoding="utf-8")
    assert PDImageConfig.from_yaml(f).kp == 0.9
    assert PurePursuitConfig.from_yaml(f).L0 == 2.2
    f.write_text("pp:\n  L0: 2.2\n", encoding="utf-8")
    assert PDImageConfig.from_yaml(f) == PDImageConfig()


def test_real_guard_replay_and_limits():
    """The real-video guard replays a controller over cached states; more saturation or big
    wheel steps than the default config (+ margin) fails."""
    from app.training.real_guard import GuardResult, passes, replay
    rows = []
    for i in range(40):
        e = 0.2 if (i // 10) % 2 == 0 else -0.2
        s = replace(bev_state((0.0, 0.0, e)), space="image", t=i * 0.04,
                    center_poly=np.array([0.0, 0.0, 320.0 + 100.0 * e]), lane_width=100.0, lateral_err=e)
        rows.append((i * 0.04, s, None, None))
    soft = replay(rows, "pd")
    hard = replay(rows, "pd", PDImageConfig(kp=10.0, kf=0.0))
    assert soft.sat == 0 and hard.sat > 0 and hard.big_steps >= 3
    assert passes(soft, soft) and not passes(hard, soft)
    assert passes(replace(soft, sat=soft.sat + 5), soft)
    base = GuardResult(712, 112, 34, 12, 100.0, 11.3, 32.0)
    assert not passes(replace(base, sat=290, big_steps=23), base)


# ---------- S9b: re-lock ramp, selector / sanity config sections ----------
def _held(s: LaneState) -> LaneState:
    return replace(s, fallback_tier=3)


@pytest.mark.parametrize("mode", ["pd", "pp"])
def test_relock_ramps_the_wheel_after_a_held_run(mode):
    """After held frames the wheel reaches the new command over `relock_frames` frames
    (1/n of the remaining way per frame), not in one step."""
    straight = image_state()
    left = replace(straight, center_poly=np.array([0.0, 0.0, 100.0]), lateral_err=-1.5)
    sel = ControllerSelector(PDImageController(), PurePursuit() if mode == "pp" else None,
                             SelectorConfig(mode=mode, relock_frames=3))
    t = 0.0
    for _ in range(3):
        w0 = sel.step(_held(straight), None, Sanity(None), t).cmd.wheel   # bev None: PD in both modes
        t += 0.04
    target = PDImageController().step(left, t).wheel
    ws = []
    for _ in range(4):
        ws.append(sel.step(left, None, Sanity(None), t).cmd.wheel)
        t += 0.04
    assert ws[0] == pytest.approx(w0 + (target - w0) / 3, abs=2.0)
    assert abs(ws[0] - w0) < 0.5 * abs(target - w0)
    assert ws[2] == pytest.approx(target, abs=2.0) and ws[3] == pytest.approx(target, abs=2.0)


def test_no_ramp_without_held_run_or_when_off():
    left = replace(image_state(), center_poly=np.array([0.0, 0.0, 100.0]), lateral_err=-1.5)
    target = PDImageController().step(left, 0.0).wheel
    sel = ControllerSelector(PDImageController(), None, SelectorConfig(relock_frames=3))
    sel.step(image_state(), None, None, 0.0)
    assert sel.step(left, None, None, 0.04).cmd.wheel == pytest.approx(target, abs=2.0)   # not after held
    sel = ControllerSelector(PDImageController(), None, SelectorConfig(relock_frames=0))
    sel.step(_held(image_state()), None, None, 0.0)
    assert sel.step(left, None, None, 0.04).cmd.wheel == pytest.approx(target, abs=2.0)   # ramp off


def test_selector_and_sanity_yaml_sections(tmp_path):
    from app.vision.bev import SanityConfig
    f = tmp_path / "tuned.yaml"
    f.write_text("pd:\n  kp: 0.9\nselector:\n  trust_alpha: 0.1\n  relock_frames: 3\n"
                 "sanity:\n  bend_angle_gain: 0.5\n", encoding="utf-8")
    sc = SelectorConfig.from_yaml(f, "pp")
    assert sc.mode == "pp" and sc.trust_alpha == 0.1 and sc.relock_frames == 3 and isinstance(sc.relock_frames, int)
    assert SanityConfig.from_yaml(f).bend_angle_gain == 0.5
    f.write_text("pd:\n  kp: 0.9\n", encoding="utf-8")
    assert SelectorConfig.from_yaml(f) == SelectorConfig() and SanityConfig.from_yaml(f) == SanityConfig()
    f.write_text("selector:\n  mode: pp\n", encoding="utf-8")
    with pytest.raises(ValueError):
        SelectorConfig.from_yaml(f)                      # the mode is the run's choice, not the file's


def test_sanity_limits_grow_with_curvature():
    from app.vision.bev import SanityConfig
    s = Sanity(True, angle=0.25, width_change=0.1, width_err=0.05, kappa=0.4)
    assert SanityConfig().judge(s) is False                              # S8b fixed limit 0.15
    assert SanityConfig(bend_angle_gain=0.5).judge(s) is True            # 0.15 + 0.5 * 0.4 = 0.35
    assert SanityConfig(bend_angle_gain=0.5).judge(replace(s, kappa=0.0)) is False   # straight: unchanged
    assert SanityConfig(bend_angle_gain=0.5).judge(replace(s, width_err=0.5)) is False   # width_err not loosened
    assert SanityConfig().judge(Sanity(None)) is None
