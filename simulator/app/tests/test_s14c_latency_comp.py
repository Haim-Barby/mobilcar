"""S14c: command-history latency compensation (app/control/latency_comp.py, PD / PP `lat_comp`)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from app.control.latency_comp import CommandHistory, PredictModel, to_predicted
from app.control.pd_image import PDImageConfig, PDImageController
from app.control.pure_pursuit import PurePursuit, PurePursuitConfig
from app.control.selector import ControllerSelector, SelectorConfig
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
from app.tools.bend_check import _predict
from app.vision.lane_detector import DetectorConfig
from app.vision.lane_state import LaneState

REAL = CarParams.from_yaml(car_yaml_path("real"))
DET = DetectorConfig.from_yaml()
MODEL = PredictModel.from_car(REAL, DET)


def _state(x_near=320.0, slope=0.0, width=223.0, t=0.0):
    """Image-space state with a straight centre line through (x_near, near_row)."""
    p = np.array([0.0, slope, x_near - slope * DET.near_row])
    return LaneState(t, p, None, None, width, (x_near - DET.cam_x) / width, 0.0, np.zeros(3),
                     (True, True, True), 0, 1.0)


def test_model_from_car_is_the_nominal_real_car():
    assert MODEL.latency_s == pytest.approx(0.18) and MODEL.wheelbase_m == pytest.approx(0.044)
    assert MODEL.max_steer_deg == pytest.approx(18.7) and MODEL.vp_y == pytest.approx(192.0)
    assert MODEL.lane_w_m == pytest.approx(0.05)


def test_empty_history_predicts_no_motion():
    h = CommandHistory(MODEL)
    p = h.predict(1.0)
    assert (p.x, p.y, p.theta, p.v) == (0.0, 0.0, 0.0, 0.0)


def test_straight_steady_command_moves_v_times_latency():
    h = CommandHistory(MODEL)
    for i in range(100):
        h.push(i * 0.04, 50.0, 58.0)
        p = h.predict(i * 0.04 + 0.04)
    assert p.x == pytest.approx(0.37 * 0.18, rel=0.02)
    assert p.y == pytest.approx(0.0, abs=1e-9) and p.theta == pytest.approx(0.0, abs=1e-9)


def test_right_steer_turns_right_on_the_bicycle_arc():
    h = CommandHistory(MODEL)
    for i in range(100):
        h.push(i * 0.04, 100.0, 25.0)
        p = h.predict(i * 0.04 + 0.04)
    yaw = 0.16 * math.tan(math.radians(18.7)) / 0.044 * 0.18
    assert p.theta == pytest.approx(yaw, rel=0.02) and p.y > 0


def test_replay_matches_the_oracle_prediction_on_the_true_vehicle():
    """Same model, same car: the history's replay equals bend_check's in-flight prediction, up to the
    sim's 10 ms grid (Vehicle.step applies a command landing inside a substep at its start)."""
    car = replace(REAL, steer_bias_deg=0.0)
    veh, h = Vehicle(car), CommandHistory(PredictModel.from_car(car, DET))
    rng = np.random.default_rng(3)
    t = 0.0
    for k in range(60):
        pred = h.predict(t)
        ox, oy, opsi = _predict(veh)
        if k > 10:
            c, s = math.cos(veh.psi), math.sin(veh.psi)
            dx, dy = ox - veh.x, oy - veh.y
            assert pred.x == pytest.approx(dx * c + dy * s, abs=2e-3)   # ~10 ms at 0.3 m/s = 3 mm
            assert pred.y == pytest.approx(dx * s - dy * c, abs=1e-3)     # right
            assert pred.theta == pytest.approx(veh.psi - opsi, abs=0.02)  # turned right; ~10 ms of yaw rate
        if k % 4 == 0:                            # hold each command 4 frames (the 10 ms grid matters less)
            w, sp = float(rng.uniform(25, 75)), float(rng.uniform(25, 70))
        veh.command(t, w, sp)
        h.push(t, w, sp)
        t += 0.04
        while veh.t < t - 1e-9:
            veh.step(min(0.01, t - veh.t))


def test_to_predicted_moves_and_rotates():
    X, Z = to_predicted(np.array([0.0]), np.array([2.0]), 0.0, 1.0, 0.0)
    assert (X[0], Z[0]) == pytest.approx((0.0, 1.0))
    X, Z = to_predicted(np.array([0.0]), np.array([1.0]), 0.0, 0.0, 0.1)   # turned right
    assert X[0] < 0                                                         # straight ahead is now left


def _pd(lat_comp=1.0):
    pd = PDImageController.for_detector(DET, PDImageConfig(lat_comp=lat_comp))
    pd.history = CommandHistory(MODEL)
    return pd


def test_pd_at_rest_equals_uncompensated():
    a, b = _pd(1.0), _pd(0.0)
    for i in range(5):
        s = _state(360.0, -0.3, t=i * 0.04)
        ca, cb = a.step(s, s.t), b.step(s, s.t)
        assert ca.wheel == pytest.approx(cb.wheel) and ca.speed == pytest.approx(cb.speed)


def test_pd_straight_centred_lane_stays_centred_when_moving():
    pd = _pd()
    for i in range(30):
        pd.history.push(i * 0.04, 50.0, 58.0)
    s = _state(320.0, 0.0, t=30 * 0.04)
    e, ef = pd.predicted_errors(s, s.t, 0.0, 0.0)
    assert e == pytest.approx(0.0, abs=1e-9) and ef == pytest.approx(0.0, abs=1e-9)


def test_pd_predicted_right_turn_moves_the_line_left():
    pd = _pd()
    for i in range(30):
        pd.history.push(i * 0.04, 90.0, 58.0)     # turning right
    s = _state(320.0, 0.0, t=30 * 0.04)
    e, ef = pd.predicted_errors(s, s.t, 0.0, 0.0)
    assert e < -0.05 and ef < e                   # centre ends up left, more so further ahead


def test_pp_lat_comp_uses_the_history():
    pp = PurePursuit(PurePursuitConfig(lat_comp=1.0, latency_s=0.0))
    pp.history = CommandHistory(MODEL)
    for i in range(30):
        pp.history.push(i * 0.04, 50.0, 58.0)
    bev = LaneState(0.0, np.array([0.0, 0.0, 0.0]), None, None, 1.0, 0.0, 0.0, np.zeros(3),
                    (True, True, True), 0, 1.0, space="bev")
    pp.step(bev, 30 * 0.04)
    _, Z = pp._path(bev, 0.0)
    shift = 0.37 * 0.18 / MODEL.lane_w_m
    assert Z[0] == pytest.approx(pp.cfg.cam_forward - shift, rel=0.03)


def test_selector_pushes_the_sent_command_and_reset_clears_it():
    pd = PDImageController.for_detector(DET, PDImageConfig(lat_comp=1.0))
    sel = ControllerSelector(pd, None, SelectorConfig(mode="pd"))
    h = CommandHistory(MODEL)
    sel.attach_history(h)
    assert pd.history is h
    r = sel.step(_state(360.0), None, None, 0.0)
    assert list(h._q) == [(0.0, r.cmd.wheel, r.cmd.speed)]
    sel.reset()
    assert not h._q


def test_benchmark_comp_run_holds_the_holdout():
    from app.training.benchmark import RunSpec, run_bypass
    cfg = PDImageConfig.from_yaml("app/control/config/tuned_real_comp.yaml")
    assert cfg.lat_comp == 1.0
    r = run_bypass("m_holdout", 100, RunSpec(cfg, duration_s=20.0, car="real"))
    assert r.exits == 0 and r.distance_total_m > 3.0


def test_pipeline_attaches_the_history_only_with_lat_comp():
    from app.pipeline import Pipeline
    assert Pipeline().selector.history is None
    pipe = Pipeline(pd_cfg=PDImageConfig(lat_comp=1.0))
    h = pipe.selector.history
    assert h is not None and pipe.controller.history is h
    assert h.m.wheelbase_m == pytest.approx(0.044) and h.m.latency_s == pytest.approx(0.18)


def test_partial_horizon_predicts_a_share_of_the_motion():
    full, part = CommandHistory(MODEL), CommandHistory(MODEL)
    for i in range(100):
        for h in (full, part):
            h.push(i * 0.04, 50.0, 58.0)
        pf, pp_ = full.predict(i * 0.04 + 0.04), part.predict(i * 0.04 + 0.04, 1 / 3)
    assert pp_.x == pytest.approx(pf.x / 3, rel=0.02)
