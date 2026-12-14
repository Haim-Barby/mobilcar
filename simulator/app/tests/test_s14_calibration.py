"""S14: the calibrated real-car sim profile (car_real.yaml, noise_real.yaml, micro tracks)."""
from dataclasses import replace

import numpy as np
import pytest

from app.sim import track_gen
from app.sim.bypass import Bypass
from app.sim.noise_model import REAL_PATH, NoiseModel
from app.sim.referee import Referee
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
from app.tools.bend_check import run as oracle_run

REAL = CarParams.from_yaml(car_yaml_path("real"))


def test_real_car_matches_measurements():
    assert REAL.wheelbase_m == pytest.approx(0.044)
    assert REAL.r_min_m == pytest.approx(0.13, abs=0.002)          # sysid run 2
    assert REAL.latency_s == pytest.approx(0.18)                     # 157.5 ms glass -> loop + 22.5 ms command
    assert REAL.cam_height_m == pytest.approx(0.032) and REAL.cam_vp_y == pytest.approx(192.0)
    rmins = [CarParams.from_yaml(car_yaml_path("real"), rng=np.random.default_rng(s)).r_min_m for s in range(50)]
    assert 0.127 < min(rmins) and max(rmins) < 0.145


def test_tight_bends_are_below_r_min():
    for tid in ("m_tight", "m_uturn"):
        t = track_gen.get_track(tid, REAL.lane_w_m)
        r = 1 / np.abs(t.kappa).max()
        assert r == pytest.approx(track_gen.MICRO_R_TIGHT, abs=0.002)
        assert r < REAL.r_min_m


@pytest.mark.parametrize("tid", track_gen.MICRO_ALL + ("mrand1", "mrand2", "mrand3"))
def test_micro_tracks_wrap_and_start_on_centre(tid):
    """Micro tracks are shorter than the 2.56 m wrap padding: the start pose must project onto the
    centre line (before the fix the padded lookup put the wheels 0.3 m off the road)."""
    t = track_gen.get_track(tid, REAL.lane_w_m)
    assert t.min_self_clearance() > 2 * t.lane_w
    x, y, psi = t.pose_at(0.0)
    veh = Vehicle(REAL, x, y, psi)
    ref = Referee(t, veh)
    lats = t.lateral_many(veh.wheels(), ref.hint)
    assert np.allclose(np.abs(lats[2:]), REAL.track_m / 2, atol=2e-3)    # rear axle (start pose = on the line)
    assert np.all(np.abs(lats[:2]) < t.lane_w / 2)


def test_bypass_uses_measured_camera():
    t = track_gen.get_track("m_oval", REAL.lane_w_m)
    b = Bypass(t, REAL, None, np.random.default_rng(0))
    # S13b: scan rows from proc 205 look ~0.7 m ahead; near rows ~6 cm
    assert 0.6 < b.d_rows.max() < 0.8
    assert 0.04 < b.d_rows.min() < 0.07


def test_live_stream_gap_cycle():
    nm = NoiseModel.load(REAL_PATH)
    g = nm.gap_fn(np.random.default_rng(1))
    gaps = np.array([g() for _ in range(2000)]) * 1e3
    assert 1000 / gaps.mean() == pytest.approx(25.0, abs=0.3)
    long = gaps > 50
    assert long.mean() == pytest.approx(0.2, abs=0.01)
    idx = np.flatnonzero(long)
    assert np.median(np.diff(idx)) == 5       # one long gap every 5 frames


def test_default_gap_sampler_unchanged():
    """Without a cycle, gap_fn draws exactly like sample_gap_s (old runs replay)."""
    nm = NoiseModel.load()
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    g = nm.gap_fn(a)
    assert [g() for _ in range(20)] == [nm.sample_gap_s(b) for _ in range(20)]


def test_oracle_r_min_threshold_on_tight_s_bend():
    """Perfect perception and pose prediction: the nominal car (R_min 0.130) cannot hold the 0.115 m
    S-bend on the centre line, a car with more lock can. The physical limit is in the sim."""
    nominal = oracle_run("m_tight", REAL, 58, 0.0, 15.0)
    more_lock = oracle_run("m_tight", replace(REAL, max_steer_deg=21.0), 58, 0.0, 15.0)
    assert nominal["exits"] > 0 and more_lock["exits"] == 0
