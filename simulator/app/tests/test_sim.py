"""S6: track generator, vehicle model, perception bypass and benchmark."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from app.control.pd_image import PDImageConfig
from app.sim import track_gen
from app.sim.bypass import Bypass, describe_quadratic
from app.sim.noise_model import PATTERNS, NoiseModel, fit
from app.sim.track_gen import Obstacle
from app.sim.vehicle import CarParams, Vehicle
from app.training.benchmark import aggregate, run_benchmark, run_one
from app.vision.lane_detector import DetectorConfig
from app.vision.lane_state import describe_poly

DEBUG_CSV = Path("races/gate2a_sample_fpv/debug.csv")


@pytest.fixture(scope="module")
def det_cfg():
    return DetectorConfig.from_yaml()


# --- tracks ---------------------------------------------------------------------------------

@pytest.mark.parametrize("tid", list(track_gen.ALL) + ["rand7"])
def test_tracks_close_and_do_not_overlap(tid):
    t = track_gen.get_track(tid)
    assert np.hypot(*(t.xy[-1] - t.xy[0])) < 2 * track_gen.DS           # closed loop
    assert abs(t.psi[-1] - t.psi[0] - 2 * np.pi) < 0.05                  # one CCW turn
    assert t.min_self_clearance() > 2 * t.lane_w + 0.2                   # road never overlaps
    assert np.abs(t.kappa).max() <= 1 / 0.75                             # drivable bends


def test_catalogue_has_both_obstacle_kinds():
    kinds = {o.kind for tid in track_gen.ALL for o in track_gen.get_track(tid).obstacles}
    assert kinds == {"occluder", "decoy"}
    assert track_gen.get_track("holdout").holdout


def test_project_sign_and_position():
    t = track_gen.get_track("oval")                # starts along +x, so right = -y
    j, s, lat = t.project(np.array([0.5, -0.1]))
    assert lat == pytest.approx(0.1, abs=1e-3)
    assert s == pytest.approx(0.5, abs=0.01)
    lats = t.lateral_many(np.array([[0.5, 0.2], [0.5, -0.4]]), j)
    np.testing.assert_allclose(lats, [-0.2, 0.4], atol=1e-3)


def test_topdown_render():
    img, (lo, ppm) = track_gen.render_topdown(track_gen.get_track("video"), 50)
    assert img.ndim == 3 and img.shape[0] > 100
    assert (img[..., 2] > 150).any()               # red curbs drawn


# --- vehicle --------------------------------------------------------------------------------

def _car(**kw):
    return CarParams(**{"latency_s": 0.1, "steer_deadzone": 0.0, "steer_bias_deg": 0.0,
                        "steer_rate_dps": 1e6, **kw})


def _drive(v: Vehicle, wheel: float, speed: float, seconds: float):
    v.command(v.t, wheel, speed)
    for _ in range(int(round(seconds / 0.01))):
        v.step(0.01)


def test_latency_and_speed_curve():
    p = _car()
    v = Vehicle(p)
    v.command(0.0, 50, 50)
    for _ in range(9):
        v.step(0.01)
    assert v.v == 0.0                               # 90 ms: still inside the 100 ms latency
    for _ in range(300):
        v.step(0.01)
    assert v.v == pytest.approx(p.speed_mps(50), rel=0.01)
    assert p.speed_mps(10) == 0.0                   # stiction below the curve


def test_turn_radius_and_direction():
    p = _car(max_steer_deg=20.0)
    v = Vehicle(p)
    _drive(v, 100, 40, 3.0)                         # full right
    v0 = (v.x, v.y, v.psi)
    _drive(v, 100, 40, 1.0)
    assert v.psi < v0[2]                            # right = clockwise
    r = v.v / abs((v.psi - v0[2]) / 1.0)
    assert r == pytest.approx(p.wheelbase_m / math.tan(math.radians(20)), rel=0.02)


def test_deadzone_and_coast_down():
    p = _car(steer_deadzone=5.0)
    assert p.steer_rad(54) == 0.0 and p.steer_rad(46) == 0.0
    assert p.steer_rad(100) == pytest.approx(math.radians(p.max_steer_deg))
    v = Vehicle(p, v=2.0)
    _drive(v, 50, 0, 0.5)                            # no throttle -> coast at a_coast
    # before its first command arrives the car is idle (speed 0), so it coasts from t = 0
    assert v.v == pytest.approx(2.0 - p.a_coast * 0.5, abs=0.02)


def test_car_yaml_nominal_and_ranges():
    nom = CarParams.from_yaml()
    s = CarParams.from_yaml(rng=np.random.default_rng(0))
    assert nom.latency_s == 0.10 and nom != s
    assert 0.05 <= s.latency_s <= 0.25


# --- bypass ---------------------------------------------------------------------------------

def _straight_bypass(det_cfg, noise=None, obstacles=()):
    t = track_gen.get_track("oval")
    t.obstacles = tuple(obstacles)
    p = CarParams()
    return t, p, Bypass(t, p, noise, np.random.default_rng(0), det_cfg)


def test_bypass_centred_car_sees_zero_error(det_cfg):
    t, p, bp = _straight_bypass(det_cfg)
    s = bp.observe(Vehicle(p, 0.2, 0.0, 0.0), 0.0)
    assert s.space == "image" and s.fallback_tier == 0 and s.visible == (True, True, True)
    assert s.lateral_err == pytest.approx(0.0, abs=1e-6)
    assert s.lane_width == pytest.approx(det_cfg.k_width * (det_cfg.near_row - det_cfg.vp_y))
    assert s.left_poly is not None and s.right_poly is not None


def test_bypass_sign_convention(det_cfg):
    """Car 0.1 m left of the centre line -> the centre is to the right -> + error."""
    t, p, bp = _straight_bypass(det_cfg)
    s = bp.observe(Vehicle(p, 0.2, 0.1, 0.0), 0.0)
    assert s.lateral_err == pytest.approx(0.1 / t.lane_w, rel=1e-3)
    # the left edge is then at -0.25 m: one lane left of the centre in image px
    w = s.lane_width
    assert np.polyval(s.left_poly, det_cfg.near_row) == pytest.approx(
        det_cfg.cam_x + w * (0.1 - t.lane_w) / t.lane_w, abs=0.5)


def test_bypass_bend_ahead_shows_in_curvature(det_cfg):
    t = track_gen.get_track("oval")
    p = CarParams()
    bp = Bypass(t, p, None, np.random.default_rng(0), det_cfg)
    # rear axle at the start of the first left arc minus the camera offset
    x, y, psi = t.pose_at(3.0 - p.cam_forward_m)
    s = bp.observe(Vehicle(p, x, y, psi), 0.0)
    assert s.curvature_ahead[-1] < 0 or s.heading_err < 0 or s.center_x(det_cfg.far_row) < det_cfg.cam_x


def test_describe_quadratic_matches_lane_state(det_cfg):
    c = det_cfg
    poly = np.array([3e-4, -0.2, 340.0])
    w = c.k_width * (c.near_row - c.vp_y) * 1.07
    a = describe_quadratic(poly, c.near_row, c.mid_row, c.far_row, c.cam_x, w, c.k_width * 1.07, c.vp_y)
    b = describe_poly(poly, c.near_row, c.mid_row, c.far_row, c.cam_x, w,
                      lambda y: c.k_width * 1.07 * (y - c.vp_y))
    assert a[0] == pytest.approx(b[0]) and a[1] == pytest.approx(b[1])
    np.testing.assert_allclose(a[2], b[2], rtol=1e-9)


def test_occluder_hides_centre_and_decoy_pulls(det_cfg):
    t, p, bp = _straight_bypass(det_cfg, obstacles=[Obstacle(0.0, 0.0, 2.5, 0.2, "occluder")])
    s = bp.observe(Vehicle(p, 0.0, 0.0, 0.0), 0.0)
    assert s.visible == (True, False, True) and s.fallback_tier == 1
    # a line-coloured patch 0.12 m right of the centre line pulls the centre estimate right
    t, p, bp = _straight_bypass(det_cfg, obstacles=[Obstacle(0.0, 0.12, 2.5, 0.05, "decoy")])
    s = bp.observe(Vehicle(p, 0.0, 0.0, 0.0), 0.0)
    assert s.lateral_err == pytest.approx(0.5 * 0.12 / t.lane_w, abs=1e-3) and s.confidence == 1.0


def test_held_state_when_nothing_visible(det_cfg):
    t, p, bp = _straight_bypass(det_cfg)
    v = Vehicle(p, 0.2, 0.0, 0.0)
    first = bp.observe(v, 0.0)
    v.psi = math.pi                                  # looking backwards: no line ahead
    held = bp.observe(v, 0.05)
    assert held.fallback_tier == 3 and held.t == 0.05 and held.lateral_err == first.lateral_err


# --- noise model ----------------------------------------------------------------------------

def test_noise_model_sampling_ranges():
    nm = NoiseModel.load()
    rng = np.random.default_rng(0)
    gaps = [nm.sample_gap_s(rng) for _ in range(2000)]
    assert min(gaps) >= nm.gap_ms_q[0] / 1e3 and max(gaps) <= nm.gap_ms_q[-1] / 1e3
    pat, counts = None, np.zeros(8)
    for _ in range(20000):
        pat = nm.next_pattern(pat, rng)
        counts[pat] += 1
    none = counts[PATTERNS.index((False, False, False))] / counts.sum()
    both = sum(counts[i] for i, p in enumerate(PATTERNS) if p[0] and p[2]) / counts.sum()
    assert 0.10 <= none <= 0.20 and 0.28 <= both <= 0.45      # like the video (debug.csv)


@pytest.mark.skipif(not DEBUG_CSV.exists(), reason="Gate 2a debug.csv not present")
def test_noise_fit_reproduces_saved_yaml():
    m = fit([DEBUG_CSV])
    saved = NoiseModel.load()
    assert m.gap_ms_q == saved.gap_ms_q and m.vis_trans == saved.vis_trans


# --- benchmark ------------------------------------------------------------------------------

def test_benchmark_nominal_clean_run(tmp_path):
    results, agg = run_benchmark(["oval"], [0], duration_s=20, randomize=False, noise=False, out=tmp_path)
    r = results[0]
    assert r.exits == 0 and r.laps >= 1 and r.first_exit_t is None
    assert r.distance_to_first_exit_m == r.distance_total_m > 10
    assert r.realtime_factor > 30                     # >= 100x on a dev machine; loose for CI
    d = json.loads((tmp_path / "oval_s0.json").read_text())
    for k in ("config_hash", "sim_mode", "track_id", "seed", "duration_s", "distance_to_first_exit_m",
              "distance_total_m", "laps", "exits", "first_exit_t", "max_abs_cte", "mean_abs_cte",
              "lap_times", "proc_ms_p50", "proc_ms_p95", "fps"):
        assert k in d
    assert d["sim_mode"] == "bypass"
    assert json.loads((tmp_path / "aggregate.json").read_text())["total_exits"] == 0


def test_benchmark_counts_exits_with_wrong_sign_steering():
    r = run_one("oval", 0, PDImageConfig(steer_gain=-1.0), duration_s=15, randomize=False, noise=False)
    assert r.exits >= 1 and r.first_exit_t is not None
    assert r.distance_to_first_exit_m < r.distance_total_m


def test_aggregate_p10_split_by_holdout():
    rs = [run_one(tid, 0, duration_s=3, randomize=False, noise=False) for tid in ("oval", "holdout")]
    agg = aggregate(rs)
    assert agg["p10_distance_to_first_exit"] == pytest.approx(rs[0].distance_to_first_exit_m)
    assert agg["holdout_p10"] == pytest.approx(rs[1].distance_to_first_exit_m)
    assert agg["bypass_vs_full_gap"] is None


def test_bev_bypass_drives_pure_pursuit(tmp_path):
    """S9: the bypass feeds PP through the BEV projection (no sanity check -> PP all the time)."""
    r = run_one("oval", 0, duration_s=15, randomize=False, noise=False, controller="pp", latency_s=0.1)
    assert r.controller == "pp" and r.pp_share == 1.0
    assert r.exits == 0 and r.distance_total_m > 10


def test_track_from_seed_is_reproducible():
    """REQ-43: the same seed gives the same track, another seed a different one."""
    a, b, c = track_gen.get_track("rand7"), track_gen.get_track("rand7"), track_gen.get_track("rand8")
    np.testing.assert_array_equal(a.xy, b.xy)
    assert a.xy.shape != c.xy.shape or not np.allclose(a.xy, c.xy)


def test_tuner_searches_at_most_8_parameters():
    """REQ-53: each controller's search space has at most 8 tuned parameters."""
    from app.training.tune import SPACES, default_params
    for ctrl, space in SPACES.items():
        assert 1 <= len(space) <= 8
        assert set(default_params(ctrl)) == set(space)
