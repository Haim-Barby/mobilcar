"""S14e: the friend's traced track (hold-out) and the three realism items of `--car real_hard`."""
from dataclasses import replace

import numpy as np
import pytest

from app.control.pd_image import PDImageConfig
from app.sim import track_gen
from app.sim.bypass import Bypass
from app.sim.noise_model import REAL_HARD_PATH, REAL_PATH, NoiseModel
from app.sim.referee import wheels_out
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
from app.training import benchmark as B

REAL = CarParams.from_yaml(car_yaml_path("real"))
HARD = NoiseModel.load(REAL_HARD_PATH)
OFF = dict(dropout_p=0.0, lane_w_rel_sd=0.0, curv_bias=0.0, curv_sd=0.0)
VARY = (0.15, 0.045, 0.075, 0.6)


def test_x_friend_is_a_closed_holdout_track_with_bends_below_r_min():
    t = track_gen.get_track("x_friend", REAL.lane_w_m)
    assert t.holdout and "x_friend" in track_gen.HOLDOUT_IDS
    assert 8.0 < t.length < 8.8                                   # traced loop, lane 0.05 m
    r = 1 / np.maximum(np.abs(t.kappa), 1e-9)
    assert r.min() < 0.05 < REAL.r_min_m                           # P tip / corners / hairpins
    assert 0.05 < (r < REAL.r_min_m).mean() < 0.2
    # closed: last -> first sample is one ordinary step
    assert np.hypot(*(t.xy[0] - t.xy[-1])) == pytest.approx(track_gen.DS, abs=0.004)
    # side-by-side roads share an edge line: the centre lines are one road width apart, not less
    assert t.min_self_clearance() > 0.95 * 2 * t.lane_w
    # measured widths only with lane variation on
    assert np.all(t.w_s == t.lane_w)
    tv = track_gen.get_track("x_friend", REAL.lane_w_m, lane_vary=VARY)
    assert tv.w_s.min() >= 0.045 - 1e-9 and tv.w_s.max() <= 0.075 + 1e-9 and tv.w_s.std() > 0.002


def test_tune_refuses_traced_holdout_track():
    from app.training import tune
    with pytest.raises(SystemExit, match="hold-out"):
        tune.main(["--controller", "pd", "--car", "real", "--tracks", "m_oval", "x_friend"])


def test_lane_profile_varies_within_bounds_and_is_seeded():
    a = track_gen.get_track("m_tight", REAL.lane_w_m, lane_vary=VARY, vary_seed=3)
    b = track_gen.get_track("m_tight", REAL.lane_w_m, lane_vary=VARY, vary_seed=3)
    c = track_gen.get_track("m_tight", REAL.lane_w_m, lane_vary=VARY, vary_seed=4)
    assert np.array_equal(a.w_s, b.w_s) and not np.array_equal(a.w_s, c.w_s)
    assert 0.045 - 1e-9 <= a.w_s.min() and a.w_s.max() <= 0.075 + 1e-9 and a.w_s.std() > 0.002
    # edge lines follow the local width
    np.testing.assert_allclose(np.hypot(*(a.right_edge - a.xy).T), a.w_s, atol=1e-9)


def test_referee_uses_local_lane_width():
    base = track_gen.get_track("m_oval", REAL.lane_w_m)
    wide = track_gen.Track(base.id, base.lane_w, base.xy, base.psi, base.kappa, lane_w_s=np.full(base.n, 0.07))
    x, y, psi = base.pose_at(0.0)
    r = base.right[0]
    veh = Vehicle(REAL, x + 0.065 * r[0], y + 0.065 * r[1], psi)   # 6.5 cm right: out of 5 cm, inside 7 cm
    assert wheels_out(base, veh, 0)
    assert not wheels_out(wide, veh, 0)


def _spec(car: str) -> B.RunSpec:
    return B.RunSpec(PDImageConfig.from_yaml("app/control/config/tuned_real.yaml"), None, "pd", 10.0, True, True,
                     None, car=car)


def test_realism_off_replays_the_s14_profile_exactly():
    """All S14e items off draw no random numbers: same runs as `--car real` (S14 numbers stay valid)."""
    ref = B.run_bypass("m_tight", 101, _spec("real"))
    off = B.run_bypass("m_tight", 101, _spec("real_hard"), noise_model=replace(HARD, **OFF))
    assert (ref.exits, ref.distance_total_m, ref.max_abs_cte) == (off.exits, off.distance_total_m, off.max_abs_cte)


def test_dropouts_come_in_runs_of_2_to_5_frames():
    t = track_gen.get_track("m_oval", REAL.lane_w_m)
    nm = replace(NoiseModel.load(REAL_PATH), dropout_p=0.2, dropout_frames=[2, 5])
    nm.next_pattern = lambda cur, rng: 7          # every line visible: holds come only from dropouts
    bp = Bypass(t, REAL, nm, np.random.default_rng(0))
    x, y, psi = t.pose_at(0.0)
    veh = Vehicle(REAL, x, y, psi)
    held = [bp.observe(veh, 0.04 * i).fallback_tier == 3 for i in range(3000)]
    runs, n = [], 0
    for h in held + [False]:
        if h:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    assert runs and min(runs) >= 2 and max(runs) <= 5
    assert 0.2 < np.mean(held) < 0.6


def test_curvature_error_pulls_to_the_outside_only_in_bends():
    t = track_gen.get_track("m_uturn", REAL.lane_w_m)        # counter-clockwise: bends turn left (k > 0)
    nm = replace(HARD, curv_sd=0.0)
    bp = Bypass(t, REAL, nm, np.random.default_rng(0))
    k_rows = lambda: t.kappa[(bp._hint + bp._row_i) % t.n]
    bp._hint = 0                                               # start of the 0.5 m straight
    e_straight = bp._curv_err(nm, 0.0, 0.0)
    assert np.all(e_straight[k_rows() == 0] == 0)
    bp._hint = int(round((0.5 + 0.05) / track_gen.DS))         # inside the 0.115 m hairpin
    e = bp._curv_err(nm, 0.0, 0.0)
    inb = k_rows() > 0
    exp = np.minimum(-nm.curv_bias * (k_rows()[inb] - nm.curv_k0), nm.curv_max)
    assert inb.any() and np.allclose(e[inb], exp) and np.all(e[inb] > 0.1)             # + = to the right = the outside of a left bend
    assert np.all(np.abs(e) <= nm.curv_max)
