"""S14r: the home board track, restart-on-shoulder and the board car profile."""
import numpy as np
import pytest

from app.sim import track_gen
from app.sim.referee import Referee
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
from app.training import benchmark


def test_x_home_is_holdout_and_keeps_its_measured_size():
    assert "x_home" in track_gen.HOLDOUT_IDS and track_gen.is_micro("x_home")
    a, b = track_gen.get_track("x_home", lane_w=0.045), track_gen.get_track("x_home", lane_w=0.06)
    assert a.holdout and np.array_equal(a.xy, b.xy) and np.array_equal(a.w_s, b.w_s)
    assert 2.9 < a.length < 3.4                       # one lap of the 70 x 100 cm board
    assert np.ptp(a.xy[:, 0]) < 0.70 and np.ptp(a.xy[:, 1]) < 1.00
    assert a.min_self_clearance() > 2 * a.lane_w      # the S does not overlap itself
    assert a.psi[-1] - a.psi[0] == pytest.approx(2 * np.pi, abs=0.1)        # one CCW loop


def test_spot_names():
    assert track_gen.spot_name("x_home", 1.6) == "S right U"
    assert track_gen.spot_name("x_home", 2.3) == "corner after S"
    assert track_gen.spot_name("x_home", 0.0) == "straight"
    assert track_gen.spot_name("m_oval", 1.0) == ""


def _at(track, s, lat, **kw):
    """A referee for a car placed at arc length s, `lat` m right of the centre line."""
    car = CarParams.from_yaml(car_yaml_path("real_board"))
    x, y, psi = track.pose_at(s)
    veh = Vehicle(car, x + lat * np.sin(psi), y - lat * np.cos(psi), psi)
    return Referee(track, veh, **kw)


def test_one_wheel_over_the_outer_line_restarts_at_the_start():
    tr = track_gen.get_track("m_oval", lane_w=0.05)
    s_bend = 0.40 + 0.3                               # inside the left 180: outside = right
    ref = _at(tr, s_bend, 0.042, restart_on_wheel=True)   # right wheels at 5.55 cm > 5 cm
    assert ref.update(0.0)
    x0, y0, _ = tr.pose_at(0.0)
    assert (ref.veh.x, ref.veh.y, ref.veh.v) == (x0, y0, 0.0)
    assert ref.exits == 1 and ref.falls[0]["side"] == "right" and ref.falls[0]["s"] == pytest.approx(s_bend, abs=0.05)


def test_inside_line_is_not_a_shoulder_unless_the_whole_car_leaves():
    tr = track_gen.get_track("m_oval", lane_w=0.05)
    assert not _at(tr, 0.7, -0.050, restart_on_wheel=True).update(0.0)   # left (inside) wheels out
    assert _at(tr, 0.7, -0.080, restart_on_wheel=True).update(0.0)       # all four out
    straight = _at(tr, 0.2, -0.042, restart_on_wheel=True)               # straight: either side
    assert straight.update(0.0) and straight.falls[0]["side"] == "left"


def test_restart_mode_is_off_by_default_and_counts_only_clean_laps():
    tr = track_gen.get_track("m_oval", lane_w=0.05)
    ref = _at(tr, 0.7, 0.042)
    assert not ref.update(0.0) and "falls" not in ref.scores()
    ref = _at(tr, 0.0, 0.0, restart_on_wheel=True)
    ref.s_unwrapped = 0.9 * tr.length                 # most of a lap, then a fall: the lap is thrown away
    x, y, psi = tr.pose_at(0.7)
    ref.veh.reset(x + 0.06 * np.sin(psi), y - 0.06 * np.cos(psi), psi)
    ref.hint, ref.s_prev, _ = tr.project(ref.veh.point(ref.mid))
    assert ref.update(0.0) and ref.laps == 0 and ref.s_unwrapped == 0.0


def test_board_car_steers_each_side_separately():
    car = CarParams.from_yaml(car_yaml_path("real_board"))
    assert np.degrees(car.steer_rad(100)) == pytest.approx(car.max_steer_right_deg)
    assert np.degrees(car.steer_rad(0)) == pytest.approx(-car.max_steer_left_deg)
    assert car.max_steer_right_deg > car.max_steer_left_deg
    real = CarParams.from_yaml(car_yaml_path("real"))     # unchanged: symmetric
    assert real.steer_rad(100) == -real.steer_rad(0)
    assert car.speed_mps(16) == pytest.approx(0.14)


def test_benchmark_restart_run_reports_falls():
    spec = benchmark.RunSpec(duration_s=8.0, car="real_board", restart=True)
    r = benchmark.run_bypass("x_home", 0, spec)
    assert r.holdout and len(r.falls) == r.exits
    assert benchmark.noise_path("real_board") == benchmark.noise_path("real")
    assert benchmark.spec_hash(spec) != benchmark.spec_hash(benchmark.RunSpec(duration_s=8.0, car="real_board"))


def test_spot_width_counts_full_passes_only():
    from app.tools.board_screen import SpotWidth, spot_signs

    tr = track_gen.get_track("x_home")
    signs = spot_signs(tr)
    assert signs["corner after S"] == 1.0 and signs["S right U"] == -1.0
    w = SpotWidth(tr)
    for s in np.arange(2.0, 2.7, 0.02):              # one pass of the corner after the S, 6 cm wide mid-way
        w.add(float(s), 0.06 if 2.3 < s < 2.4 else 0.01)
    for s in (2.54, 2.56, 2.54, 2.56):               # jitter at the far boundary
        w.add(s, 0.02)
    for s in (2.2, 2.3, 0.0):                        # lifted mid-corner: not a pass
        w.add(s, 0.09)
    assert w.passes["corner after S"] == [pytest.approx(0.06)]
