"""S8: FPV renderer, SimCar (CarInterface), referee, VideoFileCar and the full-render benchmark."""
from dataclasses import replace

import numpy as np
import pytest

from app.car_interface import CarInterface, VideoFileCar
from app.sim import track_gen
from app.sim.render import FpvRenderer, RenderEffects
from app.sim.sim_car import SimCar
from app.sim.vehicle import CarParams, Vehicle
from app.vision.lane_detector import DetectorConfig, LaneDetector

DC = DetectorConfig.from_yaml()
CAR = CarParams.from_yaml()


def _render(track_id="oval", s=0.5, right=0.0, effects=None):
    tr = track_gen.get_track(track_id, CAR.lane_w_m)
    r = FpvRenderer(tr, CAR, DC, effects if effects is not None else RenderEffects.none())
    x, y, psi = tr.pose_at(s)
    v = Vehicle(CAR, x, y, psi)
    v.x, v.y = v.point(0.0, right)
    return r.render_pose(v)


def test_render_shape_and_horizon():
    f = _render()
    assert f.shape == (DC.proc_h, DC.proc_w, 3) and f.dtype == np.uint8
    # rows above the vanishing row are the room backdrop, rows below show the mat
    assert not np.array_equal(f[int(DC.vp_y) + 40], f[int(DC.vp_y) - 40])


@pytest.mark.parametrize("right", [0.0, 0.1, -0.1])
def test_detector_reads_rendered_lateral_offset(right):
    """The render goes through the same camera model as the detector: a car `right` m to the
    right of the centre line sees the centre at -right / lane_w lane widths (+ = centre right)."""
    det = LaneDetector(DC).detect(_render(right=right))
    assert det.state is not None and det.state.fallback_tier == 0
    assert det.state.lateral_err == pytest.approx(-right / CAR.lane_w_m, abs=0.06)


def test_render_effects_change_the_image_but_not_the_geometry():
    clean, noisy = _render(), _render(effects=replace(RenderEffects(), pitch_jitter_px=0.0))
    assert np.abs(clean.astype(int) - noisy.astype(int)).mean() > 1.0
    det = LaneDetector(DC).detect(noisy)
    assert det.state is not None and abs(det.state.lateral_err) < 0.08


def test_simcar_is_a_car_interface_and_keeps_virtual_time():
    tr = track_gen.get_track("oval", CAR.lane_w_m)
    sim = SimCar(tr, CAR, fps=25.0, proc_s=0.01, duration_s=0.5, effects=RenderEffects.none())
    assert isinstance(sim, CarInterface)
    ts = []
    while (f := sim.get_frame()) is not None:
        frame, t, i = f
        assert frame.shape == (DC.proc_h, DC.proc_w, 3) and i == len(ts)
        ts.append(t)
        sim.set_control(50.0, 60.0)
    assert np.allclose(np.diff(ts), 0.04) and ts[-1] <= 0.5
    assert sim.veh.v > 0 and sim.ref.odo > 0           # commands reached the car after the latency
    sim.stop()
    assert sim.get_frame() is None


def test_simcar_exit_is_counted_and_flagged():
    tr = track_gen.get_track("oval", CAR.lane_w_m)
    sim = SimCar(tr, CAR, fps=25.0, proc_s=0.01, duration_s=6.0, effects=RenderEffects.none())
    flagged = False
    while sim.get_frame() is not None:
        flagged |= sim.take_reset()
        sim.set_control(100.0, 60.0)                    # full right lock: leaves the road
    assert sim.ref.exits >= 1 and flagged and sim.ref.first_exit_t is not None


def test_full_benchmark_drives_the_real_pipeline(tmp_path):
    from app.training.benchmark import run_benchmark
    results, agg = run_benchmark(["oval"], [0], duration_s=8, randomize=False, out=tmp_path,
                                 modes=("bypass", "full"), latency_s=0.1)
    full = next(r for r in results if r.sim_mode == "full")
    assert full.exits == 0 and full.distance_total_m > 2.0 and full.proc_ms_p50 > 0
    assert (tmp_path / "oval_s0_full.json").exists() and (tmp_path / "oval_s0.json").exists()
    assert agg["bypass_vs_full_gap"] is not None and "full" in agg


def test_full_benchmark_is_reproducible():
    from app.training.benchmark import run_one
    a = run_one("oval", 1, duration_s=3, randomize=False, mode="full", latency_s=0.1)
    b = run_one("oval", 1, duration_s=3, randomize=False, mode="full", latency_s=0.1)
    assert a.distance_total_m == b.distance_total_m and a.max_abs_cte == b.max_abs_cte


def test_video_file_car(tmp_path):
    import cv2
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 36))
    for k in range(5):
        w.write(np.full((36, 64, 3), 40 * k, np.uint8))
    w.release()
    car = VideoFileCar(p, max_frames=3)
    assert isinstance(car, CarInterface)
    got = []
    while (f := car.get_frame()) is not None:
        got.append(f[2])
        car.set_control(40.0, 30.0)
    car.stop()
    assert got == [0, 1, 2] and car.last_control == (40.0, 30.0)


def test_ground_width_model_recovers_the_horizon_on_bends():
    """S8b: on a bend the row gaps are lane width / cos(psi), so the horizontal width model
    put the horizon ~10 px too high and the BEV pitch was wrong; the ground-corrected model
    must be closer to the true horizon (no jitter: vp_y), and equal to it on a straight."""
    det = LaneDetector(DC)
    errs_h, errs_g = [], []
    for tid, s, right in (("oval", 4.8, 0.0), ("oval", 5.6, 0.1), ("chicane", 1.4, 0.0), ("chicane", 1.6, -0.05)):
        d = det.detect(_render(tid, s, right))
        errs_h.append(abs(d.width_model[1] - DC.vp_y))
        errs_g.append(abs(d.ground_width_model[1] - DC.vp_y))
    assert max(errs_g) <= 8.0 and np.mean(errs_g) < 0.5 * np.mean(errs_h), (errs_h, errs_g)
    d = det.detect(_render("oval", 1.0))
    assert d.ground_width_model[1] == pytest.approx(d.width_model[1], abs=1.0)
