"""S14b: full render at the real car's scale (paper mat + measured fisheye camera) and PP's real-car
fixed fields + measured BEV camera."""
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.control.pure_pursuit import PurePursuitConfig
from app.pipeline import Pipeline, measured_bev_camera
from app.sim import track_gen
from app.sim.render import (LENS_CX, LENS_CY, LENS_F, FpvRenderer, RenderEffects, fisheye_undistort_grid,
                            micro_camera)
from app.sim.vehicle import CarParams, Vehicle, car_yaml_path
from app.training.benchmark import RunSpec, _bypass_controller
from app.vision.camera_model import CameraModel
from app.vision.lane_detector import DetectorConfig

REAL = CarParams.from_yaml(car_yaml_path("real"))
DEFAULT = CarParams.from_yaml(car_yaml_path("default"))
DET = DetectorConfig.from_yaml()
PP_REAL = Path(__file__).resolve().parents[1] / "control" / "config" / "pp_real_base.yaml"


# ---------- PP fixed fields (S14 open item) ----------

def test_pp_real_base_values():
    c = PurePursuitConfig.from_yaml(PP_REAL)
    assert c.wheelbase == pytest.approx(0.044 / 0.05)
    assert c.max_steer_deg == pytest.approx(18.7) and c.latency_s == pytest.approx(0.18)
    assert c.cam_forward == pytest.approx(0.036 / 0.05)
    # tuned fields stay at the defaults (no PP tuning in S14b)
    d = PurePursuitConfig()
    assert (c.L0, c.k_v, c.a_lat_max, c.v_max, c.k_err) == (d.L0, d.k_v, d.a_lat_max, d.v_max, d.k_err)


def test_pp_real_base_reaches_purepursuit_in_pipeline_and_bypass():
    c = PurePursuitConfig.from_yaml(PP_REAL)
    pipe = Pipeline(DET, controller="pp", pp_cfg=c, comp_car="real", bev_car="real")
    ctrl, _ = _bypass_controller(DET, RunSpec(pp_cfg=c, controller="pp", car="real"))
    for pp in (pipe.pp, ctrl.pp):
        assert pp.cfg.wheelbase == pytest.approx(0.88)
        assert pp.cfg.max_steer_deg == pytest.approx(18.7)
        assert pp.cfg.latency_s == pytest.approx(0.18)


# ---------- PP's BEV camera ----------

def test_measured_bev_camera_is_the_s13b_camera():
    cam = CameraModel.from_car(REAL, DET)
    assert cam.horizon_y == pytest.approx(192.0)
    assert cam.height == pytest.approx(0.032 / 0.05)            # lane widths
    # one lane at the near row: k = W cos p / h ~ 1.56 px per px (S13b road k 3.4 = two lanes ~1.7)
    assert 1.4 < cam.width_slope < 1.7
    assert cam.cy == pytest.approx(338.1 / 2)


def test_bev_camera_wiring_keeps_the_big_car_path():
    assert measured_bev_camera(None, DET) is None
    assert measured_bev_camera("default", DET) is None             # car.yaml: no measured camera
    big = Pipeline(DET, controller="pp")
    ref = CameraModel.from_detector(DET)
    assert big.bev.cam == ref
    micro = Pipeline(DET, controller="pp", bev_car="real")
    assert micro.bev.cam == CameraModel.from_car(REAL, DET)
    _, bev = _bypass_controller(DET, RunSpec(controller="pp", car="real"))
    assert bev.cam == CameraModel.from_car(REAL, DET)
    _, bev0 = _bypass_controller(DET, RunSpec(controller="pp"))
    assert bev0.cam == ref


# ---------- micro render ----------

def test_fisheye_grid_centre_fixed_and_edges_pushed_out():
    U, V = fisheye_undistort_grid(640, 360, LENS_F, LENS_CX, LENS_CY)
    i, j = int(round(LENS_CY)), int(round(LENS_CX))
    assert U[i, j] == pytest.approx(j, abs=0.05) and V[i, j] == pytest.approx(i, abs=0.05)
    # barrel lens: the undistorted (pinhole) position of a corner pixel lies further out
    r_d = math.hypot(639 - LENS_CX, 359 - LENS_CY)
    r_u = math.hypot(U[359, 639] - LENS_CX, V[359, 639] - LENS_CY)
    assert r_u > 1.3 * r_d
    assert np.all(np.isfinite(U)) and np.all(np.isfinite(V))


def test_micro_camera_from_car():
    cam = micro_camera(REAL, (640, 360), 0.05)
    assert cam.height == pytest.approx(0.032) and cam.f == pytest.approx(LENS_F)
    assert cam.horizon_y == pytest.approx(192.0)                    # nominal hfov = calibrated f
    wide = micro_camera(CarParams(**{**REAL.__dict__, "hfov_deg": 104.0}), (640, 360), 0.05)
    assert wide.f < cam.f


def test_big_car_render_path_unchanged():
    tr = track_gen.get_track("oval")
    r = FpvRenderer(tr, DEFAULT, DET, texture_seed=None)
    assert not r.micro
    assert r.cam0 == CameraModel.from_detector(DET, hfov_deg=DEFAULT.hfov_deg, lane_width=tr.lane_w)
    assert r.fx == RenderEffects()                                  # S14i: big car keeps the S8 effects


def test_micro_car_uses_measured_effects():
    """S14i: a car with a measured camera gets RenderEffects.micro() by default (explicit effects win)."""
    tr = track_gen.get_track("m_oval", lane_w=REAL.lane_w_m)
    fx = FpvRenderer(tr, REAL, DET, texture_seed=None).fx
    assert fx == RenderEffects.micro()
    s8 = RenderEffects()
    assert fx.blur_sigma[1] <= s8.blur_sigma[0]                     # sharper than the 1080p big-car blur
    assert fx.gamma[0] >= 1.0 and fx.noise_sd == (0.0, 0.0)
    assert fx.pitch_jitter_px < s8.pitch_jitter_px and fx.exposure_s[1] > 0
    assert FpvRenderer(tr, REAL, DET, effects=RenderEffects.none(), texture_seed=None).fx == RenderEffects.none()


def _micro_frames(n=12, seed=None):
    tr = track_gen.get_track("m_oval", lane_w=REAL.lane_w_m)
    r = FpvRenderer(tr, REAL, DET, texture_seed=seed)
    frames = []
    for i in range(n):
        x, y, psi = tr.pose_at(0.01 * i)            # first straight, on the centre line
        frames.append(r.render_pose(Vehicle(REAL, x, y, psi), 0.04 * i))
    return r, frames


def test_micro_render_is_paper_with_dark_lines():
    r, frames = _micro_frames(2)
    assert r.micro
    f = frames[-1]
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    band = hsv[230:360]
    assert np.median(band[..., 2]) > 170                            # white paper
    assert np.percentile(band[..., 2], 3) < 110                     # black marker lines in the band
    assert np.median(band[..., 1]) < 6                              # neutral (the guard keeps its warm test)


def test_pipeline_on_micro_render_detects_paper_and_guard_keeps_road():
    _, frames = _micro_frames(12, seed=3)
    pipe = Pipeline(DET, comp_car="real")
    states = [pipe.step(f, 0.04 * i).det for i, f in enumerate(frames)]
    assert pipe.detector.polarity == "dark_on_light"
    assert DET.paper_guard
    assert pipe.detector.guard_drops == 0
    assert sum(d.state is not None for d in states[4:]) == len(states) - 4
    # on the centre line of a straight: small lateral error (lens + principal point offset ~ a few %)
    assert abs(states[-1].state.lateral_err) < 0.15
