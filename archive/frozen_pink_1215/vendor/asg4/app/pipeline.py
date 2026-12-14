"""Per-frame perception + control pipeline, shared by every car (`CarInterface`).

detector (with the filter's prior) -> alpha-beta filter -> [BEV + sanity check] ->
controller selector (image-space PD, or Pure Pursuit on BEV with PD fallback).
`debug_row` gives the debug.csv columns of one step.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from app.control.pd_image import Command, PDImageConfig, PDImageController
from app.control.pure_pursuit import PurePursuit, PurePursuitConfig
from app.control.selector import ControllerSelector, SelectorConfig
from app.vision.bev import BevProjector, Sanity, SanityConfig
from app.vision.edge_track import EdgeTrackConfig, EdgeTracker
from app.vision.lane_detector import Detection, DetectorConfig, LaneDetector
from app.vision.lane_filter import LaneFilter
from app.vision.lane_state import LaneState


@dataclass
class StepResult:
    state: LaneState | None
    det: Detection
    cmd: Command
    ms: dict[str, float]
    bev: LaneState | None = None
    sanity: Sanity | None = None
    active: str = "pd"
    trust: float = 1.0
    track: dict | None = None     # S14t: edge tracker + filter-before-tracker values (EDGE_DEBUG), tracker on only


def measured_bev_camera(car_profile: str | None, det_cfg: DetectorConfig):
    """S14b: PP's BEV camera from a car profile with a measured camera, else None (detector-derived)."""
    if car_profile is None:
        return None
    from app.sim.vehicle import CarParams, car_yaml_path
    from app.vision.camera_model import CameraModel
    car = CarParams.from_yaml(car_yaml_path(car_profile))
    return CameraModel.from_car(car, det_cfg) if car.cam_height_m > 0 else None


class Pipeline:
    """Frame + capture time -> lane state + command. Shared by run_video, the sim and the web app."""

    def __init__(self, det_cfg: DetectorConfig | None = None, pd_cfg: PDImageConfig | None = None,
                 controller: str = "pd", pp_cfg: PurePursuitConfig | None = None,
                 sel_cfg: SelectorConfig | None = None, sanity_cfg: SanityConfig | None = None,
                 comp_car: str = "real", bev_car: str | None = None,
                 edge_cfg: EdgeTrackConfig | None = None):
        """`comp_car`: car profile whose nominal values model the command-history latency
        compensation (S14c) when a config sets `lat_comp`; ignored otherwise. `bev_car` (S14b, PP
        only): car profile whose MEASURED camera (cam_height_m > 0) is PP's BEV camera; None or a
        profile without one = the camera derived from the detector (the pre-S14b behaviour)."""
        self.det_cfg = det_cfg or DetectorConfig.from_yaml()
        self.detector = LaneDetector(self.det_cfg)
        self.filter = LaneFilter(self.det_cfg)
        self.edge_track = EdgeTracker(self.detector, edge_cfg)   # S14p, off by default
        self.controller = PDImageController.for_detector(self.det_cfg, pd_cfg)
        self.bev: BevProjector | None = None
        pp = None
        if controller == "pp":
            self.bev = BevProjector(self.det_cfg, cam=measured_bev_camera(bev_car, self.det_cfg), sanity=sanity_cfg)
            pp = PurePursuit(pp_cfg, z_samples=self.bev.cam.z_of_row(self.bev.rows3))
        self.pp = pp
        sel = replace(sel_cfg, mode=controller) if sel_cfg is not None else SelectorConfig(mode=controller)
        self.selector = ControllerSelector(self.controller, pp, sel)
        if self.controller.cfg.lat_comp or self.controller.cfg.wide_entry or (pp is not None and pp.cfg.lat_comp):
            from app.control.latency_comp import CommandHistory, PredictModel
            from app.sim.vehicle import CarParams, car_yaml_path
            car = CarParams.from_yaml(car_yaml_path(comp_car))
            self.selector.attach_history(CommandHistory(PredictModel.from_car(car, self.det_cfg)))

    def reset(self) -> None:
        """Forget all history (filter, BEV pitch, controllers, selector trust), e.g. after the
        car was put back on the road."""
        self.detector.reset()
        self.filter.reset()
        self.edge_track.reset()
        if self.bev is not None:
            self.bev.reset()
        self.controller.reset()
        if self.pp is not None:
            self.pp.reset()
        self.selector.reset()

    def step(self, frame: np.ndarray, t: float) -> StepResult:
        t0 = time.perf_counter()
        det = self.detector.detect(frame, t, self.filter.prior(t),
                                   self.filter.width if self.filter.ready else None)
        t1 = time.perf_counter()
        fstate = self.filter.update(det, t)
        state = self.edge_track.step(det, fstate, t, self.filter.width)
        if self.edge_track.switched:
            self.controller.reset_derivative()
        track = None
        if self.edge_track.cfg.enabled:
            et = self.edge_track
            track = {"et_mode": et.mode, "et_n_trusted": et.n_trusted, "et_turn": et.turn,
                     "filt_tier": fstate.fallback_tier if fstate is not None else "",
                     "filt_conf": fstate.confidence if fstate is not None else "",
                     "det_tier": det.state.fallback_tier if det.state is not None else ""}
        t2 = time.perf_counter()
        bev = sanity = None
        if self.bev is not None:
            bev = self.bev.from_state(state, det)
            sanity = self.bev.sanity_check(det)
        t3 = time.perf_counter()
        sel = self.selector.step(state, bev, sanity, t)
        t4 = time.perf_counter()
        ms = {"det": (t1 - t0) * 1e3, "filt": (t2 - t1) * 1e3, "bev": (t3 - t2) * 1e3,
              "ctrl": (t4 - t3) * 1e3, "total": (t4 - t0) * 1e3}
        return StepResult(state, det, sel.cmd, ms, bev, sanity, sel.active, sel.trust, track)

    def debug_fields(self) -> tuple[str, ...]:
        """Extra debug.csv columns this pipeline writes (S14t: the edge tracker's, when it is on)."""
        return EDGE_DEBUG if self.edge_track.cfg.enabled else ()


# S14t: live tracker state, so a hold / re-lock can be read from a real drive without a replay
# (original.mp4 is lossy: the replay's per-frame trust decisions differ on 5-8 % of frames)
EDGE_DEBUG = ("et_mode", "et_n_trusted", "et_turn", "filt_tier", "filt_conf", "det_tier")

BEV_DEBUG =("ms_bev", "ctrl", "trust", "bev_ok", "bev_angle", "bev_width_change", "bev_width_err",
             "bev_lateral_err", "bev_heading_err", "bev_kappa_far")


def debug_row(r: StepResult) -> dict:
    s = r.state
    d = {"ms_detect": r.ms["det"], "ms_filter": r.ms["filt"], "ms_control": r.ms["ctrl"],
         "ms_total": r.ms["total"], "u": r.cmd.u, "e_far": r.cmd.e_far}
    if r.sanity is not None:      # only with --controller pp, so Gate 2a's debug.csv is unchanged
        d.update(ms_bev=r.ms["bev"], ctrl=r.active, trust=r.trust, bev_ok=r.sanity.ok, bev_angle=r.sanity.angle,
                 bev_width_change=r.sanity.width_change, bev_width_err=r.sanity.width_err)
        if r.bev is not None:
            d.update(bev_lateral_err=r.bev.lateral_err, bev_heading_err=r.bev.heading_err,
                     bev_kappa_far=r.bev.curvature_ahead[2])
    if r.track is not None:
        d.update(r.track)
    if s is not None:
        d.update(lateral_err=s.lateral_err, heading_err=s.heading_err,
                 kappa_near=s.curvature_ahead[0], kappa_mid=s.curvature_ahead[1],
                 kappa_far=s.curvature_ahead[2], lane_width=s.lane_width,
                 confidence=s.confidence, tier=s.fallback_tier,
                 vis_left=s.visible[0], vis_centre=s.visible[1], vis_right=s.visible[2])
    return d
