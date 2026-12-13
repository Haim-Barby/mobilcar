"""Optional first-lap learning and map-assisted commands for demos 20 and 21."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .curve_lane import CurveLane, CurveLaneConfig
from .lap_map import LapMap, rotation, wrap


def map_line(result, curve_camera, project):
    """Convert the strongest visible lane cue to (forward, left) in metres."""
    curve = result.curve
    state = result.detection.state
    if curve is not None and curve.source == "center" and len(curve.chain) >= 3:
        u, v = curve_camera.to_image(*curve.chain.T)
        line, tier = project(np.column_stack([u, v])), 0
    elif result.command.state == "TRACKING" and result.tier <= 1 and state is not None:
        ys = np.linspace(235, 345, 20)[::-1]
        line, tier = project(np.column_stack([np.polyval(state.center_poly, ys), ys])), result.tier
    elif curve is not None and curve.source in ("edges", "one_edge") and len(curve.centre) >= 2:
        u, v = curve_camera.to_image(*curve.centre.T)
        line = project(np.column_stack([u, v]))
        tier = 1 if curve.source == "edges" else 2
    else:
        return None, 3
    keep = np.isfinite(line).all(axis=1) & (line[:, 0] > 0.07) & (line[:, 0] < 0.42)
    return (line[keep], tier) if keep.sum() >= 2 else (None, 3)


class MappedDrive:
    LEARNER = LapMap
    # Five ASG4 throttle points correspond to roughly one transmitter step on these profiles.
    BOOST_PER_LAP = 5.0
    MAX_BOOST = 10.0

    def __init__(self, learner: LapMap, motion, *, accelerate: bool = False):
        self.learner = learner
        self.motion = motion
        self.accelerate = accelerate
        self.complete_laps = 0
        self.last_return_distance = 0.0
        self.last_frame_time = None
        self.localized = True
        self.assisted = False
        self.boost = 0.0
        self.straight_since = None

    @classmethod
    def for_live(cls, pipe, *, accelerate: bool):
        from app.control.latency_comp import PredictModel
        from app.sim.vehicle import CarParams, Vehicle, car_yaml_path

        history = getattr(pipe.inner.selector, "history", None)
        model = history.m if history is not None else PredictModel()
        det = pipe.inner.det_cfg
        camera = CurveLane(CurveLaneConfig(), vp_y=model.vp_y, f_px=model.f_px(det.proc_w),
                           cam_h_m=model.cam_height_m, cam_forward_m=model.cam_forward_m,
                           lane_w_m=model.lane_w_m, cam_x=det.cam_x)

        def project(points):
            right, forward = camera.to_ground(*np.asarray(points).reshape(-1, 2).T)
            return np.column_stack([forward, -right])

        params = CarParams.from_yaml(car_yaml_path("real_board"))
        motion = Vehicle(replace(params, latency_s=model.latency_s))
        return cls(cls.LEARNER(project, int(camera.vp + 17)), motion, accelerate=accelerate)

    def reset_motion(self, t: float) -> None:
        self.motion.reset(0.0, 0.0, 0.0)
        self.motion.t = t
        self.straight_since = None

    def suspend(self) -> None:
        self.localized = False
        self.learner.closure_hits = 0
        self.learner.last_closure = None

    def observe(self, frame, t, line, tier):
        if self.last_frame_time is None:
            self.motion.t = t
        elif t - self.last_frame_time > 0.25:
            # A disconnected camera leaves no usable trajectory while the car may coast or move.
            self.reset_motion(t)
            self.learner.motion = type(self.learner.motion)()
            self.learner.gap = 5
            if self.learner.centerline is not None:
                self.suspend()
        self.last_frame_time = t
        xy, yaw = self.motion.point(0), self.motion.psi
        while self.motion.t < t - 1e-9:
            self.motion.step(min(0.01, t - self.motion.t))
        delta = np.r_[(self.motion.point(0) - xy) @ rotation(yaw), self.motion.psi - yaw]
        self.learner.observe(frame, t, line, tier, command_motion=delta)
        self._count_lap(frame, t)

    def _count_lap(self, frame, t) -> None:
        learner = self.learner
        if learner.centerline is None:
            return
        if self.complete_laps == 0:
            if self._crossed_start(learner.pose):
                self.complete_laps = 1
                self.last_return_distance = learner.distance
                learner.align_to_start(learner.pose)
            return
        lap_distance = len(learner.centerline) * learner.STEP
        if learner.distance - self.last_return_distance < 0.82 * lap_distance:
            return
        pose = learner.start_alignment(frame, t, pose_known=self.localized)
        if pose is not None and self._crossed_start(pose):
            self.complete_laps += 1
            self.last_return_distance = learner.distance
            learner.align_to_start(pose)
            self.localized = True

    def _crossed_start(self, pose) -> bool:
        anchor = self.learner.anchor_pose
        forward = rotation(anchor[2])[:, 0]
        return bool((pose[:2] - anchor[:2]) @ forward >= 0.0)

    def command(self, pipe, result, line, tier, t):
        """Return corrections only when the current lane and the learned path agree."""
        base = result.command
        self.assisted, self.boost = False, 0.0
        course = self.learner.local_course() if self.localized and self.complete_laps else None
        guarded = pipe.guard_active or pipe.u_active or pipe.flip_active or pipe.u_post or pipe.u_capped or pipe.x_active
        if (course is None or line is None or tier > 1 or base.state != "TRACKING"
                or base.speed <= 0.0 or result.confidence < 0.55 or guarded
                or base.avoid_state != "NONE" or abs(base.wheel - 50.0) > 38.0):
            self.straight_since = None
            return base
        if not self._agrees(course, line):
            self.straight_since = None
            return base

        latency = self.motion.p.latency_s
        lookahead = np.clip(0.09 + self.motion.v * latency, 0.09, 0.16)
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(course, axis=0), axis=1))]
        target = course[np.searchsorted(distance, lookahead).clip(0, len(course) - 1)]
        if target[0] < 0.06:
            self.straight_since = None
            return base
        steer = math.atan2(-2.0 * self.motion.p.wheelbase_m * target[1], float(target @ target))
        limit = abs(self.motion.p.steer_rad(100.0 if steer >= 0 else 0.0))
        map_wheel = 50.0 + 50.0 * np.clip(steer / limit, -1.0, 1.0)
        wheel = float(base.wheel + np.clip(0.25 * (map_wheel - base.wheel), -5.0, 5.0))
        speed = base.speed
        self.assisted = True
        if self.accelerate:
            self.boost = self._straight_boost(course, base, t)
            speed += self.boost
        return replace(base, wheel=wheel, speed=speed)

    @staticmethod
    def _agrees(course, measured) -> bool:
        near = measured[(measured[:, 0] >= 0.085) & (measured[:, 0] <= 0.18)]
        if len(near) < 3:
            return False
        distances = np.linalg.norm(near[:, None] - course[None, :], axis=-1).min(axis=1)
        return bool(np.median(distances) <= 0.025 and np.max(distances) <= 0.045)

    def _straight_boost(self, course, base, t: float) -> float:
        horizon = max(0.23, self.motion.v * self.motion.p.latency_s + 0.17)
        end = np.searchsorted(np.cumsum(np.linalg.norm(np.diff(course, axis=0), axis=1)), horizon) + 2
        steps = np.diff(course[:end], axis=0)
        headings = np.arctan2(steps[:, 1], steps[:, 0])
        if (end > len(course) or np.max(np.abs(wrap(headings))) > math.radians(16)
                or abs(base.wheel - 50.0) > 12.0 or abs(base.e_near) > 0.35 or abs(base.e_far) > 0.3
                or base.speed < 19.0):
            self.straight_since = None
            return 0.0
        if self.straight_since is None:
            self.straight_since = t
        if t - self.straight_since < 0.18:
            return 0.0
        return max(0.0, min(self.complete_laps * self.BOOST_PER_LAP, self.MAX_BOOST, 100.0 - base.speed))

    def issued(self, t: float, wheel: float, speed: float) -> None:
        self.motion.command(t, wheel, speed)
