"""Learn an ordered lane centre from visual odometry and one verified return to the start."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .odometry import GroundMotionMeter


def rotation(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def wrap(yaw):
    return (yaw + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Observation:
    distance: float
    pose: np.ndarray
    line: np.ndarray
    tier: int


class LapMap:
    """Camera-based mapping, optionally aided by a motion model of issued commands."""

    STEP = 0.02
    MIN_COVERAGE = 0.85
    MAX_GAP_M = 0.14
    MAX_STEP_M = 0.09

    def __init__(self, project, ground_row: int, ground_view=None):
        self.project = project
        self.ground_row = ground_row
        self.ground_view = ground_view
        self.motion = GroundMotionMeter()
        self.sift = cv2.SIFT_create(nfeatures=180, contrastThreshold=0.012)
        self.matcher = cv2.BFMatcher()
        self.pose = np.zeros(3)
        self.distance = 0.0
        self.observations: list[Observation] = []
        self.anchor = None
        self.anchor_pose = np.zeros(3)
        self.anchor_time: float | None = None
        self.last_closure = None
        self.match_pixels: tuple[np.ndarray, np.ndarray] | None = None
        self.closure_hits = 0
        self.closed_at: float | None = None
        self.closure_error: np.ndarray | None = None
        self.closure_inliers: int | None = None
        self.centerline: np.ndarray | None = None
        self.measured_coverage = 0.0
        self.max_gap_m: float | None = None
        self.inferred: np.ndarray | None = None
        self.finish_status = "awaiting visual return"
        self.motion_frames = 0
        self.missed_motion = 0
        self.gap = 0
        self.longest_gap = 0
        self._velocity = np.zeros(3)
        self._time: float | None = None
        self._last_observation = -math.inf
        self._match_at = -math.inf
        self._progress = 0.0
        self._index = 0
        self._recent_views = deque(maxlen=14)
        self._last_view_distance = -math.inf
        self.relocalized_at: float | None = None

    def _features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        mask[self.ground_row:-8] = 255
        keypoints, descriptors = self.sift.detectAndCompute(gray, mask)
        if descriptors is None:
            return None
        pixels = np.array([kp.pt for kp in keypoints])
        ground = self.project(pixels)
        good = (ground[:, 0] > 0.08) & (ground[:, 0] < 0.48) & (abs(ground[:, 1]) < 0.25)
        if np.sum(good) < 8:
            return None
        return ground[good], descriptors[good], pixels[good]

    def _match_start(self, frame):
        self.match_pixels = None
        current = self._features(frame)
        if current is None:
            return None
        match = self._match_view(current, self.anchor, 0.10, 0.25)
        if match is None:
            return None
        pose, self.match_pixels = match
        return pose

    def _recovery_features(self, frame):
        if self.ground_view is None:
            return self._features(frame)
        image, to_ground = self.ground_view(frame)
        keypoints, descriptors = self.sift.detectAndCompute(image, None)
        if descriptors is None or len(keypoints) < 8:
            return None
        pixels = np.array([kp.pt for kp in keypoints])
        return to_ground(pixels), descriptors, pixels

    def _match_view(self, current, reference, max_distance, max_yaw, *, recovery=False):
        ref, ref_desc, ref_pixels = reference
        pts, desc, pixels = current
        ratio = 0.86 if recovery else 0.75
        minimum_matches = 6 if recovery else 8
        minimum_fraction = 0.23 if recovery else 0.55
        matches = [a for a, b in self.matcher.knnMatch(desc, ref_desc, k=2) if a.distance < ratio * b.distance]
        matches.sort(key=lambda m: m.distance)
        unique = {}
        for match in matches:
            unique.setdefault(match.trainIdx, match.queryIdx)
        if len(unique) < minimum_matches:
            return None
        src = pts[list(unique.values())]
        dst = ref[list(unique)]
        mat, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=0.007)
        if mat is None or inliers is None:
            return None
        keep = inliers.ravel().astype(bool)
        if (keep.sum() < minimum_matches or keep.mean() < minimum_fraction
                or np.ptp(src[keep], axis=0).max() < 0.075):
            return None
        scale = np.linalg.norm(mat[:, 0])
        if abs(scale - 1.0) > 0.10:
            return None
        yaw = math.atan2(mat[1, 0], mat[0, 0])
        xy = np.median(dst[keep] - src[keep] @ rotation(yaw).T, axis=0)
        if abs(yaw) > max_yaw or np.linalg.norm(xy) > max_distance:
            return None
        return np.r_[xy, yaw], (ref_pixels[list(unique)][keep], pixels[list(unique.values())][keep])

    def relocalize(self, frame, t: float) -> bool:
        """Continue after a discontinuity only if the camera recognizes a recent view."""
        current = self._recovery_features(frame)
        if current is None:
            return False
        best = None
        for pose, reference in reversed(self._recent_views):
            matched = self._match_view(current, reference, 0.23, 0.9, recovery=self.ground_view is not None)
            if matched is None:
                continue
            relative, matches = matched
            xy = pose[:2] + rotation(pose[2]) @ relative[:2]
            if np.linalg.norm(xy - self.pose[:2]) > 0.19:
                continue
            if best is None or len(matches[0]) > best[0]:
                best = len(matches[0]), np.r_[xy, pose[2] + relative[2]]
        if best is None:
            return False
        self.pose = best[1]
        self.motion = GroundMotionMeter()
        self._time = t
        self._velocity[:] = 0
        self.relocalized_at = t
        self.closure_hits = 0
        self.last_closure = None
        return True

    def observe(self, frame, t: float, line: np.ndarray | None, tier: int = 3,
                command_motion: np.ndarray | None = None) -> None:
        dt = 0.0 if self._time is None else t - self._time
        self._time = t
        motion = self.motion.update_ground(frame, t, self.ground_row, frame.shape[0] - 5, self.project)
        if motion is None:
            self.gap += 1
            self.missed_motion += 1
            self.longest_gap = max(self.longest_gap, self.gap)
            # Bridge a few dropped tracks. A sustained gap contributes no fictitious travel.
            if command_motion is not None:
                delta = command_motion
            else:
                delta = self._velocity * dt if self.gap <= 4 and 0 < dt < 0.2 else np.zeros(3)
        else:
            delta = np.asarray(motion[:3])
            if command_motion is not None:
                # Near-ground projection is much less stable in yaw through a tight turn.
                delta = 0.15 * delta + 0.85 * command_motion
            self._velocity = delta / motion[3]
            self.motion_frames += 1
            self.gap = 0
        self.pose[:2] += rotation(self.pose[2]) @ delta[:2]
        self.pose[2] += delta[2]
        travelled = max(float(delta[0]), 0.0)
        self.distance += travelled
        if self.distance >= self._last_view_distance + 0.026:
            view = self._recovery_features(frame)
            if view is not None:
                self._recent_views.append((self.pose.copy(), view))
                self._last_view_distance = self.distance
        if self.centerline is not None:
            self._progress += travelled
            return
        if self.anchor is None and self.distance < 0.08:
            self.anchor = self._features(frame)
            if self.anchor is not None:
                self.anchor_time = t
                self.anchor_pose = self.pose.copy()
        if line is not None and self.distance >= self._last_observation + self.STEP / 3:
            self.observations.append(Observation(self.distance, self.pose.copy(), line.copy(), tier))
            self._last_observation = self.distance
        if abs(self.pose[2]) >= 4.7:
            aligned = self.start_alignment(frame, t)
            if aligned is not None:
                self._finish(t, aligned)

    def start_alignment(self, frame, t: float, *, pose_known: bool = True) -> np.ndarray | None:
        """Return a pose only after three consistent visual observations of the start."""
        if self.anchor is None or self.distance < 1.0 or t - self._match_at < 0.08:
            return None
        if pose_known and (abs(wrap(self.pose[2] - self.anchor_pose[2])) > 0.65
                           or np.linalg.norm(self.pose[:2] - self.anchor_pose[:2]) > 0.45):
            return None
        self._match_at = t
        match = self._match_start(frame)
        if match is None:
            self.closure_hits = 0
            self.last_closure = None
            return None
        if self.last_closure is not None and np.linalg.norm(match[:2] - self.last_closure[:2]) < 0.04:
            self.closure_hits += 1
        else:
            self.closure_hits = 1
        self.last_closure = match
        if self.closure_hits >= 3:
            return np.r_[rotation(self.anchor_pose[2]) @ match[:2] + self.anchor_pose[:2],
                         match[2] + self.anchor_pose[2]]
        return None

    def align_to_start(self, pose: np.ndarray) -> None:
        self.pose = pose.copy()
        self._index = int(np.argmin(np.linalg.norm(self.centerline - pose[:2], axis=1)))
        self._progress = 0.0
        self._recent_views.clear()
        self._last_view_distance = -math.inf
        self.closure_hits = 0
        self.last_closure = None

    def _motion_history(self):
        """Progress, poses and indices of the lane observations in that history."""
        return (np.array([o.distance for o in self.observations]),
                np.array([o.pose for o in self.observations]), slice(None))

    def _trajectory(self, samples, distances, poses):
        return np.column_stack([np.interp(samples, distances, poses[:, j]) for j in (0, 1)])

    def _finish(self, t: float, match: np.ndarray) -> None:
        if len(self.observations) < 20:
            self.finish_status = "too few lane observations"
            return
        observations = self.observations
        error = match - self.pose
        error[2] = wrap(error[2])
        if abs(error[2]) > 0.6:
            self.finish_status = "heading disagrees at start"
            return
        distances, history, obs_indices = self._motion_history()
        poses = np.vstack((history, self.pose))
        fractions = np.r_[distances, self.distance] / self.distance
        corrections = fractions * error[2]
        # Correct how each displacement was oriented, then spread any remaining position error.
        steps = np.diff(poses[:, :2], axis=0)
        yaw_steps = (corrections[:-1] + corrections[1:]) / 2
        steps = np.array([rotation(yaw) @ step for yaw, step in zip(yaw_steps, steps)])
        xy = np.vstack([poses[0, :2], poses[0, :2] + np.cumsum(steps, axis=0)])
        xy += fractions[:, None] * (match[:2] - xy[-1])
        poses = np.column_stack([xy[:-1], (poses[:, 2] + corrections)[:-1]])
        samples = np.arange(0, self.distance, self.STEP)
        trajectory = self._trajectory(samples, distances, poses)
        poses = poses[obs_indices]
        buckets = [[] for _ in samples]
        for obs, pose in zip(observations, poses):
            # The centreline points are in front of the camera. Associate them only with
            # nearby future progress, never with a parallel leg elsewhere in the lap.
            local = (samples - obs.distance) % self.distance
            indices = np.flatnonzero((local >= 0.045) & (local <= 0.31))
            if not len(indices):
                continue
            line = obs.line @ rotation(pose[2]).T + pose[:2]
            seg = np.diff(line, axis=0)
            delta = trajectory[indices, None, :] - line[None, :-1, :]
            frac = (delta * seg).sum(axis=2) / np.maximum((seg * seg).sum(axis=1), 1e-9)
            closest = line[None, :-1, :] + np.clip(frac, 0, 1)[..., None] * seg
            distances_sq = ((trajectory[indices, None, :] - closest) ** 2).sum(axis=2)
            best = np.argmin(distances_sq, axis=1)
            for j, idx in enumerate(indices):
                if distances_sq[j, best[j]] <= 0.07 ** 2 and -0.05 <= frac[j, best[j]] <= 1.05:
                    buckets[idx].append((obs.tier, closest[j, best[j]]))
        supported = [i for i, points in enumerate(buckets) if points]
        self.measured_coverage = len(supported) / len(samples)
        if self.measured_coverage < self.MIN_COVERAGE:
            self.finish_status = "insufficient measured coverage"
            return
        gaps = np.diff(supported + [supported[0] + len(samples)])
        self.max_gap_m = float(max(gaps) * self.STEP)
        if self.max_gap_m > self.MAX_GAP_M:
            self.finish_status = "unobserved stretch too long"
            return
        points = []
        for i in supported:
            tier = min(tier for tier, _ in buckets[i])
            points.append(np.median([p for q, p in buckets[i] if q == tier], axis=0))
        line = np.column_stack([np.interp(np.arange(len(samples)), supported, values,
                                         period=len(samples)) for values in np.array(points).T])
        line = self.bridge_gaps(line, supported, trajectory)
        if np.max(np.linalg.norm(line - np.roll(line, 1, axis=0), axis=1)) > self.MAX_STEP_M:
            self.finish_status = "discontinuous centreline"
            return
        # A short circular filter reduces per-frame pixel wobble without erasing the S.
        self.centerline = (np.roll(line, 1, axis=0) + 2 * line + np.roll(line, -1, axis=0)) / 4
        self.inferred = np.ones(len(samples), dtype=bool)
        self.inferred[supported] = False
        self.pose = match.copy()
        self._index = int(np.argmin(np.linalg.norm(self.centerline - match[:2], axis=1)))
        self.closure_error = error
        if self.match_pixels is not None:
            self.closure_inliers = len(self.match_pixels[0])
        self.closed_at = float(t)
        self.finish_status = "verified"

    def bridge_gaps(self, line, supported, trajectory):
        """Refine the periodic interpolation between measured samples."""
        return line

    def bend_ahead(self, *, update=True) -> tuple[int, float] | None:
        """Return turn sign (+ left) and metres ahead. Require local map agreement."""
        ahead = self.local_course(update=update)
        if ahead is None:
            return None
        d = ahead[3:] - ahead[:-3]
        headings = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        for i in range(2, len(headings) - 4):
            turn = headings[i + 4] - headings[i]
            if abs(turn) >= math.radians(29):
                return (1 if turn > 0 else -1), i * self.STEP
        return None

    def local_course(self, *, update=True) -> np.ndarray | None:
        """Return one connected section ahead, in the estimated rear axle frame."""
        if self.centerline is None or self.gap > 4:
            return None
        line = self.centerline
        predicted = self._index + round(self._progress / self.STEP)
        indices = (predicted + np.arange(-4, 7)) % len(line)
        distances = np.linalg.norm(line[indices] - self.pose[:2], axis=1)
        tangents = line[(indices + 2) % len(line)] - line[(indices - 2) % len(line)]
        headings = np.arctan2(tangents[:, 1], tangents[:, 0])
        gated = (distances <= 0.065) & (abs(wrap(headings - self.pose[2])) <= 0.65)
        if not gated.any():
            return None
        valid = np.flatnonzero(gated)
        idx = int(indices[valid[np.argmin(distances[valid])]])
        if update:
            self._index = idx
            self._progress = 0.0
        ahead = line[(idx + np.arange(21)) % len(line)]
        return (ahead - self.pose[:2]) @ rotation(self.pose[2])
