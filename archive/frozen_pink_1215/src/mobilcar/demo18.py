"""First-lap learning and read-only position tracking for Demo 17."""

from __future__ import annotations

import json
import math

import cv2
import numpy as np

from .lap_map import LapMap, rotation
from .mapped_drive import MappedDrive


class Demo18Map(LapMap):
    MIN_COVERAGE = 0.74
    MAX_GAP_M = 0.22

    def _finish(self, t, match):
        if abs(self.pose[2]) > 2 * math.pi + 0.75:
            self.finish_status = "single-lap return missed"
            return
        super()._finish(t, match)

    def bridge_gaps(self, line, supported, trajectory):
        """Join consecutive measured stretches in lap order with bounded tangent interpolation."""
        measured = np.asarray(supported)
        n = len(line)
        path = line.copy()
        for j, start in enumerate(measured):
            end = measured[(j + 1) % len(measured)]
            span = int((end - start) % n)
            if span < 2:
                continue
            previous = measured[j - 1]
            following = measured[(j + 2) % len(measured)]
            a, b = line[start], line[end]
            m0 = (a - line[previous]) * span / ((start - previous) % n)
            m1 = (line[following] - b) * span / ((following - end) % n)
            chord = b - a
            limit = max(np.linalg.norm(chord), self.STEP) * 1.4
            m0 *= min(1.0, limit / max(np.linalg.norm(m0), 1e-9))
            m1 *= min(1.0, limit / max(np.linalg.norm(m1), 1e-9))
            u = (np.arange(1, span) / span)[:, None]
            indices = (start + np.arange(1, span)) % n
            cubic = (a + (3 * u**2 - 2 * u**3) * chord
                     + u * (1 - u)**2 * m0 - u**2 * (1 - u) * m1)
            if (np.max(np.linalg.norm(cubic - line[indices], axis=1)) <= 0.04
                    and np.max(np.linalg.norm(cubic - trajectory[indices], axis=1)) <= 0.09):
                path[indices] = cubic
        return path


class Demo18Drive(MappedDrive):
    LEARNER = Demo18Map

    def __init__(self, learner, motion, *, accelerate=False):
        super().__init__(learner, motion, accelerate=accelerate)
        self.pixels = np.empty((0, 2))
        self.tracking = False
        self.tracked_frames = 0

    def measure(self, result):
        """Use the detector's direct paint points first, then its two-edge midpoints."""
        self.pixels = np.empty((0, 2))
        if self.learner.centerline is not None:
            return None, 3
        points = result.lane_points
        if points is None or not len(points) or result.command.state != "TRACKING" or result.confidence < 0.42:
            return None, 3
        pixels = points[:, [1, 0]]
        ground = self.learner.project(pixels)
        valid = (np.isfinite(ground).all(axis=1) & (ground[:, 0] >= 0.075)
                 & (ground[:, 0] <= 0.39) & (abs(ground[:, 1]) <= 0.17))
        for tier, threshold in ((0, 1.0), (1, 0.8)):
            ids = np.flatnonzero(valid & (points[:, 2] >= threshold))
            ids = ids[np.argsort(ground[ids, 0])]
            splits = np.flatnonzero(np.linalg.norm(np.diff(ground[ids], axis=0), axis=1) > 0.095) + 1
            for group in np.split(ids, splits):
                if len(group) >= 2 and np.ptp(ground[group, 0]) >= 0.015:
                    self.pixels = pixels[group]
                    return ground[group], tier
        return None, 3

    def observe(self, frame, t, line, tier):
        super().observe(frame, t, line, tier)
        self.tracking = (
            self.learner.centerline is not None and self.localized and self.learner.local_course() is not None
        )
        if self.tracking:
            self.tracked_frames += 1

    def command(self, pipe, result, line, tier, t):
        """Return the original Demo 17 command."""
        return result.command

    @property
    def phase(self):
        if self.learner.centerline is None:
            return "learning"
        return "tracking" if self.tracking else "position uncertain"

    def report(self):
        learner = self.learner
        return {
            "map_closed_at_s": learner.closed_at,
            "map_status": learner.finish_status,
            "measured_coverage": learner.measured_coverage,
            "max_gap_m": learner.max_gap_m,
            "bridged_samples": int(learner.inferred.sum()) if learner.inferred is not None else 0,
            "dash_observations": sum(obs.tier == 0 for obs in learner.observations),
            "edge_pair_observations": sum(obs.tier == 1 for obs in learner.observations),
            "tracked_frames": self.tracked_frames,
            "mode": "display_only",
            "centerline_m": learner.centerline.tolist() if learner.centerline is not None else None,
        }

    def save(self, path):
        path.write_text(json.dumps(self.report(), indent=2) + "\n")

    def draw_overlay(self, image, *, inset=True):
        out = image.copy()
        for x, y in self.pixels:
            cv2.circle(out, (round(x), round(y)), 4, (0, 230, 255), 2, cv2.LINE_AA)
        text = f"{self.phase.upper()}  |  DEMO 17 CONTROL"
        cv2.putText(out, text, (8, 57), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 233, 255), 1, cv2.LINE_AA)
        if not inset:
            return out
        learner = self.learner
        if learner.centerline is not None:
            lines = [learner.centerline]
        else:
            lines = [obs.line @ rotation(obs.pose[2]).T + obs.pose[:2] for obs in learner.observations]
        if not lines:
            return out
        pane = out[83:204, -160:-8]
        points = np.vstack(lines)
        lo, hi = points.min(axis=0), points.max(axis=0)
        scale = min(102 / max(hi[0] - lo[0], .16), 134 / max(hi[1] - lo[1], .16))
        center = (lo + hi) / 2
        pane[:] = (25, 25, 25)
        def pixel(points):
            return np.rint((center - points)[..., ::-1] * scale + [76, 60]).astype(np.int32)

        paths = [pixel(line) for line in lines]
        cv2.polylines(pane, paths, learner.centerline is not None,
                      (160, 240, 70) if learner.centerline is not None else (0, 210, 245), 1, cv2.LINE_AA)
        if self.tracking:
            pose = learner.pose
            rear = pixel(pose[:2])
            nose = pixel(pose[:2] + .07 * np.array([math.cos(pose[2]), math.sin(pose[2])]))
            cv2.circle(pane, tuple(rear), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.arrowedLine(pane, tuple(rear), tuple(nose), (255, 255, 255), 2, cv2.LINE_AA, tipLength=.45)
        return out
