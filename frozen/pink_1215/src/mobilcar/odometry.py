"""v0.7: the car's real speed, measured from the camera.

The speed for a Speed % is not stable on the real car (battery, the motor's start
threshold, throttle_max_byte): on 2026-12-07 the same ~50 % drove ~60 px/s in one run
and ~110 px/s in the next. The delay compensation moves the path by the distance the
car drives during the delay, so a wrong speed makes it steer late and zigzag.

SpeedMeter compares the near part of two consecutive bird's-eye frames by phase
correlation: the road moves down the image by the distance the car drove.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class SpeedMeter:
    def __init__(self, bird_height: int, rows_frac: tuple[float, float] = (0.55, 1.0),
                 min_response: float = 0.15, window_s: float = 2.0):
        self.y0 = int(bird_height * rows_frac[0])
        self.y1 = int(bird_height * rows_frac[1])
        self.min_response = min_response
        self.window_s = window_s
        self.prev: np.ndarray | None = None
        self.prev_t = 0.0
        self.win: np.ndarray | None = None
        self.samples: deque[tuple[float, float]] = deque()

    def reset(self) -> None:
        self.prev = None
        self.samples.clear()

    def update(self, bird: np.ndarray, t: float) -> float | None:
        """Feed one bird's-eye frame; returns the speed (bird px/s, median of the last
        window_s seconds) or None while there are too few good measurements."""
        g = bird[self.y0:self.y1]
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        g -= cv2.GaussianBlur(g, (0, 0), 6)                 # lines and texture, not the lighting
        if self.win is None or self.win.shape != g.shape:
            self.win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            self.prev = None
        if self.prev is not None:
            dt = t - self.prev_t
            if 0.0 < dt < 0.3:
                (dx, dy), resp = cv2.phaseCorrelate(self.prev, g, self.win)
                v = 2.0 * dy / dt
                if resp >= self.min_response and -30.0 < v < 800.0 and abs(dx) < 0.25 * g.shape[1]:
                    self.samples.append((t, max(v, 0.0)))
        self.prev, self.prev_t = g, t
        while self.samples and self.samples[0][0] < t - self.window_s:
            self.samples.popleft()
        if len(self.samples) < 6:
            return None
        return float(np.median([v for _, v in self.samples]))


class GroundMotionMeter:
    """Estimate rear axle motion from ground markings shared by successive camera frames."""

    def __init__(self):
        self.gray = None
        self.points = None
        self.timestamp = None

    def update(self, frame, t, horizon, roi, bird_to_car):
        return self.update_ground(frame, t, horizon, roi.bottom_row,
                                  lambda points: bird_to_car(roi.frame_to_bird(points)))

    def update_ground(self, frame, t, horizon, bottom, project):
        """Track features using a supplied image-to-ground projection (forward, left)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous, points, t0 = self.gray, self.points, self.timestamp
        self.gray, self.timestamp = gray, t
        mask = np.zeros_like(gray)
        mask[max(horizon, gray.shape[0] // 4):bottom + 1] = 255
        self.points = cv2.goodFeaturesToTrack(gray, 80, 0.01, 6, mask=mask, blockSize=5)
        if points is None or t0 is None or not 0.008 <= t - t0 <= 0.20:
            return None
        tracked, status, errors = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, maxLevel=2)
        if tracked is None or status is None or errors is None:
            return None
        good = (status.ravel() != 0) & (errors.ravel() < 24)
        if np.count_nonzero(good) < 5:
            return None
        old = project(points[good])
        new = project(tracked[good])
        # The ground fit is best close to the camera. Discard the hood and distant scenery.
        near = ((old[:, 0] > 0.085) & (old[:, 0] < 0.33) & (abs(old[:, 1]) < 0.14)
                & (new[:, 0] > 0.08) & (new[:, 0] < 0.34) & (abs(new[:, 1]) < 0.15))
        old, new = old[near], new[near]
        if len(old) < 5:
            return None
        transform, inliers = cv2.estimateAffinePartial2D(new, old, ransacReprojThreshold=0.0025)
        if transform is None or inliers is None:
            return None
        keep = inliers.ravel().astype(bool)
        if keep.sum() < max(5, 0.65 * len(old)) or np.ptp(old[keep], axis=0).max() < 0.045:
            return None
        scale = np.linalg.norm(transform[:, 0])
        if abs(scale - 1.0) > 0.055:
            return None
        rotation = transform[:, :2] / scale
        dx, dy = np.median(old[keep] - new[keep] @ rotation.T, axis=0)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        dt = t - t0
        if not (-0.035 * dt <= dx <= 0.28 * dt and abs(dy) <= 0.075 * dt
                and abs(yaw) <= 2.4 * dt):
            return None
        return float(dx), float(dy), float(yaw), dt
