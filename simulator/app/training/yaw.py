"""Yaw rate from the car's own camera (S13a method, shared by sysid).

- `shift_rates`: horizontal shift of the upper image half between consecutive frames (phase correlation on
  160x90 gray), in px/s. Proportional to yaw rate (scene far away; sign: car turning right -> scene moves left
  -> negative).
- `lap_period`: lap period of a steady circle from frame self-similarity (lag of the best NCC peak after the
  first trough), so yaw = 360 deg / period needs no focal length.
- `deg_per_px`: median deg/px over the segments whose period is clean; converts the other segments.
"""
from __future__ import annotations

import cv2
import numpy as np

W, H = 160, 90


def gray_small(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)


def shift_rates(grays: list[np.ndarray], t: np.ndarray) -> np.ndarray:
    """px/s per frame (first = 0)."""
    win = cv2.createHanningWindow((W, H // 2), cv2.CV_32F)
    dx = [0.0] + [cv2.phaseCorrelate(a[: H // 2], b[: H // 2], win)[0][0] for a, b in zip(grays, grays[1:])]
    dt = np.diff(t, prepend=t[0] - 0.04)
    dt[dt <= 1e-4] = 0.04
    return np.asarray(dx) / dt


def motion_score(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two small gray frames (live motion onset)."""
    return float(np.mean(np.abs(a - b)))


def lap_period(grays: list[np.ndarray], t: np.ndarray, ix: np.ndarray, min_ncc: float = 0.5) -> tuple[float, float] | None:
    """(period s, ncc) for the frames `ix` of one steady circle, or None if there is no clean lap."""
    if len(ix) < 40:
        return None
    F = np.stack([cv2.resize(grays[i], (40, 22)).ravel() for i in ix])
    F -= F.mean(1, keepdims=True)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-6
    S = F @ F.T
    n = len(ix)
    m = np.array([np.mean(np.diag(S, L)) for L in range(int(n * 0.8))])
    rising = np.diff(m) > 0
    if not rising.any():
        return None
    trough = int(np.argmax(rising))
    if trough < 3:
        return None
    L = trough + int(np.argmax(m[trough:]))
    if m[L] < min_ncc:
        return None
    return float(np.median(np.diff(t[ix]))) * L, float(m[L])
