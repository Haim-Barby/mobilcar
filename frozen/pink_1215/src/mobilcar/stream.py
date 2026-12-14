"""Capture helpers for the live stream (latency work). Everything here is
OFF unless its flag in config `stream` is on (see StreamConfig).

  open_capture()      - cv2.VideoCapture; with stream.low_delay: ffmpeg low-delay options
  frame_is_valid()    - reject None / wrong-shape frames (stream.validate_frames)
  FrozenDetector      - spot a stream that keeps repeating the same picture (stream.frozen_check)
"""

from __future__ import annotations

import contextlib
import os

import cv2
import numpy as np

from .config import Config, StreamConfig

ENV_NAME = "OPENCV_FFMPEG_CAPTURE_OPTIONS"


def ffmpeg_capture_options(s: StreamConfig) -> str:
    """The value for OPENCV_FFMPEG_CAPTURE_OPTIONS ("key;value|key;value").
    rtsp_transport is added only when set: "" keeps ffmpeg's own default."""
    opts: list[tuple[str, object]] = []
    if s.rtsp_transport:
        opts.append(("rtsp_transport", s.rtsp_transport))
    opts += [
        ("fflags", "nobuffer"),
        ("flags", "low_delay"),
        ("probesize", int(s.probesize)),
        ("analyzeduration", int(s.analyzeduration_us)),
        ("max_delay", int(s.max_delay_us)),
    ]
    text = "|".join(f"{k};{v}" for k, v in opts)
    if s.extra_options:
        text += "|" + s.extra_options.strip("|")
    return text


@contextlib.contextmanager
def low_delay_env(s: StreamConfig):
    """Put the ffmpeg options in the environment ONLY while a capture is being
    opened (ffmpeg reads them at open time), then put the old value back, so
    nothing else in the process - e.g. reading a recorded video - is affected.
    A value the user already exported is respected, not replaced.
    Yields the options in force."""
    current = os.environ.get(ENV_NAME)
    if current:
        yield current
        return
    wanted = ffmpeg_capture_options(s)
    os.environ[ENV_NAME] = wanted
    try:
        yield wanted
    finally:
        os.environ.pop(ENV_NAME, None)


def open_capture(url: str, cfg: Config):
    """cv2.VideoCapture(url) exactly as before, unless stream.low_delay."""
    if not cfg.stream.low_delay:
        return cv2.VideoCapture(url)
    with low_delay_env(cfg.stream):
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG)


def describe_capture(cap, set_result) -> str:
    """What the backend says about CAP_PROP_BUFFERSIZE after set(..., 1)."""
    try:
        got = cap.get(cv2.CAP_PROP_BUFFERSIZE)
    except Exception as e:  # a fake / odd backend
        got = f"n/a ({e.__class__.__name__})"
    return f"CAP_PROP_BUFFERSIZE: set(1) returned {set_result}, get() reads {got}"


def frame_is_valid(frame, ref_shape: tuple | None = None) -> bool:
    """False for None, non-images, tiny frames or a shape that differs from the
    first good frame of this connection."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    if frame.dtype != np.uint8 or frame.shape[0] < 8 or frame.shape[1] < 8:
        return False
    return ref_shape is None or frame.shape == ref_shape


class FrozenDetector:
    """Cheap duplicate-frame detection: a 64-pixel-wide thumbnail is compared
    with the previous one. update() returns True once `limit` frames in a row
    were identical to their predecessor (mean abs difference <= `diff`).

    A real stream of a moving car never repeats a picture; a stuck decoder or
    a stalled stream keeps handing back the last one. `moving=False` (the car
    is told to stand still, a static scene may legitimately repeat) resets the
    run, so a stopped car is never held at Speed 0 by this check."""

    THUMB_W = 64

    def __init__(self, limit: int = 10, diff: float = 0.05):
        self.limit = max(1, int(limit))
        self.diff = float(diff)
        self.prev: np.ndarray | None = None
        self.run = 0
        self.total = 0                # frames flagged frozen so far

    def update(self, frame: np.ndarray, moving: bool = True) -> bool:
        h, w = frame.shape[:2]
        tw = self.THUMB_W
        th = max(1, int(round(h * tw / max(w, 1))))
        small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        prev, self.prev = self.prev, small
        if not moving or prev is None or prev.shape != small.shape:
            self.run = 0
            return False
        if float(cv2.absdiff(small, prev).mean()) <= self.diff:
            self.run += 1
        else:
            self.run = 0
        frozen = self.run >= self.limit
        if frozen:
            self.total += 1
        return frozen
