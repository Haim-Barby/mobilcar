"""`CarInterface` (PLAN §4): what the driving loop needs from a car, real or not.

    frame, t, idx = car.get_frame()      # newest frame, capture time (s), frame index
    car.set_control(wheel, speed)        # wheel 0..100 (50 = straight, > 50 = right), speed 0..100
    car.stop()

`get_frame()` returns None when the source has no more frames (end of a video, end of
a sim run, car stopped). Implementations: `VideoFileCar` (here: a recorded FPV video,
commands are only logged), `SimCar` (app/sim/sim_car.py: full-render simulator) and
`RealCar` (S13).

The loop that drives any of them:

    while (f := car.get_frame()) is not None:
        frame, t, i = f
        r = pipeline.step(frame, t)
        car.set_control(r.cmd.wheel, r.cmd.speed)
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np


@runtime_checkable
class CarInterface(Protocol):
    def get_frame(self) -> tuple[np.ndarray, float, int] | None: ...

    def set_control(self, wheel: float, speed: float) -> None: ...

    def stop(self) -> None: ...


class VideoFileCar:
    """A recorded FPV video as a car: frames come from the file with their own (VFR)
    timestamps; commands go nowhere but are kept in `last_control`."""

    def __init__(self, path: Path | str, max_frames: int | None = None):
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise FileNotFoundError(self.path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.max_frames = max_frames
        self.idx = -1
        self.last_control: tuple[float, float] | None = None

    def get_frame(self) -> tuple[np.ndarray, float, int] | None:
        if self.cap is None or (self.max_frames is not None and self.idx + 1 >= self.max_frames):
            return None
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.idx += 1
        return frame, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, self.idx

    def set_control(self, wheel: float, speed: float) -> None:
        self.last_control = (float(wheel), float(speed))

    def stop(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
