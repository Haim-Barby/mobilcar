"""Run outputs (REQ-14, REQ-15, REQ-16).

Each run gets its own folder, e.g. outputs/run_20261130_201500/ with:
  original.mp4  - the camera video, cut at the fixed crop row (v0.4, live and offline)
  overlay.mp4   - the same crop with the overlay (REQ-15)
  commands.csv  - one row per ORIGINAL frame: time,frame,wheel,speed,processed (REQ-16)

v0.3: REQ-14 originally said "the camera video as received". Haim (the owner)
chose to crop original.mp4 too, so both videos hold only the road (less data,
faster transfer). Since v0.4 every crop has the same size; the spool below
still accepts different heights (v0.3), and an mp4 needs one frame size. The frames are spooled to
a raw file in the run folder while recording; on close() every frame is
SCALED (INTER_LINEAR) to (width, H), H = the largest crop height of the run
(rounded up to an even number for the encoder), and written. There is no black padding and the room is never brought back.
"""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import cv2
import numpy as np

CSV_HEADER = ["time", "frame", "wheel", "speed", "processed"]


def make_run_dir(base: str | Path) -> Path:
    run_dir = Path(base) / time.strftime("run_%Y%m%d_%H%M%S")
    i = 1
    while run_dir.exists():
        run_dir = Path(base) / (time.strftime("run_%Y%m%d_%H%M%S") + f"_{i}")
        i += 1
    run_dir.mkdir(parents=True)
    return run_dir


class _Spool:
    """Variable-size frames kept in a raw temp file until the size is known."""

    def __init__(self, path: Path):
        self.path = path
        self.file = None
        self.shapes: list[tuple[int, int, int]] = []
        self.closed = False
        self.lock = threading.Lock()   # the live reader thread writes original frames

    def add(self, frame: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        with self.lock:
            if self.closed:
                return
            if self.file is None:
                self.file = open(self.path, "wb")
            self.file.write(frame.tobytes())
            self.shapes.append(frame.shape)

    def write_mp4(self, out: Path, fps: float) -> tuple[int, int] | None:
        with self.lock:
            self.closed = True
            if self.file is None:
                return None
            self.file.close()
        width = max(s[1] for s in self.shapes)
        height = max(s[0] for s in self.shapes)
        width += width % 2       # the mp4 encoder needs even sizes (it would cut a row)
        height += height % 2
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        with open(self.path, "rb") as f:
            for shape in self.shapes:
                n = shape[0] * shape[1] * shape[2]
                frame = np.frombuffer(f.read(n), np.uint8).reshape(shape)
                if (shape[1], shape[0]) != (width, height):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                wr.write(frame)
        wr.release()
        self.path.unlink(missing_ok=True)
        return width, height


class Recorder:
    def __init__(self, run_dir: str | Path, fps: float, save_original: bool = True,
                 save_overlay: bool = True):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps and fps > 0 else 20.0
        self.save_original = save_original
        self.save_overlay = save_overlay
        self._orig = _Spool(self.dir / ".original.raw")
        self._over = _Spool(self.dir / ".overlay.raw")
        self._csv_file = open(self.dir / "commands.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(CSV_HEADER)
        self.rows = 0
        self.sizes: dict[str, tuple[int, int]] = {}   # written (w, h) per video, after close()
        self.crop_heights: list[int] = []             # height of every original frame before scaling

    def write_original(self, frame: np.ndarray) -> None:
        if not self.save_original:
            return
        self._orig.add(frame)
        self.crop_heights.append(frame.shape[0])

    def write_overlay(self, frame: np.ndarray) -> None:
        if not self.save_overlay:
            return
        self._over.add(frame)

    def log(self, t: float, frame_index: int, wheel: float, speed: float, processed: bool) -> None:
        self._csv.writerow([f"{t:.3f}", frame_index, int(round(wheel)), int(round(speed)), int(bool(processed))])
        self.rows += 1

    def close(self) -> None:
        for name, spool in (("original.mp4", self._orig), ("overlay.mp4", self._over)):
            size = spool.write_mp4(self.dir / name, self.fps)
            if size is not None:
                self.sizes[name] = size
        self._csv_file.close()
