"""Run outputs (REQ-14, REQ-15, REQ-16).

Each run gets its own folder, e.g. outputs/run_20261130_201500/ with:
  original.mp4  - the camera video, cut at the fixed crop row (v0.4, live and offline)
  overlay.mp4   - the same crop with the overlay (REQ-15)
  commands.csv  - one row per ORIGINAL frame: time,frame,wheel,speed,processed (REQ-16)

v0.3: REQ-14 originally said "the camera video as received". Haim (the owner)
chose to crop original.mp4 too, so both videos hold only the road (less data,
faster transfer). Since v0.4 every crop has the same size; the spool below
still accepts different heights: then every frame is SCALED (INTER_LINEAR) to the
largest crop of the run (even sizes for the encoder); no black padding. v0.7: the mp4 is
encoded while recording, and close() only finalizes it when the size and fps did not
change (see _Spool) - instant, so the window can be closed right after.
"""

from __future__ import annotations

import csv
import queue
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
    """Frames of one video. v0.7: the mp4 is encoded WHILE recording (every crop has one
    size since v0.4; a frame of another size is scaled to the first one's), so closing
    only finalizes the file and is instant - a long run used to lose its videos when
    the window was closed during the encoding at the end. The raw frames are also kept
    in a temp file until the mp4 is finalized, for tools/recover_run.py if the process
    is killed before that."""

    def __init__(self, path: Path, fps: float = 20.0):
        self.path = path
        self.fps = fps
        self.file = None
        self.writer = None
        self.part: Path | None = None
        self.size: tuple[int, int] | None = None      # (width, height) of the mp4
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
            if self.size is None:
                h, w = frame.shape[:2]
                self.size = (w + w % 2, h + h % 2)   # the mp4 encoder needs even sizes
                self.part = self.path.with_name(self.path.name.replace(".raw", ".part.mp4"))
                self.writer = cv2.VideoWriter(str(self.part), cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.fps, self.size)
            if (frame.shape[1], frame.shape[0]) != self.size:
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_LINEAR)
            self.writer.write(frame)

    def write_mp4(self, out: Path, fps: float | None = None) -> tuple[int, int] | None:
        """Finalize the video. Fast path: the mp4 encoded while recording, when every
        frame had its size and the final fps (live: measured at the end) is the one it
        was encoded with. Otherwise it is encoded again from the raw frames, scaled to
        the largest size of the run."""
        with self.lock:
            self.closed = True
            if self.file is None:
                return None
            self.file.close()
            self.writer.release()
        fps = float(fps or self.fps)
        same_size = all(sh[:2] == self.shapes[0][:2] for sh in self.shapes)
        if same_size and abs(fps - self.fps) <= 0.03 * self.fps:
            self.part.replace(out)
            self.path.unlink(missing_ok=True)
            return self.size
        self.part.unlink(missing_ok=True)
        width = max(sh[1] for sh in self.shapes)
        height = max(sh[0] for sh in self.shapes)
        width += width % 2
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
        self._orig = _Spool(self.dir / ".original.raw", self.fps)
        self._over = _Spool(self.dir / ".overlay.raw", self.fps)
        # line-buffered: every row reaches the disk at once, so the CSV survives a killed run
        self._csv_file = open(self.dir / "commands.csv", "w", newline="", encoding="utf-8", buffering=1)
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


class AsyncRecorderWriter(threading.Thread):
    """Lean live loop (live.lean): the recorder's disk writes - and the redraw of
    skipped frames for overlay.mp4 - happen on THIS thread, so neither the stream
    reader nor the control loop ever waits for the disk or for drawing.

    One bounded queue; the put_* methods never block: when the queue is full the
    frame is dropped and counted (counters.record_dropped). Each video keeps its
    own order. Under overload a saved video can therefore have fewer frames than
    commands.csv has rows; the CSV is always complete."""

    _STOP = object()

    def __init__(self, rec: Recorder, maxsize: int = 128, counters=None):
        super().__init__(daemon=True)
        self.rec = rec
        self.q: queue.Queue = queue.Queue(maxsize=max(1, int(maxsize)))
        self.counters = counters
        self.errors = 0

    def _put(self, item) -> bool:
        try:
            self.q.put_nowait(item)
            return True
        except queue.Full:
            if self.counters is not None:
                self.counters.record_dropped += 1
            return False

    def put_original(self, frame) -> bool:
        if not self.rec.save_original:
            return False
        return self._put(("orig", frame))

    def put_overlay(self, frame) -> bool:
        if not self.rec.save_overlay:
            return False
        return self._put(("over", frame))

    def put_redraw(self, redraw, cropped, result) -> bool:
        """overlay of a frame that was not processed: drawn here, off the hot path."""
        if not self.rec.save_overlay:
            return False
        return self._put(("redraw", redraw, cropped, result))

    def run(self) -> None:
        while True:
            item = self.q.get()
            if item is self._STOP:
                return
            try:
                kind = item[0]
                if kind == "orig":
                    self.rec.write_original(item[1])
                elif kind == "over":
                    self.rec.write_overlay(item[1])
                else:
                    self.rec.write_overlay(item[1](item[2], item[3]))
            except Exception as e:                 # a bad frame must not kill recording
                self.errors += 1
                if self.errors <= 3:
                    print(f"Recorder thread: {e!r}")

    def close(self) -> None:
        """Write everything still queued, then stop (call before Recorder.close())."""
        if self.is_alive():
            self.q.put(self._STOP)                 # the thread keeps draining, so this fits
            self.join()
