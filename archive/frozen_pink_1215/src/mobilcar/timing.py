"""Measurement for the live loop (config `timing`). It only READS clocks and
writes files; it never changes what the car is told to do.

Per processed frame (timing.csv), all times in seconds since the run started:
  t_arrive     the reader got the decoded frame (cap.read() returned)
  t_step_done  resize/crop, lane detection and controller finished
  t_cmd_sent   the command was handed to the car link (UDP sent); with no
               link (watch only / benchmark) this equals t_step_done
and the derived milliseconds:
  wait_ms      arrival -> the control loop picked the frame up (queueing)
  step_ms      the pipeline step
  send_ms      step done -> command sent
  total_ms     arrival -> command sent  (the number to minimise, NFR-03)
  reader_ms    reader-thread work per frame after read(): resize, crop, recording
  skipped      camera frames that arrived since the last processed frame and were
               not processed (the loop was too slow)
  post_ms      work after the command was sent (CSV, recording, window)
  fps_in / fps_proc  rolling stream rate / processing rate
"""

from __future__ import annotations

import csv
import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import TimingConfig

CSV_HEADER = ["frame", "t_arrive", "t_step_done", "t_cmd_sent", "wait_ms", "step_ms", "send_ms",
              "total_ms", "reader_ms", "skipped", "post_ms", "fps_in", "fps_proc"]


@dataclass
class StreamCounters:
    """Cheap counters, filled by the reader / recorder threads (plain int
    increments; read once at the end or for the console line)."""
    frames_read: int = 0       # frames the stream delivered (valid or not)
    bad_frames: int = 0        # rejected by stream.validate_frames
    frozen_frames: int = 0     # flagged by stream.frozen_check (watchdog not fed)
    reconnects: int = 0
    record_dropped: int = 0    # frames the lean recorder had to drop (queue full)


def _rate(times: deque) -> float:
    if len(times) < 2 or times[-1] <= times[0]:
        return 0.0
    return (len(times) - 1) / (times[-1] - times[0])


class TimingLog:
    def __init__(self, run_dir: str | Path, cfg: TimingConfig, counters: StreamCounters):
        self.cfg = cfg
        self.counters = counters
        self.dir = Path(run_dir)
        self.t0 = time.perf_counter()
        self.arrivals: deque = deque(maxlen=64)     # perf_counter of the last frames that arrived
        self.steps: deque = deque(maxlen=64)        # ... of the last processed frames
        self.rows = 0
        self.skipped_total = 0
        self.cols: dict[str, list[float]] = {k: [] for k in ("wait_ms", "step_ms", "send_ms", "total_ms",
                                                                 "reader_ms", "post_ms")}
        self.recent_total: deque = deque(maxlen=200)
        self._last_console = self.t0
        self._file = None
        self._csv = None
        if cfg.csv:
            self._file = open(self.dir / "timing.csv", "w", newline="", encoding="utf-8")
            self._csv = csv.writer(self._file)
            self._csv.writerow(CSV_HEADER)

    # ---- fed by the reader thread (deque appends are thread-safe)
    def note_arrival(self, t_arrive: float) -> None:
        self.arrivals.append(t_arrive)

    # ---- fed by the control loop
    def fps_in(self) -> float:
        return _rate(self.arrivals)

    def fps_proc(self) -> float:
        return _rate(self.steps)

    def last_total_ms(self) -> float:
        return self.recent_total[-1] if self.recent_total else 0.0

    def log(self, frame: int, t_arrive: float, t_take: float, t_step_done: float, t_cmd_sent: float,
            t_post_done: float, reader_ms: float, skipped: int) -> None:
        t0 = self.t0
        self.steps.append(t_step_done)
        row = {
            "wait_ms": (t_take - t_arrive) * 1000.0,
            "step_ms": (t_step_done - t_take) * 1000.0,
            "send_ms": (t_cmd_sent - t_step_done) * 1000.0,
            "total_ms": (t_cmd_sent - t_arrive) * 1000.0,
            "reader_ms": reader_ms,
            "post_ms": (t_post_done - t_cmd_sent) * 1000.0,
        }
        for k, v in row.items():
            self.cols[k].append(v)
        self.recent_total.append(row["total_ms"])
        self.skipped_total += skipped
        self.rows += 1
        if self._csv is not None:
            self._csv.writerow([frame, f"{t_arrive - t0:.4f}", f"{t_step_done - t0:.4f}", f"{t_cmd_sent - t0:.4f}",
                                f"{row['wait_ms']:.2f}", f"{row['step_ms']:.2f}", f"{row['send_ms']:.2f}",
                                f"{row['total_ms']:.2f}", f"{reader_ms:.2f}", skipped, f"{row['post_ms']:.2f}",
                                f"{self.fps_in():.1f}", f"{self.fps_proc():.1f}"])
            if self.rows % 50 == 0:
                self._file.flush()
        every = self.cfg.console_every_s
        if every > 0 and t_post_done - self._last_console >= every:
            self._last_console = t_post_done
            print(self.console_line())

    def console_line(self) -> str:
        c = self.counters
        tot = np.array(self.recent_total) if self.recent_total else np.zeros(1)
        return (f"[timing] in {self.fps_in():.1f} fps, processed {self.fps_proc():.1f} fps | "
                f"arrive->cmd p50 {np.percentile(tot, 50):.1f} ms p95 {np.percentile(tot, 95):.1f} ms | "
                f"skipped {self.skipped_total} frozen {c.frozen_frames} bad {c.bad_frames} "
                f"reconnects {c.reconnects} rec-dropped {c.record_dropped}")

    def summary(self) -> dict:
        def stats(v):
            if not v:
                return None
            a = np.array(v)
            return {"mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
                    "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3)}
        return {"processed_frames": self.rows, "skipped_frames": self.skipped_total,
                "counters": asdict(self.counters),
                "fps_in_last": round(self.fps_in(), 2), "fps_proc_last": round(self.fps_proc(), 2),
                **{k: stats(v) for k, v in self.cols.items()}}

    def close(self) -> dict:
        if self._file is not None:
            self._file.close()
            self._file = None
        summ = self.summary()
        if self.cfg.csv:
            (self.dir / "timing_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
        if self.rows:
            print(self.console_line())
        return summ
