"""Race recorder (To Do #9): original.mp4, overlay.mp4, telemetry.csv, debug.csv, summary.json.

One `write()` per processed source frame, so all outputs share frame indices and
the CSV has exactly one row per frame of original.mp4 (the source frame rate).
`time` is the source frame's capture time in seconds from the first frame: the
recordings are variable frame rate, so it is not frame / fps.

For a video-file source, pass `original_src` and the file is copied as-is: no
re-encode, and its own per-frame timestamps are kept. Otherwise the raw frames
are encoded at `fps`.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

TELEMETRY_HEADER = ["time", "frame", "wheel", "speed"]
DEBUG_HEADER = ["time", "frame", "ms_detect", "ms_filter", "ms_control", "ms_total",
                "lateral_err", "heading_err", "e_far", "kappa_near", "kappa_mid", "kappa_far",
                "lane_width", "confidence", "tier", "vis_left", "vis_centre", "vis_right", "u"]


class RaceRecorder:
    def __init__(self, out_dir: Path | str, fps: float, frame_size: tuple[int, int],
                 original_src: Path | str | None = None, write_overlay: bool = True,
                 debug_extra: tuple[str, ...] = ()):
        """`debug_extra`: more debug.csv columns after DEBUG_HEADER (e.g. the BEV ones)."""
        self.dir = Path(out_dir)
        self.debug_header = DEBUG_HEADER + [k for k in debug_extra if k not in DEBUG_HEADER]
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.size = tuple(int(v) for v in frame_size)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._orig = None
        if original_src is not None:
            shutil.copyfile(original_src, self.dir / "original.mp4")
        else:
            self._orig = cv2.VideoWriter(str(self.dir / "original.mp4"), fourcc, self.fps, self.size)
        self._ovl = (cv2.VideoWriter(str(self.dir / "overlay.mp4"), fourcc, self.fps, self.size)
                     if write_overlay else None)
        for w in (self._orig, self._ovl):
            if w is not None and not w.isOpened():
                raise RuntimeError(f"could not open a video writer in {self.dir}")
        self._tel_f = open(self.dir / "telemetry.csv", "w", newline="", encoding="utf-8")
        self._dbg_f = open(self.dir / "debug.csv", "w", newline="", encoding="utf-8")
        self._tel = csv.writer(self._tel_f)
        self._dbg = csv.writer(self._dbg_f)
        self._tel.writerow(TELEMETRY_HEADER)
        self._dbg.writerow(self.debug_header)
        self.frames = 0
        self.t0: float | None = None
        self.last_t = 0.0
        self.ms_total: list[float] = []
        self.tiers = [0, 0, 0, 0, 0]  # 0..3 plus "no state"

    def write(self, frame_idx: int, t: float, wheel: float, speed: float,
              original: np.ndarray | None = None, overlay: np.ndarray | None = None,
              debug: dict | None = None) -> None:
        if frame_idx != self.frames:
            raise ValueError(f"frame {frame_idx} out of order, expected {self.frames}")
        if self.t0 is None:
            self.t0 = t
        rel = t - self.t0
        if self._orig is not None:
            self._orig.write(self._fit(original))
        if self._ovl is not None:
            self._ovl.write(self._fit(overlay))
        wheel = float(np.clip(wheel, 0.0, 100.0))
        speed = float(np.clip(speed, 0.0, 100.0))
        self._tel.writerow([f"{rel:.3f}", frame_idx, f"{wheel:.1f}", f"{speed:.1f}"])
        d = debug or {}
        self._dbg.writerow([f"{rel:.3f}", frame_idx] + [_fmt(d.get(k)) for k in self.debug_header[2:]])
        if "ms_total" in d:
            self.ms_total.append(float(d["ms_total"]))
        tier = d.get("tier")
        self.tiers[4 if tier is None else int(tier)] += 1
        self.frames += 1
        self.last_t = rel

    def _fit(self, img: np.ndarray | None) -> np.ndarray:
        if img is None:
            raise ValueError("a frame is required for every video being written")
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        return img

    @property
    def closed(self) -> bool:
        return self._tel_f.closed

    def close(self, extra: dict | None = None) -> dict:
        for w in (self._orig, self._ovl):
            if w is not None:
                w.release()
        self._tel_f.close()
        self._dbg_f.close()
        ms = np.array(self.ms_total) if self.ms_total else np.zeros(1)
        summary = {
            "frames": self.frames,
            "duration_s": round(self.last_t, 3),
            "fps": round(self.frames / self.last_t, 3) if self.last_t > 0 else self.fps,
            "proc_ms_p50": round(float(np.median(ms)), 2),
            "proc_ms_p95": round(float(np.percentile(ms, 95)), 2),
            "tier_counts": {"centre": self.tiers[0], "edges": self.tiers[1], "one_row": self.tiers[2],
                            "held": self.tiers[3], "none": self.tiers[4]},
            **(extra or {}),
        }
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def __enter__(self) -> "RaceRecorder":
        return self

    def __exit__(self, *exc) -> None:
        if not self.closed:
            self.close()


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.4f}"
