"""v3.0 low-delay live video: the car's own UDP stream instead of RTSP.

ASG4_OOP measured it on the same car model (docs/assets/real_car_findings.md §3, S13b):
glass -> decoded frame in the loop 168 / 196 ms p50 / p95. Our RTSP + OpenCV path measured
~510 ms (old car, measured with screen flips before the 2026-12-09 swap; calibration/mine, since deleted), so the controller saw the road ~0.35 s later than it
had to. The capture worker is ASG4's (vendor/asg4/app/real/capture.py, unchanged): it asks the
car for video on UDP 23459, reassembles the H.264 fragments sent to udp_video_port, decodes them
with PyAV in a separate process (thread_count 1: no frames held back), publishes only the newest
frame and drops frames more than 150 ms late by the car's own clock.

`LiveOpener` is what FrameReader calls to open the stream. With stream.source "udp" it returns a
`UdpCapture` (cv2.VideoCapture-like: isOpened / read / set / get / release). If no UDP frame
arrives within udp_first_frame_s of the FIRST open and udp_fallback_rtsp is on, it switches to the
RTSP capture for the rest of the run and calls `on_fallback` (the pipeline then uses
stream.rtsp_latency_s as the controllers' delay)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from .config import Config

VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "asg4"


def use_vendor() -> None:
    """Make the vendored ASG4_OOP package `app` importable (also in spawned worker processes:
    multiprocessing's spawn copies the parent's sys.path)."""
    p = str(VENDOR)
    if p not in sys.path:
        sys.path.insert(0, p)


class UdpCapture:
    """The car's UDP video through ASG4's FrameSource worker; read() returns the newest new frame."""

    def __init__(self, cfg: Config, first_timeout_s: float | None = None, **link_overrides):
        use_vendor()
        from app.real.capture import FrameSource
        from app.real.config import LinkConfig

        s, car = cfg.stream, cfg.car
        self.link = LinkConfig(car_ip=car.ip, car_cmd_port=s.udp_cmd_port, local_cmd_port=s.udp_cmd_port,
                               video_port=s.udp_video_port, rcvbuf_kb=s.udp_rcvbuf_kb)
        if link_overrides:                      # tests: a fake car on other ports
            from dataclasses import replace
            self.link = replace(self.link, **link_overrides)
        self.first_timeout_s = s.udp_first_frame_s if first_timeout_s is None else first_timeout_s
        self.timeout_s = s.udp_frame_timeout_s
        self.src = FrameSource(self.link)
        self.frames = 0
        self.last_meta: dict | None = None
        self._open = True

    # cv2.VideoCapture interface used by FrameReader
    def isOpened(self) -> bool:  # noqa: N802
        return self._open

    def set(self, prop, value) -> bool:
        return False

    def get(self, prop) -> float:
        return 0.0

    def read(self):
        """Block until a frame newer than the last one (or the timeout): (True, BGR) / (False, None)."""
        timeout = self.first_timeout_s if self.frames == 0 else self.timeout_s
        end = time.perf_counter() + timeout
        next_check = time.perf_counter() + 0.5
        while self._open:
            r = self.src.read()
            if r is not None:
                img, meta = r
                self.frames += 1
                self.last_meta = meta
                return True, img
            now = time.perf_counter()
            if now >= end:
                return False, None
            if now >= next_check:
                next_check = now + 0.5
                try:
                    self.src.check()            # restart a dead / stalled worker
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.001)
        return False, None

    def counters(self) -> dict:
        return self.src.counters()

    def release(self) -> None:
        if self._open:
            self._open = False
            self.src.close()


class LiveOpener:
    """opener(url) for FrameReader: UDP first (if configured), RTSP after a fallback."""

    def __init__(self, cfg: Config, on_fallback=None, udp_factory=None, rtsp_factory=None):
        from .stream import open_capture
        self.cfg = cfg
        self.on_fallback = on_fallback
        self.udp_factory = udp_factory or (lambda: UdpCapture(cfg))
        self.rtsp_factory = rtsp_factory or (lambda url: open_capture(url, cfg))
        self.mode = "udp" if cfg.stream.source == "udp" else "rtsp"
        self.udp_ever = False                   # a UDP frame arrived at least once
        self._last: UdpCapture | None = None

    def __call__(self, url: str):
        last = self._last
        if (self.mode == "udp" and last is not None and not self.udp_ever and last.frames == 0
                and self.cfg.stream.udp_fallback_rtsp):
            self.mode = "rtsp"
            print(f"No UDP video from the car in {self.cfg.stream.udp_first_frame_s:.0f} s - "
                  f"switching to RTSP ({url}); the controller now assumes "
                  f"{self.cfg.stream.rtsp_latency_s:.2f} s of delay.", flush=True)
            if self.on_fallback is not None:
                self.on_fallback()
        if self.mode == "rtsp":
            return self.rtsp_factory(url)
        if last is not None and last.frames > 0:
            self.udp_ever = True
        cap = self.udp_factory()
        self._last = cap
        print(f"Video: the car's UDP stream on port {self.cfg.stream.udp_video_port} (low delay).", flush=True)
        return _Tracked(cap, self)


class _Tracked:
    """Passes everything to the capture; remembers that UDP worked once a frame came."""

    def __init__(self, cap, opener: LiveOpener):
        self._cap, self._opener = cap, opener

    def read(self):
        ok, f = self._cap.read()
        if ok:
            self._opener.udp_ever = True
        return ok, f

    def __getattr__(self, name):
        return getattr(self._cap, name)
