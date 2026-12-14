"""A fake car on localhost for tests and soaks (S13): speaks the real car's protocol.

- listens for 0x20 on `cmd_port` and then streams H.264 frames in the car's fragment format to the
  sender's IP at the port named in the packet, at `fps` in real time (it stops ~3 s after the last 0x20,
  like a car whose app went away);
- records every control packet on `ctl_port` as (perf_counter, CH1, CH2).

Frames: `synthetic_frames(n)` encodes test images with libx264 (no B-frames, GOP 25, like the car) whose
top band encodes the frame number in 16 black/white blocks (`read_marker` decodes it back), or
`frames_from_aus(path)` replays a recording made by car_floor.py.
"""
from __future__ import annotations

import socket
import struct
from fractions import Fraction
import threading
import time
from pathlib import Path

import numpy as np

from app.real.protocol import SPS_START, fragment

MARK_BITS = 16


def _marker_img(i: int, w: int, h: int) -> np.ndarray:
    img = np.full((h, w, 3), 90, np.uint8)
    bw = w // MARK_BITS
    for b in range(MARK_BITS):
        img[: h // 6, b * bw:(b + 1) * bw] = 255 if (i >> b) & 1 else 0
    img[h // 3:, :] = (i * 7) % 200 + 30                  # changing body so P-frames are not empty
    return img


def read_marker(img: np.ndarray) -> int:
    h, w = img.shape[:2]
    bw = w // MARK_BITS
    band = img[: h // 6].mean(axis=(0, 2)) if img.ndim == 3 else img[: h // 6].mean(axis=0)
    return sum(1 << b for b in range(MARK_BITS) if band[b * bw:(b + 1) * bw].mean() > 127)


def synthetic_frames(n: int, w: int = 640, h: int = 360, gop: int = 25) -> list[bytes]:
    """n H.264 Annex-B access units, frame k shows marker k. SPS/PPS repeated on every IDR."""
    import av

    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt = w, h, "yuv420p"
    enc.time_base = Fraction(1, 25)
    enc.gop_size = gop
    enc.max_b_frames = 0
    enc.options = {"preset": "ultrafast", "tune": "zerolatency", "x264-params": f"keyint={gop}:min-keyint={gop}:repeat-headers=1"}
    out: list[bytes] = []
    for k in range(n):
        fr = av.VideoFrame.from_ndarray(_marker_img(k, w, h), format="bgr24")
        fr.pts = k
        for p in enc.encode(fr):
            out.append(bytes(p))
    for p in enc.encode(None):
        out.append(bytes(p))
    return out[:n]


def frames_from_aus(path: Path | str) -> list[bytes]:
    """Access units from a car_floor.py `*_aus.bin` (from the first SPS on)."""
    raw = Path(path).read_bytes()
    out, off = [], 0
    while off + 16 <= len(raw):
        _fidx, _tc, n = struct.unpack_from("<IdI", raw, off)
        au = raw[off + 16:off + 16 + n]
        off += 16 + n
        if out or SPS_START in au[:256]:
            out.append(au)
    return out


class FakeCar:
    def __init__(self, frames: list[bytes], *, cmd_port: int = 0, ctl_port: int = 0, fps: float = 25.0,
                 loop: bool = True, host: str = "127.0.0.1"):
        self.frames, self.fps, self.loop = frames, fps, loop
        self.cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd.bind((host, cmd_port))
        self.ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ctl.bind((host, ctl_port))
        self.cmd.settimeout(0.01)
        self.ctl.settimeout(0.01)
        self.cmd_port, self.ctl_port = self.cmd.getsockname()[1], self.ctl.getsockname()[1]
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.controls: list[tuple[float, int, int]] = []
        self.sent_at: dict[int, float] = {}               # frame index -> perf_counter of its last fragment
        self.n_sent = 0
        self.drop: set[int] = set()                       # frame indices to drop (one fragment lost)
        self._dest: tuple[str, int] | None = None
        self._last_start = 0.0
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=f, daemon=True) for f in (self._cmd_loop, self._ctl_loop, self._video_loop)]
        for th in self._threads:
            th.start()

    def _cmd_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self.cmd.recvfrom(256)
            except (socket.timeout, OSError):
                continue
            if data[:4] == b"\xa8\x8a\x20\x00" and len(data) >= 16:
                self._dest = (addr[0], struct.unpack_from("<H", data, 14)[0])
                self._last_start = time.perf_counter()

    def _ctl_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data = self.ctl.recv(64)
            except (socket.timeout, OSError):
                continue
            if len(data) == 16 and data[8] == 0x66 and data[15] == 0x99:
                self.controls.append((time.perf_counter(), data[9], data[10]))

    def _video_loop(self) -> None:
        k, period = 0, 1.0 / self.fps
        nxt = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            if self._dest is None or now - self._last_start > 3.0:
                time.sleep(0.005)
                nxt = time.perf_counter()
                continue
            if now < nxt:
                time.sleep(min(0.002, nxt - now))
                continue
            nxt += period
            if k >= len(self.frames):
                if not self.loop:
                    continue
                k = 0
            idx = self.n_sent
            frags = fragment(self.frames[k], idx, int(now * 1e6))
            if idx in self.drop:
                frags = frags[:-1] if len(frags) > 1 else []
            for f in frags:
                try:
                    self.out.sendto(f, self._dest)
                except OSError:
                    pass
            self.sent_at[idx] = time.perf_counter()
            self.n_sent += 1
            k += 1

    def close(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(1.0)
        for s in (self.cmd, self.ctl, self.out):
            s.close()

