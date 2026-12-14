"""Wire protocol of the real car (S13a findings, docs/assets/real_car_findings.md §2-§4).

Session / video start (UDP 23459): `a8 8a` magic, command u16 LE, payload length u32 LE, payload.
  0x21 open, 0x20 "stream video to my UDP port" (payload ends with the port, u16 LE); re-sent at 1 Hz.
Video (car -> laptop, UDP 1234 by default): 32-byte header + one fragment of one H.264 Annex-B frame.
Control (laptop -> car, UDP 23458): 16 bytes, CH1 steer (> 0x80 right), CH2 throttle (> 0x80 forward),
  XOR checksum of bytes 9-13; neutral = 0x80. The car stops ~1 s after the last packet.

Everything here is pure (no sockets), so it is unit-tested without the car.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

NEUTRAL = 0x80
VIDEO_MAGIC = b"\xc6\x6c\xa5\x5a"
HEADER_LEN = 32
FRAG_LEN = 1440
SPS_START = b"\x00\x00\x00\x01\x67"


def open_packet() -> bytes:
    return bytes.fromhex("a88a210006000000010000000000")


def video_start_packet(video_port: int = 1234) -> bytes:
    return bytes.fromhex("a88a20000800000001000200") + struct.pack("<HH", 0, video_port)


def control_packet(ch1: int, ch2: int) -> bytes:
    """16-byte control packet. Channels are clamped to 0..255. Reverse (CH2 < 0x80) is allowed
    here on purpose (probes); `RealCar` never asks for it (see `CommandMap`)."""
    ch1, ch2 = max(0, min(255, int(ch1))), max(0, min(255, int(ch2)))
    ch3, b12, b13 = NEUTRAL, 0, 0
    return bytes([0xCA, 0x47, 0xD5, 0, 0, 0, 0, 0, 0x66, ch1, ch2, ch3, b12, b13,
                  ch1 ^ ch2 ^ ch3 ^ b12 ^ b13, 0x99])


NEUTRAL_PACKET = control_packet(NEUTRAL, NEUTRAL)


@dataclass(frozen=True)
class FragHeader:
    frame_len: int
    frame_idx: int
    car_ts_us: int
    n_frags: int
    frag_idx: int
    frag_off: int
    frag_len: int


def parse_header(data: bytes) -> FragHeader | None:
    if len(data) < HEADER_LEN or data[:4] != VIDEO_MAGIC:
        return None
    flen, fidx, cts = struct.unpack_from("<III", data, 4)
    nfr, fri = struct.unpack_from("<HH", data, 20)
    foff, fl = struct.unpack_from("<II", data, 24)
    if fl > len(data) - HEADER_LEN or foff + fl > flen:
        return None
    return FragHeader(flen, fidx, cts, nfr, fri, foff, fl)


def fragment(frame: bytes, frame_idx: int, car_ts_us: int) -> list[bytes]:
    """Split one encoded frame into car-format UDP payloads (used by the fake car in tests)."""
    n = max(1, -(-len(frame) // FRAG_LEN))
    out = []
    for k in range(n):
        part = frame[k * FRAG_LEN:(k + 1) * FRAG_LEN]
        out.append(VIDEO_MAGIC + struct.pack("<III", len(frame), frame_idx, car_ts_us & 0xFFFFFFFF)
                   + struct.pack("<HHHH", 0, 0, n, k) + struct.pack("<II", k * FRAG_LEN, len(part)) + part)
    return out


class Reassembler:
    """Fragments -> complete frames. A frame is complete when its fragment lengths add up to the
    frame length. Frames older than the newest completed one are dropped (never delivered late);
    stale partial frames are discarded and counted as `incomplete`."""

    def __init__(self, keep: int = 8):
        self.keep = keep
        self.parts: dict[int, dict[int, bytes]] = {}
        self.last_done = -1
        self.incomplete = 0
        self.late = 0

    def push(self, data: bytes) -> tuple[int, int, bytes] | None:
        """Returns (frame_idx, car_ts_us, frame) when `data` completes a frame, else None."""
        h = parse_header(data)
        if h is None:
            return None
        if h.frame_idx <= self.last_done:
            if h.frame_idx < self.last_done - 1000:      # index restarted (car rebooted): start over
                self.reset()
            else:
                self.late += 1
                return None
        p = self.parts.setdefault(h.frame_idx, {})
        p[h.frag_off] = data[HEADER_LEN:HEADER_LEN + h.frag_len]
        if sum(map(len, p.values())) != h.frame_len:
            if len(self.parts) > self.keep:              # drop the oldest partial frame
                old = min(self.parts)
                del self.parts[old]
                self.incomplete += 1
            return None
        frame = b"".join(p[k] for k in sorted(p))
        del self.parts[h.frame_idx]
        for k in [k for k in self.parts if k < h.frame_idx]:   # older partials can no longer be shown
            del self.parts[k]
            self.incomplete += 1
        self.last_done = h.frame_idx
        return h.frame_idx, h.car_ts_us, frame

    def reset(self) -> None:
        self.parts.clear()
        self.last_done = -1
