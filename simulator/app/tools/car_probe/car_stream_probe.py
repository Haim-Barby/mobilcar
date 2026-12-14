"""S13b: probe the unexplained field of the 0x20 "start video" packet (payload `0100 FFFF 0000 <port>`, the app
sends FFFF = 2). For each value: 0x21 open, then 0x20 with that field at 1 Hz for DUR s; the car's replies, and
from the stream: resolution (decoded first IDR), fps (car timestamps), bit rate, GOP, frame sizes. The car is
stationary (no control packets). Ends with a read-only look at Telnet (port 23): the banner, no login.
    ./app/tools/car_probe/car_hop.ps1 -Probe car_stream_probe.py -Out stream_probe.json [-ProbeArgs '2,1,3,0']
argv: gw, out.json, [comma-separated field values, default 2,1,3,0]."""
from __future__ import annotations

import json
import socket
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from app.real.protocol import Reassembler, open_packet  # noqa: E402

CMD_PORT, VIDEO_PORT, DUR = 23459, 1234, 8.0


def start_packet(field: int, port: int = VIDEO_PORT) -> bytes:
    return bytes.fromhex("a88a2000080000000100") + struct.pack("<HHH", field, 0, port)


def nal_types(frame: bytes) -> list[int]:
    out, i = [], frame.find(b"\x00\x00\x01")
    while i >= 0:
        out.append(frame[i + 3] & 0x1F)
        i = frame.find(b"\x00\x00\x01", i + 3)
    return out


def resolution(frame: bytes):
    import av
    ctx = av.CodecContext.create("h264", "r")
    ctx.thread_count = 1
    try:
        for fr in ctx.decode(av.Packet(frame)):
            return [fr.width, fr.height]
    except Exception as e:                            # noqa: BLE001
        return f"decode error {e}"
    return None


def run(gw: str, field: int, cmd: socket.socket, vid: socket.socket) -> dict:
    car = (gw, CMD_PORT)
    replies, frames = [], []
    re = Reassembler()
    cmd.sendto(open_packet(), car)
    t0 = time.perf_counter()
    next_start = 0.0
    while time.perf_counter() - t0 < DUR:
        now = time.perf_counter()
        if now >= next_start:
            cmd.sendto(start_packet(field), car)
            next_start = now + 1.0
        try:
            while True:
                data, _ = cmd.recvfrom(2048)
                replies.append(data.hex())
        except (BlockingIOError, socket.timeout):
            pass
        try:
            data, _ = vid.recvfrom(65536)
        except (BlockingIOError, socket.timeout):
            continue
        r = re.push(data)
        if r:
            frames.append((time.perf_counter() - t0, r[0], r[1], r[2]))
    res: dict = {"field": field, "replies": sorted(set(replies)), "frames": len(frames),
                 "incomplete": re.incomplete, "first_frame_s": round(frames[0][0], 2) if frames else None}
    if len(frames) > 10:
        f = frames[len(frames) // 4:]                 # skip the switch-over
        cts = [x[2] for x in f]
        span = ((cts[-1] - cts[0]) % (1 << 32)) / 1e6
        idr = [x for x in f if 5 in nal_types(x[3])]
        sizes = sorted(len(x[3]) for x in f)
        res.update({"fps_car_ts": round((len(f) - 1) / span, 2) if span else None,
                    "kbit_s": round(sum(sizes) * 8 / span / 1e3) if span else None,
                    "gop": sorted({b[1] - a[1] for a, b in zip(idr, idr[1:])}),
                    "idr_kB": round(sum(len(x[3]) for x in idr) / max(1, len(idr)) / 1e3, 1),
                    "p50_kB": round(sizes[len(sizes) // 2] / 1e3, 1),
                    "resolution": resolution(idr[0][3]) if idr else None})
    return res


def telnet_banner(gw: str) -> str:
    try:
        with socket.create_connection((gw, 23), timeout=2) as s:
            s.settimeout(2)
            data = b""
            try:
                while len(data) < 4096:
                    chunk = s.recv(1024)
                    if not chunk:
                        break
                    data += chunk
            except socket.timeout:
                pass
            return data.decode("latin-1", "replace")
    except OSError as e:
        return f"no connection: {e}"


def main() -> None:
    gw, outp = sys.argv[1], Path(sys.argv[2])
    fields = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "2,1,3,0").split(",")]
    cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cmd.bind(("", CMD_PORT))
    cmd.setblocking(False)
    vid = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vid.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
    vid.bind(("", VIDEO_PORT))
    vid.settimeout(0.05)
    out = {"runs": []}
    try:
        for fld in fields:
            r = run(gw, fld, cmd, vid)
            print(json.dumps(r), flush=True)
            out["runs"].append(r)
        r = run(gw, 2, cmd, vid)                      # back to the app's value: the car must stream as before
        out["restore_2"] = r
        print(json.dumps(r), flush=True)
    finally:
        cmd.close()
        vid.close()
    out["telnet_banner"] = telnet_banner(gw)
    print("telnet:", repr(out["telnet_banner"][:500]))
    outp.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
