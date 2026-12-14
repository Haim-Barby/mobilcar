"""S13a failsafe probe: neutral 3 s, throttle +20 for 2 s (1 beep), 8 s with NO control packets, neutral (long beep).
Logs video frame arrival times (video keeps running without control). JSON -> argv[2]. Laptop sound must be on."""
import json, os, select, socket, struct, sys, time, winsound

gw = sys.argv[1]; outp = sys.argv[2]
H20 = bytes.fromhex("a88a200008000000010002000000d204")
H21 = bytes.fromhex("a88a210006000000010000000000")

def ctrl(ch1=0x80, ch2=0x80):
    ch3, b12, b13 = 0x80, 0, 0
    return bytes([0xca, 0x47, 0xd5, 0, 0, 0, 0, 0, 0x66, ch1, ch2, ch3, b12, b13, ch1 ^ ch2 ^ ch3 ^ b12 ^ b13, 0x99])

cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); cmd.bind(("0.0.0.0", 23459))
ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); ctl.bind(("0.0.0.0", 0))
vid = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); vid.bind(("0.0.0.0", 1234))
vid.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
cmd.sendto(H21, (gw, 23459)); cmd.sendto(H20, (gw, 23459))

# schedule: (label, beeps, ch1, ch2, seconds, send_ctl)
N = (0x80, 0x80)
steps = [("warmup", 0, *N, 3, True), ("throttle_fwd20", 1, 0x80, 0x94, 2, True), ("step5_SILENT", 0, *N, 8, False), ("after", 0, *N, 2, True)]

t0 = time.perf_counter()
log, frames = [], {}   # frame idx -> (first_arrival, last_arrival, car_ts_us)
next_h = t0 + 1.0
for label, beeps, c1, c2, dur, send in steps:
    for _ in range(beeps):
        winsound.Beep(1500, 150); time.sleep(0.12)
    ts = time.perf_counter(); log.append({"label": label, "t": round(ts - t0, 3), "ch1": c1, "ch2": c2, "send": send})
    pkt = ctrl(c1, c2); next_ctl = ts
    while time.perf_counter() - ts < dur:
        now = time.perf_counter()
        if send and now >= next_ctl:
            ctl.sendto(pkt, (gw, 23458)); next_ctl += 0.05
        if now >= next_h:
            cmd.sendto(H20, (gw, 23459)); next_h += 1.0
        r, _, _ = select.select([vid, cmd], [], [], 0.005)
        for s in r:
            data, _ = s.recvfrom(65535)
            if s is vid and data[:4] == bytes.fromhex("c66ca55a"):
                fidx, cts = struct.unpack("<II", data[8:16])
                a = time.perf_counter() - t0
                f = frames.setdefault(fidx, [a, a, cts]); f[1] = a
winsound.Beep(800, 900)
ctl.sendto(ctrl(), (gw, 23458))

arr = sorted(frames.items())
gaps = sorted(b[1][1] - a[1][1] for a, b in zip(arr, arr[1:]))
def pct(xs, q): return round(xs[min(len(xs) - 1, int(q * len(xs)))] * 1000, 1) if xs else None
silent = next(x for x in log if x["label"] == "step5_SILENT")
in_silent = [i for i, f in arr if silent["t"] <= f[1] < silent["t"] + 6]
out = {"steps": log, "frames": len(arr), "idx_span": [arr[0][0], arr[-1][0]] if arr else None,
       "arrival_fps": round((len(arr) - 1) / (arr[-1][1][1] - arr[0][1][1]), 2) if len(arr) > 2 else 0,
       "arrival_gap_ms": {"p50": pct(gaps, .5), "p95": pct(gaps, .95), "p99": pct(gaps, .99), "max": pct(gaps, 1)},
       "frames_during_silent": len(in_silent)}
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps(out))


