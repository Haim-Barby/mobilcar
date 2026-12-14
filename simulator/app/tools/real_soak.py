"""Soak + latency check of the RealCar video path without the car (S13).

    python -m app.tools.real_soak [--aus data/raw/s13a/car_floor1_aus.bin | --synthetic] [--seconds 75]

A `FakeCar` on localhost streams the frames (a car_floor.py recording, or synthetic frames that carry their
own index) in the car's UDP format at 25 fps. `RealCar` receives them through the capture worker; the main
loop does what the race loop does: wait_frame -> get_frame -> real pixel reads (Pipeline.step on every
frame, plus a kept 160x90 copy so the heap keeps churning). Reports frames, drops, worker restarts and the
delay the laptop side adds: last UDP fragment sent -> frame returned by get_frame (reassembly + decode +
shared memory + wait), p50 / p95 / max, and the decoder hold-back (sent frames not yet delivered).
With --synthetic every delivered image is checked against its index (stale or misordered = error).
JSON -> --out (default prints only).

Latest-frame audit (S13c-a):
    python -m app.tools.real_soak --seconds 60 --stall 5,1.0 --cpu-load 6
`--stall EVERY,DUR` freezes the capture worker for DUR s every EVERY s (the socket keeps filling, as after a
CPU or GC stall), `--cpu-load N` runs N busy processes. The fake car stamps each frame with the laptop clock,
so the frame age is measured from the car timestamp (not the arrival time, which a kernel backlog would
hide). Pass: after every stall the age is back to <= 2 frames (80 ms) within 0.5 s. Also prints the stage
table (decode / publish / wait / copy / step / send, IDR vs. P)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np

from app.pipeline import Pipeline
from app.real.config import CommandMap, LinkConfig, RealCarConfig
from app.real.fake_car import FakeCar, frames_from_aus, read_marker, synthetic_frames
from app.real.real_car import RealCar, format_stage_table, rx_minus_cts_ms, stage_table

FRESH_MS = 80.0          # 2 frames at 25 fps
RECOVER_S = 0.5


def _burn(stop) -> None:   # pragma: no cover  (child process)
    x = 0
    while not stop.is_set():
        for _ in range(100000):
            x = (x * 31 + 7) % 1000003


def stall_recovery(reads: list[tuple[float, float]], gap_s: float) -> list[float]:
    """reads = [(t_read s, car-timestamp age ms)]; for every gap > gap_s between reads (a stall), seconds from
    the first read after it to the first read with age <= FRESH_MS (inf if never)."""
    out = []
    for i in range(1, len(reads)):
        if reads[i][0] - reads[i - 1][0] <= gap_s:
            continue
        t0 = reads[i][0]
        fresh = next((t for t, age in reads[i:] if age <= FRESH_MS), None)
        out.append(float("inf") if fresh is None else round(fresh - t0, 3))
    return out


def q(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 2) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aus", type=Path, default=Path("data/raw/s13a/car_floor1_aus.bin"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seconds", type=float, default=75.0)
    ap.add_argument("--video-port", type=int, default=31234)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stall", type=str, default="", help="EVERY,DUR seconds: freeze the capture worker")
    ap.add_argument("--cpu-load", type=int, default=0, help="busy processes during the soak")
    ap.add_argument("--low-delay", action="store_true", help="decoder AV_CODEC_FLAG_LOW_DELAY (A/B)")
    a = ap.parse_args()
    opts = {"low_delay": a.low_delay}
    if a.stall:
        every, dur = (float(v) for v in a.stall.split(","))
        opts["stall"] = (every, dur)
    burn_stop = mp.get_context("spawn").Event()
    burners = [mp.get_context("spawn").Process(target=_burn, args=(burn_stop,), daemon=True) for _ in range(a.cpu_load)]
    for b in burners:
        b.start()
    frames = synthetic_frames(250, 1280, 720) if a.synthetic else frames_from_aus(a.aus)
    fake = FakeCar(frames, loop=True)
    cfg = RealCarConfig(LinkConfig(car_ip="127.0.0.1", car_cmd_port=fake.cmd_port, local_cmd_port=0,
                                   car_ctl_port=fake.ctl_port, video_port=a.video_port), CommandMap())
    car = RealCar(cfg, capture_opts=opts)
    pipe = Pipeline()
    lat, step_ms, kept, bad_marker, holdback = [], [], [], 0, []
    stages, reads = [], []
    n = 0
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < a.seconds:
            if not car.wait_frame(0.5):
                continue
            f = car.get_frame()
            if f is None:
                continue
            img, t, idx = f
            now = time.perf_counter()
            if idx in fake.sent_at:
                lat.append((now - fake.sent_at[idx]) * 1e3)
            holdback.append(fake.n_sent - 1 - idx)
            if a.synthetic and read_marker(img) != idx % len(frames):
                bad_marker += 1
            w0 = time.perf_counter()
            r = pipe.step(img, t)
            t_step = time.perf_counter()
            car.set_control(r.cmd.wheel, 0.0)              # exercise the control path; speed 0 on the bench
            stages.append(car.stage_row(t_step, time.perf_counter()))
            m = car.frame_meta                             # fake car: cts = laptop us at send
            reads.append((m["t_read"], rx_minus_cts_ms({**m, "t_rx": m["t_read"]})))
            step_ms.append((t_step - w0) * 1e3)
            kept.append(cv2.resize(img, (160, 90)).astype(np.float32))
            n += 1
    finally:
        st = car.stats()
        car.stop()
        fake.close()
        burn_stop.set()
        for b in burners:
            b.join(2.0)
    wall = time.perf_counter() - t0
    rec = stall_recovery(reads, max(0.2, 0.5 * opts["stall"][1]) if "stall" in opts else 0.2)
    ages = [age for _, age in reads]
    tab = stage_table(stages)
    print(format_stage_table(tab))
    out = {"source": "synthetic 1280x720" if a.synthetic else str(a.aus), "seconds": round(wall, 1),
           "frames_sent": fake.n_sent, "frames_got": n, "fps_got": round(n / wall, 2),
           "added_ms": {"p50": q(lat, .5), "p95": q(lat, .95), "max": q(lat, 1.0)},
           "holdback_frames": {"p50": q(holdback, .5), "max": max(holdback) if holdback else None},
           "pipeline_ms": {"p50": q(step_ms, .5), "p95": q(step_ms, .95)},
           "bad_marker": bad_marker if a.synthetic else None, "controls_received": len(fake.controls),
           "opts": {k: v for k, v in opts.items()}, "cpu_load": a.cpu_load,
           "cts_age_ms": {"p50": q(ages, .5), "p95": q(ages, .95), "max": q(ages, 1.0)},
           "stall_recovery_s": rec, "stall_pass": all(x <= RECOVER_S for x in rec), "stages": tab,
           **{k: v for k, v in st.items() if k in ("rc_dropped", "rc_age_p50_ms", "rc_age_p95_ms", "rc_decoded",
                                                  "rc_incomplete", "rc_late", "rc_decode_errors", "rc_skipped",
                                                  "rc_rcvbuf", "rc_stalls", "rc_stale", "rc_worker_restarts", "rc_send_errors")}}
    print(json.dumps({k: v for k, v in out.items() if k != "stages"}, indent=1))   # the table is printed above
    if a.out:
        a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
