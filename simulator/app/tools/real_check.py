"""Live checks of the RealCar path on the car (S13). Run on the car AP through car_hop:

    ./app/tools/car_probe/car_hop.ps1 -Module app.tools.real_check -Out real_latency1.json -ProbeArgs latency
    ./app/tools/car_probe/car_hop.ps1 -Module app.tools.real_check -Out real_kill1.json -ProbeArgs kill

latency: the car camera faces the laptop screen (~30 cm); the screen flips full-screen black <-> white 30 times
  at random 0.6-1.0 s intervals (OpenCV window). Frames come through RealCar (capture worker, shared memory,
  newest-only). Latency = time the frame showing the step is in the loop (get_frame returned) - flip time;
  also flip -> frame arrival (t). Includes the display's own lag (as in S13a). Saves 3 live frames (PNG).
  S13c-a: every frame also runs Pipeline.step (speed stays 0) and logs its stage row (RealCar.stage_row):
  prints the stage table p50 / p95 (rx jitter, decode, publish, wait, copy, step, send) for all / IDR / P
  frames, and per flip checks flip -> arrival + (decode + publish + wait + copy) = flip -> in loop.
  The per-frame rows go to <out>_stages.csv.
kill: the car on a stand, WHEELS OFF THE GROUND. Through the web DriveSession: 3 x (manual throttle 2 s ->
  KILL -> arm), then a 3 s autonomous race (Pipeline.step drives RealCar) -> KILL. Reports each kill's ms
  (request -> packet sent) and the session/RealCar counters; you watch the wheels stop at each "kill".
still [seconds] (S13b): the car stationary on its charger facing the board; 60 s through RealCar -> <out>.mp4,
  a PNG every 25 frames, <out>_stages.csv, rx jitter (rx - car timestamp, minus its minimum) and rc_stale.
    ./app/tools/car_probe/car_hop.ps1 -Module app.tools.real_check -Out still1.json -ProbeArgs 'still 60'
JSON -> argv[2]."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from app.real.config import RealCarConfig
from app.real.real_car import STAGE_FIELDS, RealCar, format_stage_table, stage_table
from app.training.sysid import UI


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return {}
    q = lambda p: round(xs[min(len(xs) - 1, int(p * len(xs)))], 1)   # noqa: E731
    return {"n": len(xs), "p50": q(.5), "p95": q(.95), "min": round(xs[0], 1), "max": round(xs[-1], 1)}


def latency(car: RealCar, outp: Path, flips: int = 30) -> dict:
    from app.pipeline import Pipeline
    pipe = Pipeline()
    stages: list[dict] = []
    win = "flip"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    black = np.zeros((720, 1280, 3), np.uint8)
    white = black + 255
    rec = []                       # (t_arrival, t_in_loop, luma)
    saved = 0

    def pump(dur):
        nonlocal saved
        end = time.perf_counter() + dur
        while time.perf_counter() < end:
            car.set_control(50, 0)                 # keep the control link alive (LED purple), neutral
            if not car.wait_frame(0.02):
                continue
            f = car.get_frame()
            if f is None:
                continue
            img, t, _ = f
            now = time.perf_counter()
            h, w = img.shape[:2]
            rec.append((t, now, float(img[h // 4:3 * h // 4, w // 4:3 * w // 4].mean())))
            pipe.step(img, t)                      # the race loop's work; the command stays neutral
            t_step = time.perf_counter()
            car.set_control(50, 0)
            stages.append(car.stage_row(t_step, time.perf_counter()))
            if saved < 3 and len(rec) % 40 == 0:
                cv2.imwrite(str(outp.with_name(f"{outp.stem}_live{saved}.png")), img)
                saved += 1
    cv2.imshow(win, black)
    cv2.waitKey(1)
    end = time.perf_counter() + 10
    while not car.wait_frame(0.2) and time.perf_counter() < end:
        car.set_control(50, 0)
    pump(3.0)
    flip_t, state = [], 0
    for _ in range(flips):
        state ^= 1
        cv2.imshow(win, white if state else black)
        cv2.waitKey(1)
        flip_t.append((time.perf_counter(), bool(state)))
        pump(random.uniform(0.6, 1.0))
    cv2.destroyAllWindows()
    pump(0.5)
    lum = np.array([r[2] for r in rec])
    lo, hi = np.percentile(lum, 5), np.percentile(lum, 95)
    step = 0.3 * (hi - lo)
    lat_loop, lat_rx, resid, flip_idr = [], [], [], 0
    for tf, to_white in flip_t:
        before = [r for r in rec if r[1] <= tf]
        if not before:
            continue
        base, sgn = before[-1][2], (1 if to_white else -1)
        for i, (t, tl, L) in enumerate(rec):
            if tl > tf and (L - base) * sgn > step:
                lat_loop.append((tl - tf) * 1e3)
                lat_rx.append((t - tf) * 1e3)
                s = stages[i]
                laptop = s["ms_decode"] + s["ms_publish"] + s["ms_wait"] + s["ms_copy"]
                resid.append(lat_loop[-1] - (lat_rx[-1] + laptop))     # ~0 if the stages cover the path
                flip_idr += s["cap_idr"]
                break
    tab = stage_table(stages)
    print(format_stage_table(tab))
    with open(outp.with_name(f"{outp.stem}_stages.csv"), "w", encoding="utf-8") as fh:
        fh.write(",".join(STAGE_FIELDS) + "\n")
        for s in stages:
            fh.write(",".join(str(s[k]) for k in STAGE_FIELDS) + "\n")
    return {"flip_to_frame_in_loop_ms": stats(lat_loop), "flip_to_frame_arrival_ms": stats(lat_rx),
            "stage_sum_residual_ms": stats(resid), "flips_on_idr": flip_idr, "stages": tab,
            "frames": len(rec), "luma_lo_hi": [round(lo), round(hi)]}


def _beep(n: int) -> None:
    """Operator cue (S13b): the laptop is offline on the car AP, so sound is the only signal. Blocks ~0.5 s per
    beep: never call it inside a frame loop."""
    try:
        import winsound
        for _ in range(n):
            winsound.Beep(1500, 350)
            time.sleep(0.15)
    except (ImportError, RuntimeError):
        pass


def still(car: RealCar, outp: Path, dur: float = 60.0, png_every: int = 25) -> dict:
    """S13b: car stationary (on its charger) facing the board. Records every frame through RealCar to
    <out>.mp4 (720p, 25 fps: S13d's still clip), a PNG every `png_every` frames (geometry / hood / exposure),
    the stage rows (<out>_stages.csv) and the stale-gate counter: on a healthy link rc_stale stays 0 and
    rx_cts - min(rx_cts) stays far below the 150 ms gate."""
    from app.pipeline import Pipeline
    pipe = Pipeline()
    stages: list[dict] = []
    vw = None
    n = saved = 0
    end = time.perf_counter() + 10
    while not car.wait_frame(0.2) and time.perf_counter() < end:
        car.set_control(50, 0)
    _beep(1)                                       # recording starts (operator cue; outside the frame loop)
    end = time.perf_counter() + dur
    while time.perf_counter() < end:
        car.set_control(50, 0)
        if not car.wait_frame(0.02):
            continue
        f = car.get_frame()
        if f is None:
            continue
        img, t, _ = f
        if vw is None:
            h, w = img.shape[:2]
            vw = cv2.VideoWriter(str(outp.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
        vw.write(img)
        pipe.step(img, t)
        t_step = time.perf_counter()
        car.set_control(50, 0)
        stages.append(car.stage_row(t_step, time.perf_counter()))
        if n % png_every == 0:
            cv2.imwrite(str(outp.with_name(f"{outp.stem}_f{saved:03d}.png")), img)
            saved += 1
        n += 1
    _beep(3)                                       # recording done
    if vw is not None:
        vw.release()
    with open(outp.with_name(f"{outp.stem}_stages.csv"), "w", encoding="utf-8") as fh:
        fh.write(",".join(STAGE_FIELDS) + "\n")
        for s in stages:
            fh.write(",".join(str(s[k]) for k in STAGE_FIELDS) + "\n")
    jit = [s["rx_cts_ms"] for s in stages]
    m = min(jit) if jit else 0.0
    tab = stage_table(stages)
    print(format_stage_table(tab))
    return {"frames": n, "fps": round(n / dur, 2), "pngs": saved, "stages": tab,
            "rx_jitter_ms": stats([x - m for x in jit]),
            "rx_jitter_over_100ms": sum(x - m > 100 for x in jit)}


def kill(car: RealCar, ui: UI) -> dict:
    from app.pipeline import Pipeline
    from app.web.session import DriveSession, SessionConfig

    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, realtime=False), truth=car.stats).start()
    kills = []
    try:
        ui.show("Wheels up!", "car on a stand, wheels in the air", "Put the car on a stand. Wheels in the air.")
        time.sleep(6.0)
        for k in range(1, 4):
            ui.show(f"Manual {k} of 3", "wheels spin, then KILL", f"Manual drive {k}. Wheels spin, then kill.")
            time.sleep(2.0)
            s.manual()
            end = time.perf_counter() + 2.0
            while time.perf_counter() < end:
                s.joystick(50 + 15 * (k - 2), 40)
                time.sleep(0.03)
            ui.show("KILL", "wheels must stop now")
            kills.append({"what": f"manual{k}", "kill_ms": round(s.kill("real_check"), 2), "ch_after": list(car.channels)})
            time.sleep(1.5)
            s.arm()
        ui.show("Race 3 seconds", "pipeline drives the car, then KILL", "Race mode for three seconds. Then kill.")
        time.sleep(3.0)
        s.start_race()
        time.sleep(3.0)
        ui.show("KILL", "wheels must stop now")
        kills.append({"what": "race", "kill_ms": round(s.kill("real_check"), 2), "ch_after": list(car.channels)})
        time.sleep(1.5)
        snap = s.snapshot()
    finally:
        s.close()
        ui.show("Done", "", "Done.")
    return {"kills": kills, "session": {k: snap[k] for k in ("errors", "fps", "proc_ms", "frame") if k in snap},
            "realcar": {k: v for k, v in snap.items() if k.startswith("rc_")}}


def main() -> None:
    gw, outp = sys.argv[1], Path(sys.argv[2])
    what = sys.argv[3] if len(sys.argv) > 3 else "latency"
    if what not in ("latency", "kill", "still"):
        sys.exit(f"unknown mode {what!r}: latency | kill | still [seconds]")
    car = RealCar(RealCarConfig.from_yaml(car_ip=gw))
    ui = UI(what == "kill")
    try:
        if what == "still":
            res = still(car, outp, float(sys.argv[4]) if len(sys.argv) > 4 else 60.0)
        else:
            res = latency(car, outp) if what == "latency" else kill(car, ui)
    finally:
        car.stop()
        ui.close()
    res["realcar_stats"] = {k: v for k, v in car.stats().items()}
    outp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
