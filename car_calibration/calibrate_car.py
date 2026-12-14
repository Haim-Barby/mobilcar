"""Calibrate ONE car to THIS Mac from zero: timing and steering, measured, not assumed.

Every number the controller uses for the real car (latency_s 0.55, straight 0x75,
lock 19 deg / 13 cm) came from another team's report or from fits on old recordings.
This tool measures them on your car, with your Mac, over your WiFi, and saves them per
car, so the same test on a friend's car gives numbers you can put side by side.

Stages (run them in this order; each saves car_calibration/results/<car>/<stage>.json):

  camera   camera delay: the Mac screen flashes black/white, the car's camera looks at
           the screen, the tool times flash -> frame arrives. The car does NOT drive.
  center   straight byte: the car drives short straight segments at different steering
           bytes; the camera yaw rate (image shift of the top band) is 0 at the byte
           that really drives straight. The car DRIVES (short, slow).
  delay    steering delay: while driving slowly, the steering steps straight <-> lock;
           the tool times command sent -> the camera sees the car start turning.
           That is servo + camera delay = what latency_s has to cover. The car DRIVES.
  circle   steering curve: circles at several bytes; type the circle diameter you
           measured (tape); the camera yaw rate fills in bytes you skip. The car DRIVES.
  speed    throttle -> speed: drives straight N seconds; type the distance. The car DRIVES.
  report   everything measured for that car + the config values it implies;
           --write config/real_car_calibrated.json makes a config from --base with them.
  compare  two or more cars side by side:  compare mine friend

  all      camera, center, delay, circle, report one after the other (Enter between).

usage (Mac on the car's WiFi; Ctrl+C at any time = straight + stop):
    .venv/bin/python car_calibration/calibrate_car.py camera --car main
    .venv/bin/python car_calibration/calibrate_car.py center --car main
    .venv/bin/python car_calibration/calibrate_car.py delay  --car main
    .venv/bin/python car_calibration/calibrate_car.py circle --car main
    .venv/bin/python car_calibration/calibrate_car.py report --car main --write config/real_car_calibrated.json
    .venv/bin/python car_calibration/calibrate_car.py compare mine friend

Floor: the camera stages that drive need something with texture in the top part of the
picture (room, furniture, the track board seen from its edge). A blank wall in front of
the car = no yaw signal; the tool says so (low "match" quality).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import signal
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mobilcar.car_link import build_packet   # noqa: E402
from mobilcar.config import load_config      # noqa: E402
from mobilcar.stream import open_capture     # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "real_car_slow_v11.json"   # stream settings the car drives with
CALIB_DIR = ROOT / "car_calibration" / "results"
STOP = 0x80
FALLBACK_STRAIGHT = 0x75
# demo 5-9 locks first (what the demos really send), then demo 4's, then gentler bytes (bigger circles)
CIRCLE_BYTES = "0x01,0xE0,0x20,0xC0,0x40,0xB0,0x58,0x98"
WORK_W, WORK_H = 640, 360
TOP_BAND = 0.40          # yaw from the top 40 % of the picture: far away = shifts by yaw only
MIN_MATCH = 0.04
FFMPEG_LOW_DELAY = ("-fflags nobuffer -flags low_delay -probesize 32 -analyzeduration 0 "
                    "-rtsp_transport udp -max_delay 0 -reorder_queue_size 0")         # phase-correlation response below this = no texture, sample dropped


# ----------------------------------------------------------------------------- stream
class Camera(threading.Thread):
    """Reads every frame (no buffer builds up) and keeps per frame:
    t (Mac perf_counter at arrival), brightness of the middle, dx (horizontal shift of
    the top band vs the previous frame, px at 640 wide) and the match quality."""

    def __init__(self, cfg, url: str):
        super().__init__(daemon=True)
        self.cfg, self.url = cfg, url
        self.samples: list[tuple[float, float, float, float]] = []
        self.lock = threading.Lock()
        self.running = True
        self.last_t = 0.0
        self.error = ""

    reader = "opencv"          # or "ffmpeg": an ffmpeg process pipes raw frames (no OpenCV buffering)
    ffmpeg_args: list[str] = []

    def _frames_opencv(self):
        cap = open_capture(self.url, self.cfg)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            self.error = f"cannot open {self.url} (is the Mac on the car's WiFi?)"
            return
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    self.error = "stream dropped"
                    return
                yield frame
        finally:
            cap.release()

    def _frames_ffmpeg(self):
        import subprocess
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *self.ffmpeg_args, "-i", self.url,
               "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WORK_W}x{WORK_H}", "-"]
        print("reader:", " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)
        size = WORK_W * WORK_H * 3
        try:
            while self.running:
                buf = bytearray()
                while len(buf) < size:
                    chunk = proc.stdout.read(size - len(buf))
                    if not chunk:
                        self.error = "ffmpeg stream ended (is the Mac on the car's WiFi?)"
                        return
                    buf += chunk
                yield np.frombuffer(bytes(buf), np.uint8).reshape(WORK_H, WORK_W, 3)
        finally:
            proc.kill()

    def run(self) -> None:
        frames = self._frames_ffmpeg() if self.reader == "ffmpeg" else self._frames_opencv()
        prev, win = None, None
        for frame in frames:
            t = time.perf_counter()
            small = frame if frame.shape[:2] == (WORK_H, WORK_W) else cv2.resize(
                frame, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            bright = float(gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean())
            band = gray[: int(h * TOP_BAND)].astype(np.float32)
            if win is None:
                win = cv2.createHanningWindow((band.shape[1], band.shape[0]), cv2.CV_32F)
            dx, resp = 0.0, 0.0
            if prev is not None:
                (dx, _dy), resp = cv2.phaseCorrelate(prev, band, win)
            prev = band
            with self.lock:
                self.samples.append((t, bright, float(dx), float(resp)))
            self.last_t = t

    def wait_first(self, timeout: float = 15.0) -> None:
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self.error:
                sys.exit(self.error)
            if len(self.samples) >= 5:
                return
            time.sleep(0.05)
        sys.exit("no frames from the camera (is the Mac on the car's WiFi?)")

    def fps(self) -> float:
        with self.lock:
            ts = [s[0] for s in self.samples]
        if len(ts) < 10:
            return 25.0
        return (len(ts) - 1) / (ts[-1] - ts[0])

    def snapshot(self) -> np.ndarray:
        with self.lock:
            return np.array(self.samples, dtype=np.float64).reshape(-1, 4)

    def stop(self) -> None:
        self.running = False


# ----------------------------------------------------------------------------- car
class Car:
    """Sends (steering, throttle) bytes 20x/s; logs every change with its send time.
    Watchdog: no camera frame for 0.5 s while driving -> throttle stop."""

    def __init__(self, cfg, cam: Camera | None):
        self.addr = (cfg.car.ip, cfg.car.port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cam = cam
        self.steer, self.throttle = FALLBACK_STRAIGHT, STOP
        self.log: list[tuple[float, int, int]] = []
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._beat, daemon=True).start()

    def set(self, steer: int, throttle: int) -> float:
        with self.lock:
            self.steer, self.throttle = int(steer), int(throttle)
            t = self._send()
            self.log.append((t, self.steer, self.throttle))
        return t

    def _send(self) -> float:
        thr = self.throttle
        if self.cam is not None and thr != STOP and time.perf_counter() - self.cam.last_t > 0.5:
            thr = STOP
        self.sock.sendto(build_packet(self.steer, thr), self.addr)
        return time.perf_counter()

    def _beat(self) -> None:
        while self.running:
            with self.lock:
                self._send()
            time.sleep(0.05)

    def hold(self, seconds: float) -> None:
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            time.sleep(0.01)

    def stop(self) -> None:
        self.running = False
        for _ in range(10):
            self.sock.sendto(build_packet(self.steer, STOP), self.addr)
            time.sleep(0.03)
        for _ in range(10):
            self.sock.sendto(build_packet(FALLBACK_STRAIGHT, STOP), self.addr)
            time.sleep(0.03)
        self.sock.close()


# ----------------------------------------------------------------------------- helpers
def car_dir(car: str) -> Path:
    d = CALIB_DIR / car
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(car: str, stage: str, result: dict, raw: dict[str, list] | None = None) -> None:
    d = car_dir(car)
    result = {"stage": stage, "car": car, "measured_at": datetime.now().isoformat(timespec="seconds"),
              **result}
    (d / f"{stage}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name, rows in (raw or {}).items():
        with open(d / f"{stage}_{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
    print(f"\nsaved {d / (stage + '.json')}")


def load(car: str, stage: str) -> dict | None:
    p = CALIB_DIR / car / f"{stage}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def straight_byte(car: str) -> int:
    c = load(car, "center")
    return int(round(c["straight_byte"])) if c and c.get("straight_byte") is not None else FALLBACK_STRAIGHT


def parse_bytes(text: str) -> list[int]:
    return [int(x, 0) for x in text.split(",") if x.strip()]


def ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def ask_cm(prompt: str, default: float | None = None) -> float | None:
    """A length in cm; Enter = default (None = skip). Asks again on a typo."""
    while True:
        t = ask(prompt).strip().replace(",", ".")
        if not t:
            return default
        try:
            v = float(t)
            if v > 0:
                return v
        except ValueError:
            pass
        print("   רק מספר בסנטימטרים, למשל 26 או 24.5 (Enter = דלג)")


def yaw_rate(samples: np.ndarray, fps: float):
    """(t_mid, rate px/s) per frame pair with enough texture. Rate = dx * camera fps:
    the camera takes frames at a fixed rate, the WiFi only jitters their arrival."""
    t, dx, resp = samples[:, 0], samples[:, 2], samples[:, 3]
    tm = (t[1:] + t[:-1]) / 2.0
    ok = resp[1:] >= MIN_MATCH
    return tm[ok], dx[1:][ok] * fps, float(np.mean(ok)) if len(ok) else 0.0


def window_median(tm, rate, t0, t1):
    sel = (tm >= t0) & (tm <= t1)
    return (float(np.median(rate[sel])), int(sel.sum())) if sel.any() else (float("nan"), 0)


def stream_cfg(args):
    cfg = load_config(args.config)
    url = getattr(args, "url", None) or cfg.video.rtsp_url
    opts = getattr(args, "ffmpeg", None)
    if opts:                                  # e.g. "rtsp_transport;udp|fflags;nobuffer"
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts
        cfg.stream.low_delay = True           # open with the FFMPEG backend
    if getattr(args, "no_low_delay", False):
        cfg.stream.low_delay = False
    return cfg, url


def start_camera(args):
    cfg, url = stream_cfg(args)
    cam = Camera(cfg, url)
    if getattr(args, "reader", "opencv") == "ffmpeg":
        cam.reader = "ffmpeg"
        cam.ffmpeg_args = (getattr(args, "ffmpeg_args", None) or FFMPEG_LOW_DELAY).split()
    cam.start()
    print(f"opening {url} ...")
    cam.wait_first()
    time.sleep(1.0)
    print(f"camera: {cam.fps():.1f} fps")
    return cfg, cam


# ----------------------------------------------------------------------------- camera
def stage_camera(args) -> None:
    print("\n=== שלב 1: השהיית מצלמה  (הרכב לא נוסע) ===\n"
          "החזק את הרכב 15-30 ס\"מ מול מסך המק, המצלמה מסתכלת על המסך.\n"
          "המסך צריך למלא את רוב התמונה. עדיף אור חדר חלש.\n"
          f"המסך יהבהב שחור/לבן כ-{args.seconds:.0f} שניות ויסתיים לבד. אין מה להקליד.")
    ask("Enter = התחל ")
    _cfg, cam = start_camera(args)
    name = "calibrate camera"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    white = np.full((720, 1280, 3), 255, np.uint8)
    black = np.zeros_like(white)
    flips: list[tuple[float, int]] = []
    state = 0
    t_end = time.perf_counter() + args.seconds
    next_flip = time.perf_counter() + 1.0
    while time.perf_counter() < t_end:
        now = time.perf_counter()
        if now >= next_flip:
            state ^= 1
            cv2.imshow(name, white if state else black)
            cv2.waitKey(1)
            flips.append((time.perf_counter(), state))
            next_flip = now + random.uniform(0.6, 1.0)     # random: no lock-in with the frame rate
        elif cv2.waitKey(5) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    time.sleep(1.5)                                        # late frames of the last flash
    cam.stop()
    s = cam.snapshot()
    t, b = s[:, 0], s[:, 1]
    lo, hi = np.percentile(b, 10), np.percentile(b, 90)
    if hi - lo < 25:
        sys.exit(f"the camera hardly saw the flashes (brightness {lo:.0f}..{hi:.0f}): closer to the screen")
    mid = (lo + hi) / 2.0
    lat = []
    for i in range(1, len(b)):
        up, down = b[i - 1] < mid <= b[i], b[i - 1] >= mid > b[i]
        if not (up or down):
            continue
        want = 1 if up else 0
        before = [f for f in flips if f[0] < t[i] and f[1] == want]
        if before and t[i] - before[-1][0] < 1.0:
            lat.append(t[i] - before[-1][0])
    if len(lat) < 5:
        sys.exit(f"only {len(lat)} flashes matched; try again closer to the screen")
    lat = np.array(lat)
    res = {"camera_latency_s": float(np.median(lat)), "p10_s": float(np.percentile(lat, 10)),
           "p90_s": float(np.percentile(lat, 90)), "n": int(len(lat)), "fps": cam.fps(),
           "note": "includes the Mac screen's own delay (~1 refresh, 10-30 ms)"}
    print(f"\ncamera delay (flash on screen -> frame on the Mac): median {res['camera_latency_s']*1000:.0f} ms"
          f"  (p10 {res['p10_s']*1000:.0f}, p90 {res['p90_s']*1000:.0f}, {len(lat)} flashes)")
    print("other team's report: ~170 ms")
    res.update(url=_url_of(args), ffmpeg=getattr(args, "ffmpeg", None), reader=getattr(args, "reader", "opencv"),
               ffmpeg_args=getattr(args, "ffmpeg_args", None),
               low_delay=not getattr(args, "no_low_delay", False))
    save(args.car, "camera" + (f"_{args.tag}" if getattr(args, "tag", None) else ""), res, {"samples": [["t", "bright", "dx", "match"]] + s.tolist(),
                                   "flips": [["t", "white"]] + [list(f) for f in flips]})


# ----------------------------------------------------------------------------- center
def stage_center(args) -> None:
    bytes_ = parse_bytes(args.bytes)
    print(f"\n=== שלב 2: בייט ישר  (הרכב נוסע!) ===\n"
          f"הרכב ייסע {len(bytes_)} קטעים קצרים קדימה, {args.seconds:.1f} שניות כל אחד.\n"
          "צריך כמטר רצפה פנויה לפני הרכב, ומולו חדר עם רהיטים (לא קיר לבן ריק).\n"
          "לפני כל קטע: החזר את הרכב למקום, פונה קדימה, ולחץ Enter. אין מה להקליד.")
    _cfg, cam = start_camera(args)
    car = Car(_cfg, cam)
    fps = cam.fps()
    rows = []
    try:
        for i, sb in enumerate(bytes_):
            if args.pause:
                ask(f"[{i+1}/{len(bytes_)}] 0x{sb:02X}  - שים את הרכב, פונה קדימה. Enter = סע ")
            t0 = car.set(sb, args.throttle)
            car.hold(args.seconds)
            t1 = car.set(sb, STOP)
            car.hold(0.8)
            tm, rate, q = yaw_rate(cam.snapshot(), fps)
            med, n = window_median(tm, rate, t0 + args.settle, t1 + 0.2)
            rows.append((sb, med, n))
            print(f"   0x{sb:02X}: yaw rate {med:+7.1f} px/s  ({n} frames, match {q:.0%})")
    finally:
        car.stop()
        cam.stop()
    good = [(b, r) for b, r, n in rows if n >= 5 and not math.isnan(r)]
    if len(good) < 2:
        sys.exit("not enough good segments (texture in front of the car?)")
    bb, rr = np.array(good).T
    k, c = np.polyfit(bb, rr, 1)
    sb = float(-c / k) if abs(k) > 1e-6 else None
    resid = float(np.std(rr - (k * bb + c)))
    print(f"\nyaw rate = {k:+.2f} px/s per byte; zero at byte {sb:.1f} (0x{int(round(sb)):02X})"
          f"   fit residual {resid:.1f} px/s")
    print(f"today's configs assume straight = 0x{FALLBACK_STRAIGHT:02X} ({FALLBACK_STRAIGHT})")
    if sb is not None and not (min(bb) <= sb <= max(bb)):
        print("!! the zero is outside the bytes tried: run again around it (--bytes)")
    save(args.car, "center", {"straight_byte": sb, "px_s_per_byte": float(k), "residual_px_s": resid,
                              "throttle": args.throttle, "segments": rows},
         {"samples": [["t", "bright", "dx", "match"]] + cam.snapshot().tolist(),
          "commands": [["t", "steer", "throttle"]] + [list(x) for x in car.log]})


# ----------------------------------------------------------------------------- delay
def step_timing(tm, rate, t_cmd, hold):
    """Times after a step command at t_cmd when the yaw rate (seen in arriving frames)
    has made 20 % / 50 % / 80 % of its change. None = no clear change."""
    b, nb = window_median(tm, rate, t_cmd - 0.5, t_cmd + 0.03)
    a, na = window_median(tm, rate, t_cmd + hold - 0.35, t_cmd + hold)
    if nb < 4 or na < 4:
        return None
    sel = (tm >= t_cmd - 0.5) & (tm <= t_cmd + 0.03)
    # robust spread (MAD): while turning at full lock the rate is noisy (std 80-120 px/s
    # in run 2026-12-08 15:56), a plain std hid every release step
    noise = float(1.4826 * np.median(np.abs(rate[sel] - b))) if sel.sum() > 2 else 0.0
    amp = a - b
    if abs(amp) < max(3.0 * noise, 15.0):
        return None
    post = (tm > t_cmd) & (tm <= t_cmd + hold)
    ts, r = tm[post], (rate[post] - b) / amp
    out = {}
    for frac in (0.2, 0.5, 0.8):
        hit = [i for i in range(len(r) - 1) if r[i] >= frac and r[i + 1] >= frac]
        if not hit:
            return None
        i = hit[0]
        if i > 0 and r[i] != r[i - 1]:                   # between the two frames
            ti = ts[i - 1] + (frac - r[i - 1]) / (r[i] - r[i - 1]) * (ts[i] - ts[i - 1])
        else:
            ti = ts[i]
        out[frac] = ti - t_cmd
    onset = max(0.0, out[0.2] - (out[0.5] - out[0.2]) * (0.2 / 0.3))
    return {k: float(v) for k, v in {"onset": onset, "t20": out[0.2], "t50": out[0.5], "t80": out[0.8],
                                     "amp": amp, "noise": noise}.items()}


def stage_delay(args) -> None:
    sb = straight_byte(args.car)
    lo, hi = args.left, args.right
    print(f"\n=== שלב 3: השהיית היגוי  (הרכב נוסע!) ===\n"
          f"הרכב ייסע לאט בזיגזג: ישר <-> הגה מלא שמאלה/ימינה, {args.trials} פעמים לכל צד.\n"
          f"בערך {args.trials * 4 * args.hold:.0f} שניות. צריך רצפה פנויה של כ-2 x 1.5 מטר, מול חדר עם רהיטים.\n"
          "אין מה להקליד. Ctrl+C = עצירה מיידית.")
    ask("Enter = סע ")
    _cfg, cam = start_camera(args)
    car = Car(_cfg, cam)
    fps = cam.fps()
    steps = []
    try:
        car.set(sb, args.throttle)
        car.hold(1.5)
        for i in range(args.trials * 2):
            lock = lo if i % 2 == 0 else hi
            steps.append(("into lock", "L" if lock == lo else "R", car.set(lock, args.throttle)))
            car.hold(args.hold)
            steps.append(("release", "L" if lock == lo else "R", car.set(sb, args.throttle)))
            car.hold(args.hold)
        car.set(sb, STOP)
        car.hold(0.8)
    finally:
        car.stop()
        cam.stop()
    s = cam.snapshot()
    tm, rate, q = yaw_rate(s, fps)
    print(f"\nmatch quality {q:.0%} of frames   (camera {fps:.1f} fps, frame = {1000/fps:.0f} ms)")
    print("step              side  start   20%    50%    80%   (ms after the command was sent)")
    rows, res_by = [], {"into lock": [], "release": []}
    for kind, side, t in steps:
        r = step_timing(tm, rate, t, args.hold)
        if r is None:
            print(f"  {kind:<15} {side}     -- no clear turn seen")
            continue
        res_by[kind].append(r)
        rows.append([kind, side, t, r["onset"], r["t20"], r["t50"], r["t80"], r["amp"]])
        print(f"  {kind:<15} {side}   {r['onset']*1000:5.0f} {r['t20']*1000:6.0f} {r['t50']*1000:6.0f}"
              f" {r['t80']*1000:6.0f}")
    allr = res_by["into lock"] + res_by["release"]
    if len(allr) < 3:
        sys.exit("fewer than 3 good steps: more texture in front, or a longer --hold")
    med = {k: float(np.median([r[k] for r in allr])) for k in ("onset", "t20", "t50", "t80")}
    cam_lat = (load(args.car, "camera") or {}).get("camera_latency_s")
    proc = processing_s()
    res = {"cmd_to_seen_onset_s": med["onset"], "cmd_to_seen_t50_s": med["t50"],
           "cmd_to_seen_t80_s": med["t80"], "slew_20_80_s": med["t80"] - med["t20"],
           "n_steps": len(allr), "throttle": args.throttle, "straight_byte": sb,
           "into_lock_t50_s": float(np.median([r["t50"] for r in res_by["into lock"]])) if res_by["into lock"] else None,
           "release_t50_s": float(np.median([r["t50"] for r in res_by["release"]])) if res_by["release"] else None,
           "camera_latency_s": cam_lat, "processing_s": proc}
    res["latency_s_for_config"] = med["t50"] + proc
    if cam_lat is not None:
        res["servo_onset_s"] = med["onset"] - cam_lat
        res["servo_t50_s"] = med["t50"] - cam_lat
    print(f"\ncommand sent -> camera sees the car turn: start {med['onset']*1000:.0f} ms,"
          f" half-way {med['t50']*1000:.0f} ms, 80 % {med['t80']*1000:.0f} ms")
    print(f"   into lock {fmt_ms(res['into_lock_t50_s'])}, release {fmt_ms(res['release_t50_s'])} (half-way)")
    if cam_lat is not None:
        print(f"   minus camera delay {cam_lat*1000:.0f} ms = servo: starts {res['servo_onset_s']*1000:.0f} ms,"
              f" half-way {res['servo_t50_s']*1000:.0f} ms")
    else:
        print("   (run the 'camera' stage to split this into servo + camera)")
    print(f"=> controller latency_s = half-way {med['t50']:.3f} + Mac processing {proc:.3f}"
          f" = {res['latency_s_for_config']:.2f} s   (configs today: 0.55)")
    save(args.car, "delay", res, {"steps": [["kind", "side", "t_cmd", "onset", "t20", "t50", "t80", "amp"]] + rows,
                                  "samples": [["t", "bright", "dx", "match"]] + s.tolist(),
                                  "commands": [["t", "steer", "throttle"]] + [list(x) for x in car.log]})


def _url_of(args):
    return getattr(args, "url", None) or load_config(args.config).video.rtsp_url


def fmt_ms(v):
    return "--" if v is None else f"{v*1000:.0f} ms"


def processing_s() -> float:
    """Mac time frame arrived -> command sent, median of the newest run with timing.csv."""
    runs = sorted((ROOT / "outputs").glob("run_*/timing.csv"), key=lambda p: p.stat().st_mtime)
    for p in reversed(runs):
        try:
            with open(p) as f:
                vals = [float(r["total_ms"]) for r in csv.DictReader(f) if r.get("total_ms")]
            if len(vals) > 20:
                return float(np.median(vals)) / 1000.0
        except (OSError, ValueError, KeyError):
            continue
    return 0.03


# ----------------------------------------------------------------------------- circle
CIRCLE_LABELS = {0x01: "הגה מלא שמאלה של דמו 5-9 (Wheel 0)", 0xE0: "הגה מלא ימינה של דמו 5-9 (Wheel 100)",
                 0x20: "הגה מלא שמאלה של דמו 4", 0xC0: "הגה מלא ימינה של דמו 4",
                 0x00: "שמאלה, הבייט הכי קיצוני", 0xFF: "ימינה, הבייט הכי קיצוני"}


def car_size(car: str) -> tuple[float, float]:
    """Wheelbase and rear track (cm), asked once per car and kept in car_calibration/results/<car>/car_size.json."""
    old = load(car, "car_size") or {}
    wb0, tr0 = old.get("wheelbase_cm"), old.get("rear_track_cm")
    print("\nמידות הרכב (פעם אחת לכל רכב). מדוד עם סרגל:")
    print("  א. בסיס גלגלים = ממרכז הגלגל הקדמי עד מרכז הגלגל האחורי, באותו צד.")
    wb = ask_cm(f"     בסיס גלגלים בס\"מ{f' (Enter = {wb0})' if wb0 else ''}: ", wb0)
    print("  ב. רוחב אחורי = מהצד החיצוני של הגלגל האחורי השמאלי עד הצד החיצוני של הגלגל האחורי הימני.")
    tr = ask_cm(f"     רוחב אחורי בס\"מ{f' (Enter = {tr0})' if tr0 else ''}: ", tr0)
    if not wb or not tr:
        sys.exit("צריך את שתי המידות כדי לחשב את העיגולים")
    save(car, "car_size", {"wheelbase_cm": wb, "rear_track_cm": tr})
    return wb, tr


def stage_circle(args) -> None:
    bytes_ = parse_bytes(args.bytes)
    print("\n=== שלב 4: עיגולים  (הרכב נוסע!) ===")
    wb, track = car_size(args.car)
    print(f"""
בכל בייט הרכב נוסע בעיגולים עד שאתה לוחץ Enter (עוצר לבד אחרי {args.max_seconds:.0f} שניות).
איך מודדים (אותו דבר בכל עיגול):
  1. שים את הרכב באמצע רצפה פנויה (לפחות 1 x 1 מטר, בבייטים העדינים יותר) ולחץ Enter.
  2. בזמן שהוא מסתובב, הסתכל על הגלגל האחורי החיצוני (זה שבצד הרחוק ממרכז העיגול).
     שים מטבע/מדבקה A בנקודה הכי רחוקה שהגלגל הזה מגיע אליה,
     ומטבע B בנקודה הכי רחוקה בצד השני של העיגול (מול A).
  3. כשהמטבעות במקום, לחץ Enter - הרכב עוצר.
  4. מדוד בסרגל את המרחק מ-A ל-B בס"מ והקלד אותו (זה הקוטר החיצוני).
     הכלי מוריד בעצמו את רוחב הרכב ({track:g} ס"מ). Enter בלי מספר = דלג, המצלמה תעריך.
  s ואז Enter במקום לנסוע = דלג על הבייט הזה.""")
    _cfg, cam = start_camera(args)
    car = Car(_cfg, cam)
    fps = cam.fps()
    sb = straight_byte(args.car)
    rows, outer = [], {}
    try:
        for i, b in enumerate(bytes_):
            label = CIRCLE_LABELS.get(b, "שמאלה" if b < 0x80 else "ימינה")
            go = ask(f"\n[{i+1}/{len(bytes_)}] בייט 0x{b:02X} = {label}.  Enter = סע,  s = דלג: ").strip().lower()
            if go == "s":
                continue
            t0 = car.set(b, args.throttle)
            stop_t = []
            timer = threading.Timer(args.max_seconds, lambda: (stop_t.append(car.set(b, STOP)),
                                                               print("\n   (נעצר לבד - לחץ Enter)")))
            timer.start()
            try:
                ask("   >> נוסע. שים את המטבעות A ו-B, ואז Enter = עצור ")
            finally:
                timer.cancel()
            t1 = stop_t[0] if stop_t else car.set(b, STOP)
            car.hold(0.8)
            car.set(sb, STOP)
            tm, rate, q = yaw_rate(cam.snapshot(), fps)
            med, n = window_median(tm, rate, t0 + 1.5, t1 + 0.2)
            d_out = ask_cm("   המרחק מ-A ל-B בס\"מ (Enter = דלג): ")
            d = None
            if d_out is not None:
                d = d_out - track
                if d <= 0:
                    print(f"   !! {d_out:g} קטן מרוחב הרכב ({track:g}) - בדוק את המדידה. נשמר בלי קוטר.")
                    d = None
                else:
                    outer[b] = d_out
                    print(f"   קוטר מרכז הציר האחורי = {d_out:g} - {track:g} = {d:g} ס\"מ")
            rows.append([b, med, d])
    finally:
        car.stop()
        cam.stop()
    # keep the bytes measured in earlier sessions (a new measurement of a byte wins)
    old = load(args.car, "circle") or {}
    old_rows, old_outer = old.get("rows", []), {int(k): v for k, v in (old.get("outer_cm") or {}).items()}
    new_bytes = {r[0] for r in rows}
    rows = sorted([r for r in old_rows if r[0] not in new_bytes] + rows, key=lambda r: r[0])
    outer = {**{k: v for k, v in old_outer.items() if k not in new_bytes}, **outer}
    pts = circle_points(rows, wb, sb)
    print("\nבייט   קוטר (מרכז)   זווית גלגל   מקור")
    for p in pts:
        dia = p["diameter_cm"]
        print(f"0x{p['byte']:02X}   {'--' if dia is None else f'{dia:6.1f} cm'}   {p['deg']:+6.1f}°   {p['from']}")
    print_lr(pts)
    save(args.car, "circle", {"wheelbase_cm": wb, "rear_track_cm": track, "throttle": args.throttle,
                              "rows": rows, "outer_cm": {str(k): v for k, v in outer.items()}, "points": pts},
         {"samples": [["t", "bright", "dx", "match"]] + cam.snapshot().tolist()})


def print_lr(pts) -> None:
    """Left vs right at each pair of matching bytes (same distance from 0x80)."""
    by = {p["byte"]: p for p in pts if p.get("diameter_cm")}
    pairs = [(0x01, 0xE0, "דמו 5-9"), (0x20, 0xC0, "דמו 4"), (0x00, 0xFF, "קיצוני")]
    lines = []
    for lb, rb, name in pairs:
        if lb in by and rb in by:
            l, r = by[lb]["diameter_cm"], by[rb]["diameter_cm"]
            diff = (max(l, r) / min(r, l) - 1) * 100
            wide = "שמאל" if l > r else "ימין"
            lines.append(f"  {name}: שמאל {l:.1f} ס\"מ, ימין {r:.1f} ס\"מ  ->  {wide} רחב ב-{diff:.0f}%")
    if lines:
        print("\nשמאל מול ימין (קוטר מרכז):")
        print("\n".join(lines))


def circle_points(rows, wheelbase_cm: float, center: int) -> list[dict]:
    """[(byte, cam_rate, diameter|None)] -> wheel angle per byte (+ = right).
    Tape: R = D/2, angle = atan(L / R). Skipped bytes: tan(angle) is proportional to the
    yaw rate at the same speed, scaled by a taped circle on the same side."""
    pts = []
    for b, rate, d in rows:
        side = 1.0 if b > center else -1.0
        if d:
            deg = side * math.degrees(math.atan(wheelbase_cm / (d / 2.0)))
            pts.append({"byte": b, "deg": deg, "diameter_cm": d, "rate": rate, "from": "tape"})
    for b, rate, d in rows:
        if d or math.isnan(rate):
            continue
        side = 1.0 if b > center else -1.0
        ref = [p for p in pts if p["from"] == "tape" and (p["byte"] > center) == (b > center)
               and abs(p["rate"]) > 1.0]
        if not ref:
            continue
        r = max(ref, key=lambda p: abs(p["rate"]))
        tan_ = math.tan(math.radians(abs(r["deg"]))) * abs(rate) / abs(r["rate"])
        deg = side * math.degrees(math.atan(tan_))
        pts.append({"byte": b, "deg": deg, "diameter_cm": 2 * wheelbase_cm / tan_ if tan_ > 0 else None,
                    "rate": rate, "from": f"camera (vs 0x{r['byte']:02X})"})
    return sorted(pts, key=lambda p: p["byte"])


# ----------------------------------------------------------------------------- speed
def stage_speed(args) -> None:
    sb = straight_byte(args.car)
    print(f"\nSPEED. The car DRIVES straight (0x{sb:02X}) for {args.seconds:.1f} s at each throttle byte.\n"
          "Mark where the front starts and where it stops; type the distance in cm.")
    cfg = load_config(args.config)
    car = Car(cfg, None)
    rows = []
    try:
        for thr in parse_bytes(args.bytes):
            ask(f"throttle {thr} (Speed {100*(thr-128)/(cfg.car.throttle_max_byte-128):.0f} %): Enter = drive ")
            car.set(sb, thr)
            car.hold(args.seconds)
            car.set(sb, STOP)
            d = ask("   distance cm: ").strip()
            if d:
                rows.append([thr, float(d), float(d) / args.seconds])
                print(f"   ~{float(d)/args.seconds:.1f} cm/s (includes starting up)")
    finally:
        car.stop()
    save(args.car, "speed", {"seconds": args.seconds, "rows": rows})


# ----------------------------------------------------------------------------- report
def stage_report(args) -> None:
    cars = [args.car]
    rep = summarize(args.car)
    print_table(cars, {args.car: rep})
    print_lr((rep["_raw"]["circle"] or {}).get("points", []))
    base = load_config(args.base)
    snippet = config_values(rep, base)
    if not snippet:
        print("\nnothing measured yet for this car")
        return
    print("\nconfig values from these measurements:")
    print(json.dumps(snippet, indent=1))
    if args.write:
        data = json.loads(Path(args.base).read_text(encoding="utf-8"))
        for sec, vals in snippet.items():
            data.setdefault(sec, {}).update(vals)
        Path(args.write).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.write} (= {args.base} + the values above)")


def summarize(car: str) -> dict:
    cam, cen, dl, cir, spd = (load(car, s) or {} for s in ("camera", "center", "delay", "circle", "speed"))
    rep = {
        "camera delay (ms)": ms(cam.get("camera_latency_s")),
        "straight byte": None if cen.get("straight_byte") is None else f"{cen['straight_byte']:.1f} (0x{int(round(cen['straight_byte'])):02X})",
        "cmd -> turn starts, seen (ms)": ms(dl.get("cmd_to_seen_onset_s")),
        "cmd -> turn half-way, seen (ms)": ms(dl.get("cmd_to_seen_t50_s")),
        "servo starts (ms)": ms(dl.get("servo_onset_s")),
        "servo half-way (ms)": ms(dl.get("servo_t50_s")),
        "servo 20->80 % (ms)": ms(dl.get("slew_20_80_s")),
        "latency_s for config": None if dl.get("latency_s_for_config") is None else f"{dl['latency_s_for_config']:.2f}",
    }
    for p in cir.get("points", []):
        rep[f"angle at 0x{p['byte']:02X} (deg)"] = f"{p['deg']:+.1f} ({p['from'].split()[0]})"
    for thr, d, v in spd.get("rows", []):
        rep[f"speed at {thr} (cm/s)"] = f"{v:.1f}"
    rep["_raw"] = {"camera": cam, "center": cen, "delay": dl, "circle": cir, "speed": spd}
    return rep


def ms(v):
    return None if v is None else f"{v*1000:.0f}"


def print_table(cars, reps) -> None:
    keys = []
    for c in cars:
        keys += [k for k in reps[c] if k not in keys and not k.startswith("_")]
    w = max(len(k) for k in keys)
    print("\n" + " " * w + "  " + "".join(f"{c:>18}" for c in cars))
    for k in keys:
        print(f"{k:<{w}}  " + "".join(f"{(reps[c].get(k) or '--'):>18}" for c in cars))


def config_values(rep: dict, base) -> dict:
    raw = rep["_raw"]
    car, ctl = {}, {}
    lo, hi = base.car.steering_min_byte, base.car.steering_max_byte
    sb = raw["center"].get("straight_byte")
    if sb is not None:
        car["steering_center_byte"] = int(round(sb))
    if raw["delay"].get("latency_s_for_config") is not None:
        ctl["latency_s"] = round(raw["delay"]["latency_s_for_config"], 2)
    pts = [(p["byte"], p["deg"]) for p in raw["circle"].get("points", [])]
    if sb is not None:
        pts.append((sb, 0.0))
    if len(pts) >= 3 and sb is not None:
        pts.sort()
        bb = np.array([p[0] for p in pts], float)
        dd = np.array([p[1] for p in pts], float)
        def deg_at(b):                                   # straight-line extension past the ends
            if b < bb[0]:
                return float(dd[0] + (dd[1] - dd[0]) / (bb[1] - bb[0]) * (b - bb[0]))
            if b > bb[-1]:
                return float(dd[-1] + (dd[-1] - dd[-2]) / (bb[-1] - bb[-2]) * (b - bb[-1]))
            return float(np.interp(b, bb, dd))
        wheels = sorted({0.0, 100.0, *[100.0 * (b - lo) / (hi - lo) for b in bb if lo <= b <= hi]})
        ctl["steer_curve"] = [[round(float(w), 1), round(deg_at(lo + (hi - lo) * w / 100.0), 1)] for w in wheels]
        ctl["steer_center_deg"] = round(deg_at((lo + hi) / 2.0), 1)
    out = {}
    if car:
        out["car"] = car
    if ctl:
        out["controller"] = ctl
    return out


def stage_compare(args) -> None:
    reps = {c: summarize(c) for c in args.cars}
    print_table(args.cars, reps)


# ----------------------------------------------------------------------------- main
def main() -> None:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, drive=True):
        p.add_argument("--car", default="main", help="name to save under (car_calibration/results/<car>/)")
        p.add_argument("--config", default=str(DEFAULT_CONFIG), help="config with the car's ip and stream settings")
        if drive:
            p.add_argument("--throttle", type=int, default=147, help="throttle byte (147 = Speed 50 %%)")
        return p

    p = common(sub.add_parser("camera"), drive=False)
    p.add_argument("--seconds", type=float, default=25.0)
    p.add_argument("--url", help="another stream address to try (default: the config's)")
    p.add_argument("--ffmpeg", help='ffmpeg options to try, "key;value|key;value"')
    p.add_argument("--no-low-delay", action="store_true", help="open the stream without the low-delay options")
    p.add_argument("--tag", help="save as camera_<tag>.json (keeps the main result)")
    p.add_argument("--reader", choices=["opencv", "ffmpeg"], default="opencv",
                   help="ffmpeg = read the stream with an ffmpeg process instead of OpenCV")
    p.add_argument("--ffmpeg-args", help=f'input options for --reader ffmpeg (default "{FFMPEG_LOW_DELAY}")')
    p = common(sub.add_parser("center"))
    p.add_argument("--bytes", default="0x60,0x68,0x70,0x78,0x80,0x88")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--settle", type=float, default=1.3, help="ignore this long after the start (delay + speeding up)")
    p.add_argument("--no-pause", dest="pause", action="store_false", help="drive the segments back to back")
    p = common(sub.add_parser("delay"))
    p.add_argument("--left", type=lambda x: int(x, 0), default=0x01)
    p.add_argument("--right", type=lambda x: int(x, 0), default=0xE0)
    p.add_argument("--trials", type=int, default=4, help="steps per side")
    p.add_argument("--hold", type=float, default=1.4, help="seconds per step (must be > the delay + 0.4)")
    p = common(sub.add_parser("circle"))
    p.add_argument("--bytes", default=CIRCLE_BYTES)
    p.add_argument("--max-seconds", type=float, default=40.0, help="each circle stops by itself after this")
    p = common(sub.add_parser("speed"))
    p.add_argument("--bytes", default="145,147,150")
    p.add_argument("--seconds", type=float, default=3.0)
    p = common(sub.add_parser("report"), drive=False)
    p.add_argument("--base", default=str(DEFAULT_CONFIG), help="config the written one starts from")
    p.add_argument("--write", help="write base + measured values to this config file")
    p = sub.add_parser("compare")
    p.add_argument("cars", nargs="+")
    p = common(sub.add_parser("all"))

    args = ap.parse_args()
    try:
        if args.stage == "all":
            run_all(args)
        else:
            {"camera": stage_camera, "center": stage_center, "delay": stage_delay, "circle": stage_circle,
             "speed": stage_speed, "report": stage_report, "compare": stage_compare}[args.stage](args)
    except KeyboardInterrupt:
        print("\nstopped (straight + stop sent)")


HEB_STAGE = {"camera": "השהיית מצלמה", "center": "בייט ישר", "delay": "השהיית היגוי",
             "circle": "עיגולים", "report": "סיכום"}


def run_all(args) -> None:
    defaults = {"camera": dict(seconds=25.0),
                "center": dict(bytes="0x60,0x68,0x70,0x78,0x80,0x88", seconds=3.0, settle=1.3, pause=True),
                "delay": dict(left=0x01, right=0xE0, trials=4, hold=1.4),
                "circle": dict(bytes=CIRCLE_BYTES, max_seconds=40.0),
                "report": dict(base=str(DEFAULT_CONFIG), write=None)}
    fns = {"camera": stage_camera, "center": stage_center, "delay": stage_delay,
           "circle": stage_circle, "report": stage_report}
    for name, fn in fns.items():
        if name != "camera":
            ask(f"\n===== השלב הבא: {HEB_STAGE[name]}.  Enter = המשך,  Ctrl+C = יציאה ")
        ns = argparse.Namespace(**vars(args), **defaults[name])
        try:
            fn(ns)
        except SystemExit as e:
            print(f"{name}: {e}")


if __name__ == "__main__":
    main()
