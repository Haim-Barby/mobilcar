"""Live drive session behind the web app (S11): one car, one control thread, safety latches.

Threads
- **control** (`_control_loop`): car.get_frame() -> command -> car.set_control(). The command
  is the joystick (mode "manual"), the pipeline (mode "race", 60 s) or 0% speed ("idle",
  "killed"). Nothing slow runs here: the overlay, JPEG and the recorder run on
- **output** (`_output_loop`): draws the overlay, writes the race bundle (RaceRecorder) and
  encodes the newest JPEG for the MJPEG stream (S5: encoding in the control thread raised
  p95 from 15 to 20 ms).
- **watchdog** (`_watchdog_loop`, every 50 ms):
  - REQ-05 frame watchdog: no new frame for `frame_timeout_s` (500 ms) -> speed 0%, re-sent
    every tick in every mode (killed / idle: wheel 50 %, speed 0 %) while frames stay away.
  - client watchdog: no message from any page for `client_timeout_s` (1 s) -> `client_ok`
    false. In **manual** mode that kills (the phone is the driver; a dropped phone must stop
    the car). In a **race** it only flags the lost link by default: the race is autonomous
    (SRS constraint: no human in the loop, REQ-07), it stops by itself after 60 s (REQ-03),
    and the laptop key / any other open page can still kill it, so a phone screen that
    sleeps does not throw away a race. `race_client_kill=True` restores the kill.

Kill (NFR-05: speed 0% within 200 ms): `kill()` sends speed 0 to the car from the caller's
thread at once (it does not wait for the next frame), latches the "killed" mode, stops a
running race and closes the bundle. Only `arm()` leaves "killed". `last_kill_ms` is the time
from the kill request to the car having the 0% command. The latch is set even if that send
fails, so the control thread keeps sending 0% on every frame.

Hardening (race-day failure modes): every control step runs inside a guard, so a frame the
source cannot decode, a malformed frame or a pipeline exception sends speed 0% for that frame,
counts `errors` and keeps the loop alive (the pipeline is reset before the next frame); a bad
frame does not count as a new frame for the frame watchdog. The pipeline is reset only on the
control thread (`start_race` asks for it), never while it is mid-step. Frames that reach the
output thread after their bundle was closed are dropped, not written. `close()` is idempotent.

Car access is serialised by one lock, because SimCar is not thread-safe (set_control from the
kill thread would race the vehicle step in get_frame). A live car (`RealCar`, `live = True`) has a
non-blocking `get_frame` (None = no new frame yet) and a `wait_frame(timeout)` that the control thread
calls *outside* the lock, so a kill or watchdog send never waits for video.

Output queue (S13c-a): the control thread never waits on it. Bundle frames must all be written, so they
queue (up to 512, ~20 s); stream-only frames (no bundle open) are dropped once `stream_q_max` items wait, so
the phone view never shows a backlog. `out_q` in the status is the deepest queue seen in the last second.
A car with `stage_row` / `debug_fields` (RealCar) adds its per-frame stage timing to debug.csv.
"""
from __future__ import annotations

import math
import queue
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.car_interface import CarInterface
from app.pipeline import Pipeline, StepResult, debug_row
from app.telemetry.overlay import draw_overlay
from app.telemetry.recorder import RaceRecorder

MODES = ("idle", "manual", "race", "killed")


@dataclass
class SessionConfig:
    race_s: float = 60.0
    frame_timeout_s: float = 0.5        # REQ-05
    client_timeout_s: float = 1.0       # no page message this long -> client lost
    joy_timeout_s: float = 0.5          # manual: joystick older than this -> speed 0 (dead man)
    require_client: bool = True         # client watchdog on (off for scripted / laptop-only use)
    race_client_kill: bool = False      # True: a lost client also kills a running race
    realtime: bool = True               # pace a virtual-clock car (SimCar) to the wall clock
    races_dir: Path = Path("races")
    jpeg_quality: int = 70
    stream_width: int = 640             # MJPEG frames are downscaled to this width
    fps_hint: float = 25.0              # recorder fps for sources without a nominal rate
    stream_q_max: int = 4               # stream-only frames are dropped once this many items wait


@dataclass
class _Out:
    """One processed frame for the output thread."""
    frame: np.ndarray
    t: float
    idx: int
    wheel: float
    speed: float
    mode: str
    r: StepResult | None
    rec: RaceRecorder | None
    rec_idx: int
    rec_t: float
    stage: dict | None = None           # live car: per-frame stage timing for debug.csv


@dataclass
class Status:
    mode: str = "idle"
    t: float = 0.0
    frame: int = -1
    wheel: float = 50.0
    speed: float = 0.0
    race_left_s: float | None = None
    lap_counting: bool = False          # REQ-69: the source counts laps (sim); False -> page shows N/A
    laps: int | None = None             # loops completed in the current / last race
    recording: str | None = None
    watchdog: bool = False
    client_ok: bool = True              # a page sent a message within client_timeout_s
    last_kill_ms: float | None = None
    kill_reason: str | None = None
    errors: int = 0                     # control steps that failed (bad frame, source or pipeline error)
    fps: float = 0.0
    proc_ms: float = 0.0
    out_q: int = 0                      # deepest output queue in the last second (overlay / recorder / MJPEG)
    stream_drops: int = 0               # stream-only frames not queued because the output thread was behind
    message: str = ""
    extra: dict = field(default_factory=dict)


def valid_frame(frame) -> bool:
    """A BGR uint8 image big enough to process; anything else is a corrupt frame."""
    return (isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.ndim == 3
            and frame.shape[2] == 3 and frame.shape[0] >= 16 and frame.shape[1] >= 16)


class DriveSession:
    def __init__(self, car: CarInterface, pipe: Pipeline, cfg: SessionConfig | None = None,
                 make_car: Callable[[], CarInterface] | None = None,
                 truth: Callable[[], dict] | None = None,
                 lap_count: Callable[[], int] | None = None):
        """`make_car`: builds a fresh car when the source runs out (video end); `truth`: extra
        status values (the sim's ground truth); `lap_count`: total loops the source has counted
        (the sim's Referee), None when it cannot count laps (recorded video, real car)."""
        self.car, self.pipe = car, pipe
        self.cfg = cfg or SessionConfig()
        self.make_car, self.truth, self.lap_count = make_car, truth, lap_count
        self._lap0 = 0
        self._car_lock = threading.Lock()
        self._lock = threading.RLock()
        self.status = Status(lap_counting=lap_count is not None)
        self._joy = (50.0, 0.0)
        self._joy_wall = 0.0
        self._race_cap = 100.0                    # S13r: the page's speed cap (keys 1-0) also caps the race
        self._client_wall = time.perf_counter()
        self._last_frame_wall = time.perf_counter()
        self._wall0: float | None = None
        self._t_first = 0.0
        self._race_t0: float | None = None
        self._reset_pipe = False             # set by start_race / errors, done by the control thread
        self._rec: RaceRecorder | None = None
        self._rec_idx = 0
        self._rec_t0: float | None = None
        self._rec_meta: dict = {}
        self._pending_rec: Path | None = None
        self._rec_names: set[str] = set()
        self._out_q: queue.Queue[_Out | None] = queue.Queue(maxsize=512)
        self._jpeg: bytes | None = None
        self._jpeg_cond = threading.Condition()
        self._jpeg_seq = 0
        self._stop = threading.Event()
        self._killed = threading.Event()     # kill latch read by _send: set before the kill's 0 %
        self._threads: list[threading.Thread] = []
        self._ms: list[float] = []
        self._q_max = 0

    # ---------------- lifecycle ----------------
    def start(self) -> "DriveSession":
        for name, fn in (("control", self._control_loop), ("output", self._output_loop),
                         ("watchdog", self._watchdog_loop)):
            th = threading.Thread(target=fn, name=f"drive-{name}", daemon=True)
            th.start()
            self._threads.append(th)
        return self

    def close(self) -> None:
        """Kill, close an open bundle, stop the threads and the car. Safe to call twice."""
        if self._stop.is_set():
            return
        self.kill("shutdown")
        self._stop.set()
        try:
            self._out_q.put(None, timeout=1.0)
        except queue.Full:
            pass
        for th in self._threads:
            th.join(timeout=5.0 if th.name == "drive-output" else 2.0)
        with self._car_lock:
            self.car.stop()

    @property
    def alive(self) -> bool:
        """All three threads are running (False before start() and after close())."""
        return bool(self._threads) and all(th.is_alive() for th in self._threads)

    # ---------------- commands (any thread) ----------------
    def heartbeat(self) -> None:
        self._client_wall = time.perf_counter()

    def set_race_cap(self, cap: float) -> None:
        """Speed cap (0..100 %) applied on top of the pipeline's speed during a race (S13r: live speed
        steps on the real car without restarting the server). NaN / inf are ignored."""
        cap = float(cap)
        if math.isfinite(cap):
            with self._lock:
                self._race_cap = float(np.clip(cap, 0.0, 100.0))

    def joystick(self, wheel: float, speed: float) -> None:
        self.heartbeat()
        wheel, speed = float(wheel), float(speed)
        if not (math.isfinite(wheel) and math.isfinite(speed)):
            return                                   # NaN / inf never reach the car
        self._joy = (float(np.clip(wheel, 0, 100)), float(np.clip(speed, 0, 100)))
        self._joy_wall = time.perf_counter()

    def manual(self) -> bool:
        with self._lock:
            if self.status.mode == "killed":
                return False
            self._end_race()
            self._joy, self._joy_wall = (50.0, 0.0), 0.0
            self.status.mode = "manual"
            self.heartbeat()
            return True

    def start_race(self) -> bool:
        """Autonomous 60 s race; always records a bundle."""
        with self._lock:
            if self.status.mode == "killed":
                return False
            self._end_race()
            self._reset_pipe = True                # the control thread resets before its next step
            self.start_recording(prefix="race")
            self._race_t0 = None                  # set on the next frame (capture time)
            self.status.mode = "race"
            self.heartbeat()
            return True

    def idle(self) -> None:
        with self._lock:
            if self.status.mode != "killed":
                self._end_race()
                self.status.mode = "idle"
        self._send(self.status.wheel, 0.0)

    def kill(self, reason: str = "button") -> float:
        """Speed 0% now, latched until arm(). Returns ms from request to command sent.

        The latch (`_killed`) is set *before* the neutral send, and `_send` forces neutral while
        it is set: a control step that read the old mode cannot overwrite the kill's 0 %."""
        w0 = time.perf_counter()
        err = None
        self._killed.set()
        try:
            self._send(50.0, 0.0)
        except Exception as e:  # noqa: BLE001  the latch below must happen anyway
            err = e
        ms = (time.perf_counter() - w0) * 1e3
        with self._lock:
            self.status.mode = "killed"
            self.status.last_kill_ms = round(ms, 2)
            self.status.kill_reason = reason
            self._race_t0 = None
            self.stop_recording()
            if err is not None:
                self.status.message = f"kill send failed ({err}); latched, 0% on every frame"
        return ms

    def arm(self) -> None:
        with self._lock:
            if self.status.mode == "killed":
                self.status.mode = "idle"
                self.status.kill_reason = None
                self._killed.clear()
            self.heartbeat()

    def start_recording(self, prefix: str = "manual") -> str | None:
        with self._lock:
            if self._rec is not None or self._pending_rec is not None:
                return self.status.recording
            base = name = time.strftime(f"web_{prefix}_%Y%m%d_%H%M%S")
            n = 2
            while name in self._rec_names or (self.cfg.races_dir / name).exists():
                name, n = f"{base}_{n}", n + 1          # two bundles in one second: never overwrite
            self._rec_names.add(name)
            self._rec_meta = {"mode": f"web_{prefix}", "source": type(self.car).__name__,
                              "controller": "manual" if prefix == "manual" else "pipeline"}
            self._pending_rec = self.cfg.races_dir / name
            self.status.recording = name
            return name

    def stop_recording(self) -> None:
        with self._lock:
            self._pending_rec = None
            rec, self._rec = self._rec, None
            self.status.recording = None
        if rec is not None:
            self._put_marker(_Out(None, 0, 0, 0, 0, "", None, rec, -1, 0))  # close marker, in order

    def _put_marker(self, item: _Out) -> None:
        try:
            self._out_q.put(item, timeout=1.0)
        except queue.Full:                    # output thread stuck: close here rather than leak
            self._close_rec(item.rec)

    def _end_race(self) -> None:
        if self.status.mode == "race":
            self._race_t0 = None
            self.stop_recording()

    def _send(self, wheel: float, speed: float) -> None:
        with self._car_lock:
            if self._killed.is_set():               # latched: only active neutral reaches the car
                wheel, speed = 50.0, 0.0
            self.car.set_control(wheel, speed)
        self.status.wheel, self.status.speed = float(wheel), float(speed)

    def _fault(self, msg: str) -> None:
        with self._lock:
            self.status.errors += 1
            self.status.message = msg

    def _safe_stop(self) -> None:
        try:
            self._send(50.0, 0.0)
        except Exception:  # noqa: BLE001  the next frame tries again
            pass

    # ---------------- MJPEG ----------------
    def wait_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._jpeg_cond:
            self._jpeg_cond.wait_for(lambda: self._jpeg_seq != last_seq or self._stop.is_set(), timeout)
            return self._jpeg_seq, self._jpeg

    def snapshot(self) -> dict:
        s = self.status
        d = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.__dict__.items() if k != "extra"}
        d.update(s.extra)
        return d

    # ---------------- threads ----------------
    def _get_frame(self):
        wait = getattr(self.car, "wait_frame", None)
        if wait is not None:                         # live car (RealCar): block here, never under the car lock
            wait(0.1)
        with self._car_lock:
            f = self.car.get_frame()
        if f is None and self.make_car is not None and not self._stop.is_set():
            with self._car_lock:
                self.car.stop()
                self.car = self.make_car()
                self.pipe.reset()
                f = self.car.get_frame()
            self._wall0 = None
        return f

    def _control_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._control_step()
            except Exception as e:  # noqa: BLE001  a bad frame or a source / pipeline error
                self._fault(f"control: {type(e).__name__}: {e}")
                self._reset_pipe = True
                self._safe_stop()
                time.sleep(0.01)

    def _control_step(self) -> None:
        f = self._get_frame()
        if f is None:                               # live car: no new frame yet (wait_frame already waited)
            if not getattr(self.car, "live", False):
                time.sleep(0.05)
            return
        frame, t, idx = f
        if not valid_frame(frame):                  # corrupt frame: not a new frame for REQ-05
            self._fault(f"bad frame {idx}")
            time.sleep(0.01)
            return
        if self.cfg.realtime:                       # virtual clock -> wall clock
            if self._wall0 is None:
                self._wall0, self._t_first = time.perf_counter(), t
            wait = (t - self._t_first) - (time.perf_counter() - self._wall0)
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.5:                       # fell behind: re-anchor, do not burst
                self._wall0, self._t_first = time.perf_counter(), t
        self._last_frame_wall = time.perf_counter()
        take_reset = getattr(self.car, "take_reset", None)
        if take_reset is not None and take_reset():
            self.pipe.reset()
        w0 = time.perf_counter()
        with self._lock:
            mode = self.status.mode
            reset, self._reset_pipe = self._reset_pipe, False
            if mode == "race" and self._race_t0 is None:
                self._race_t0 = t
                self._lap0 = self._laps_total() or 0
        if reset:
            self.pipe.reset()
        r = None
        if mode == "race":
            r = self.pipe.step(frame, t)
            wheel, speed = r.cmd.wheel, min(r.cmd.speed, self._race_cap)
        elif mode == "manual":
            fresh = time.perf_counter() - self._joy_wall <= self.cfg.joy_timeout_s
            wheel, speed = self._joy if fresh else (self._joy[0], 0.0)
        else:
            wheel, speed = 50.0, 0.0
        if not (math.isfinite(wheel) and math.isfinite(speed)):
            raise ValueError(f"non-finite command wheel={wheel} speed={speed}")
        t_step = time.perf_counter()
        with self._lock:                            # a kill may have landed meanwhile
            if self.status.mode != mode:
                wheel, speed = 50.0, 0.0
                mode = self.status.mode
            self._send(wheel, speed)
            stage_row = getattr(self.car, "stage_row", None)
            stage = stage_row(t_step, time.perf_counter()) if stage_row is not None else None
            self._ms.append((time.perf_counter() - w0) * 1e3)
            st = self.status
            st.t, st.frame, st.watchdog = t, idx, False
            if mode == "race" and self._race_t0 is not None:
                st.race_left_s = max(0.0, self.cfg.race_s - (t - self._race_t0))
                st.laps = self._race_laps()
            else:
                st.race_left_s = None
            if self.truth is not None:
                st.extra = self.truth()
            rec, rec_idx, rec_t = self._recorder_for(frame, t)
        self._enqueue(_Out(frame, t, idx, wheel, speed, mode, r, rec, rec_idx, rec_t, stage))
        if mode == "race" and st.race_left_s == 0.0:
            with self._lock:
                st.message = f"race finished: {st.recording}"
                self._end_race()
                st.mode = "idle"
            self._send(50.0, 0.0)

    def _laps_total(self) -> int | None:
        return None if self.lap_count is None else int(self.lap_count())

    def _race_laps(self) -> int | None:
        """REQ-69: loops completed since the race started; None without lap counting. The
        last race's count stays shown after it ends, until the next race starts."""
        n = self._laps_total()
        if n is None:
            return None
        if n < self._lap0:                     # source restarted (new SimCar): count from 0
            self._lap0 = 0
        return n - self._lap0

    def _recorder_for(self, frame: np.ndarray, t: float):
        """Opens a pending recorder on its first frame (it needs the size); returns
        (recorder, frame index in the bundle, time) or (None, ...)."""
        pending = self._pending_rec
        if pending is not None and self._rec is None:
            h, w = frame.shape[:2]
            fps = getattr(self.car, "fps", None) or self.cfg.fps_hint
            self._pending_rec = None
            extra = tuple(getattr(self.pipe, "debug_fields", lambda: ())()) + tuple(getattr(self.car, "debug_fields", ()))
            self._rec = RaceRecorder(pending, fps, (w, h), debug_extra=extra)
            self._rec_idx = 0
        if self._rec is None:
            return None, 0, 0.0
        i = self._rec_idx
        self._rec_idx += 1
        return self._rec, i, t

    def _enqueue(self, item: _Out) -> None:
        depth = self._out_q.qsize()
        self._q_max = max(self._q_max, depth)
        if item.rec is None and depth >= self.cfg.stream_q_max:
            self.status.stream_drops += 1     # the phone view takes the next frame, never a backlog
            return
        try:
            self._out_q.put_nowait(item)
        except queue.Full:                    # never block the control thread for long
            if item.rec is None:
                return                        # a stream-only frame: skip it
            try:
                self._out_q.put(item, timeout=0.2)
            except queue.Full:
                self._fault("output queue full: bundle frame dropped")

    def _output_loop(self) -> None:
        while True:
            item = self._out_q.get()
            if item is None:
                break
            try:
                self._output_item(item)
            except Exception as e:  # noqa: BLE001  one bad frame must not stop the stream
                self.status.message = f"output: {type(e).__name__}: {e}"
        with self._jpeg_cond:
            self._jpeg_cond.notify_all()

    def _output_item(self, item: _Out) -> None:
        if item.rec_idx < 0:                       # close marker
            self._close_rec(item.rec)
            return
        rec = item.rec if item.rec is not None and not item.rec.closed else None   # late frame: drop
        if self._stop.is_set() and rec is None:
            return                                 # shutting down: only flush bundle frames
        dc = self.pipe.det_cfg
        y_top = dc.scan_top * dc.proc_h
        r = item.r
        ms = {"det": r.ms["det"], "all": r.ms["total"]} if r is not None else None
        lines = [f"{item.mode.upper()}  wheel {item.wheel:.0f}%  speed {item.speed:.0f}%"]
        info = {"lines": lines}
        if r is not None:
            info.update(det=r.det, active=r.active, trust=r.trust, sanity=r.sanity)
        ovl = draw_overlay(item.frame, r.state if r is not None else None, item.wheel, item.speed,
                           (dc.proc_w, dc.proc_h), y_top, ms, copy=True, info=info)
        if rec is not None:
            d = debug_row(r) if r is not None else {}
            if item.stage:
                d.update(item.stage)
            try:
                rec.write(item.rec_idx, item.rec_t, item.wheel, item.speed,
                          original=item.frame, overlay=ovl, debug=d)
            except Exception as e:  # noqa: BLE001  a bundle error must not stop the stream
                self.status.message = f"recorder: {e}"
        now = time.perf_counter()
        if self._out_q.qsize() > 2 and now - self._last_jpeg < 0.2:
            return                                 # catching up: skip stream frames, not bundle frames
        self._last_jpeg = now
        h, w = ovl.shape[:2]
        if w > self.cfg.stream_width:
            ovl = cv2.resize(ovl, (self.cfg.stream_width, round(h * self.cfg.stream_width / w)),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", ovl, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
        if ok:
            with self._jpeg_cond:
                self._jpeg, self._jpeg_seq = buf.tobytes(), self._jpeg_seq + 1
                self._jpeg_cond.notify_all()

    _last_jpeg = 0.0

    def _close_rec(self, rec: RaceRecorder) -> None:
        if rec.closed:
            return
        meta = dict(self._rec_meta)
        try:
            rec.close(meta)
        except Exception as e:  # noqa: BLE001
            self.status.message = f"recorder close: {e}"
            return
        self.status.message = f"saved {rec.dir.name}"

    def _watchdog_loop(self) -> None:
        stat_wall = time.perf_counter()
        while not self._stop.wait(0.05):
            try:
                stat_wall = self._watchdog_tick(stat_wall)
            except Exception as e:  # noqa: BLE001  the watchdog must outlive any one error
                self._fault(f"watchdog: {type(e).__name__}: {e}")

    def _watchdog_tick(self, stat_wall: float) -> float:
        now = time.perf_counter()
        mode = self.status.mode
        lost = now - self._client_wall > self.cfg.client_timeout_s
        self.status.client_ok = not lost
        if mode in ("manual", "race") and self.cfg.require_client and lost                 and (mode == "manual" or self.cfg.race_client_kill):
            self.kill("client lost")
            return stat_wall
        if now - self._last_frame_wall > self.cfg.frame_timeout_s:
            # No frames: the control thread sends nothing, so re-assert 0 % every tick in every
            # mode. A killed / idle car gets active neutral too, not silence (the car's own
            # failsafe is ~1 s and a lost kill packet must not be the last word).
            with self._lock:
                wheel = self.status.wheel if mode in ("manual", "race") else 50.0
                self._send(wheel, 0.0)
                self.status.watchdog = mode in ("manual", "race")
        if now - stat_wall >= 1.0:                  # 1 s stats: fps and control-thread ms
            ms, self._ms = self._ms, []
            self.status.fps = round(len(ms) / (now - stat_wall), 1)
            self.status.proc_ms = round(float(np.median(ms)), 2) if ms else 0.0
            self.status.out_q, self._q_max = self._q_max, self._out_q.qsize()
            stat_wall = now
        return stat_wall

    # ---------------- bundles ----------------
    def bundles(self) -> list[dict]:
        root = self.cfg.races_dir
        out = []
        for d in sorted(root.glob("web_*"), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.is_dir() and (d / "summary.json").exists():
                out.append({"id": d.name, "files": sorted(p.name for p in d.iterdir() if p.is_file())})
        return out

    def bundle_zip(self, name: str) -> Path:
        d = (self.cfg.races_dir / name).resolve()
        if d.parent != self.cfg.races_dir.resolve() or not d.name.startswith("web_") or not d.is_dir():
            raise FileNotFoundError(name)
        z = d.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(d.iterdir()):
                if p.is_file():
                    zf.write(p, f"{d.name}/{p.name}")
        return z
