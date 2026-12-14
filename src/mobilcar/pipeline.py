"""The control pipeline, shared by every input (REQ-02):

    frame -> resize -> fixed CROP -> horizon -> ROI warp (bird's-eye)
          -> lane detection -> control (near: steering, far: speed)
          -> overlay on the crop

v0.4: the frame is cut at one fixed row (roi.crop_row) right after the resize,
so every frame has the same size and the same trapezoid. Everything after
that, and both saved videos, use only the cropped frame.

Three ways to run it:
  run_video()  - a recorded video file (offline, never sends UDP)
  run_image()  - a single still image (offline)
  run_live()   - the car's RTSP stream; sends UDP only when drive=True
"""

from __future__ import annotations

import signal
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .config import Config, derive_steer_curve
from .controller import Command, Controller
from .lane_detector import Detection, LaneDetector
from .obstacle_detector import Obstacle, ObstacleDetector
from .odometry import GroundMotionMeter, SpeedMeter
from .overlay import draw_overlay
from .recorder import AsyncRecorderWriter, Recorder, make_run_dir
from .roi import Roi, crop_row
from .stream import FrozenDetector, describe_capture, frame_is_valid, open_capture
from .timing import StreamCounters, TimingLog


_LAST = object()   # redraw(): "use the last result"


@dataclass
class StepResult:
    frame: np.ndarray        # the CROPPED camera frame (what is saved as original)
    horizon_row: int         # row of the cropped frame where the visible road ends
    overlay: np.ndarray      # the cropped frame with the overlay
    detection: Detection
    command: Command
    y0: int = 0              # first row of the crop in the resized (640x360) frame
    roi: Roi | None = None   # trapezoid in crop coordinates
    obstacles: list[Obstacle] = field(default_factory=list)


@dataclass
class Cropped:
    """A resized frame cut at the fixed crop row."""
    frame: np.ndarray
    y0: int


class LanePipeline:
    """One object = one run. Call step(frame, t) for every processed frame."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        v, r = cfg.video, cfg.roi
        self.size = (v.work_width, v.work_height)
        self.y0 = crop_row(r, v.work_height)     # fixed crop row (0 = no crop)
        self.roi = Roi.cropped(r, *self.size)    # the same trapezoid for every frame
        self.detector = LaneDetector(cfg.detector, r.bird_width, r.bird_height)
        half_corr = 0.5 * cfg.controller.vehicle_width_px + cfg.controller.obstacle_safety_margin_px
        self.obstacle_detector = ObstacleDetector(cfg.obstacle, vehicle_half_corridor_px=half_corr)
        cfg.controller.steer_curve = derive_steer_curve(cfg)
        if cfg.lap.enabled:
            from .lap_controller import LapController
            self.controller = LapController(cfg, r.bird_width, r.bird_height)
        else:
            self.controller = Controller(cfg.controller, r.bird_width, r.bird_height)
        self.ground_meter = GroundMotionMeter() if cfg.lap.enabled and cfg.lap.visual_motion else None
        self.speed_meter = SpeedMeter(r.bird_height) if cfg.controller.measure_speed else None
        self.last: StepResult | None = None

    def resize(self, frame: np.ndarray) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame

    def crop(self, frame: np.ndarray) -> Cropped:
        """Resize, then cut at the fixed crop row (a view, no copy, ~0 ms)."""
        frame = self.resize(frame)
        return Cropped(frame[self.y0:], self.y0)

    def _draw(self, c: Cropped, roi: Roi, det, cmd, horizon, obstacles=None) -> np.ndarray:
        return draw_overlay(c.frame, roi, det, cmd, self.cfg.overlay.show_birdseye, horizon,
                            ref_height=self.size[1], obstacles=obstacles)

    def step(self, frame: np.ndarray | Cropped, t: float, *, render: bool = True) -> StepResult:
        """Process one frame (raw, or already cropped by crop())."""
        c = frame if isinstance(frame, Cropped) else self.crop(frame)
        roi = self.roi
        horizon = roi.find_horizon(c.frame)                    # safety inside the trapezoid
        bird = roi.warp(c.frame, horizon)                      # blanking only in the bird's-eye source
        if self.ground_meter is not None:
            motion = self.ground_meter.update(c.frame, t, horizon, roi, self.controller.bird_to_car)
            self.controller.observe_ground_motion(motion, t)
        if self.speed_meter is not None:
            self.controller.observe_speed(self.speed_meter.update(bird, t), t)
        det = self.detector.detect(bird, roi.visible_top_bird(horizon))
        obstacles = self.obstacle_detector.detect(c.frame, roi, det, horizon)
        cmd = self.controller.update(det, t, obstacles=obstacles)
        over = self._draw(c, roi, det, cmd, horizon, obstacles) if render else c.frame
        self.last = StepResult(c.frame, horizon, over, det, cmd, c.y0, roi, obstacles)
        return self.last

    def render_result(self, result: StepResult) -> np.ndarray:
        """Draw an already processed frame without repeating horizon/detection."""
        result.overlay = self._draw(Cropped(result.frame, result.y0), result.roi or self.roi,
                                    result.detection, result.command, result.horizon_row, result.obstacles)
        return result.overlay

    def redraw(self, frame: np.ndarray | Cropped, result: StepResult | None | object = _LAST) -> np.ndarray:
        """Overlay of a result (default: the LAST one) on a frame that was not
        processed, cropped the same way. result=None: no result yet, plain frame."""
        c = frame if isinstance(frame, Cropped) else self.crop(frame)
        if result is _LAST:
            result = self.last
        if result is None:
            return c.frame.copy()
        roi = self.roi
        return self._draw(c, roi, result.detection, result.command, roi.find_horizon(c.frame),
                          result.obstacles)


def _show(window: str, img: np.ndarray) -> bool:
    """Show a frame; returns False if the user pressed q / ESC."""
    cv2.imshow(window, img)
    key = cv2.waitKey(1) & 0xFF
    return key not in (ord("q"), 27)


# ------------------------------------------------------------------ offline
def run_video(path: str, cfg: Config, out_base: str = "outputs", show: bool = False,
              process_every: int = 1, max_frames: int | None = None,
              record: bool = False) -> Path:
    """Run on a recorded video file. Time comes from the frame index, so the
    same video + config always gives the same CSV (NFR-05). No UDP is sent.
    commands.csv is always written; original.mp4 / overlay.mp4 only if record."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    run_dir = make_run_dir(out_base)
    rec = Recorder(run_dir, fps, save_original=record, save_overlay=record)
    from .asg_engine import make_pipeline
    pipe = make_pipeline(cfg)
    index = 0
    try:
        while max_frames is None or index < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = index / fps
            c = pipe.crop(frame)
            rec.write_original(c.frame)
            if index % process_every == 0:
                res = pipe.step(c, t)
                over, processed = res.overlay, True
            else:
                over = pipe.redraw(c) if (record or show) else None   # skip when nobody sees it
                processed = False
            cmd = pipe.last.command
            rec.log(t, index, cmd.wheel, cmd.speed, processed)
            if over is not None:
                rec.write_overlay(over)
            if show and not _show("mobilcar (q = quit)", over):
                break
            index += 1
    finally:
        cap.release()
        rec.close()
        if show:
            cv2.destroyAllWindows()
    print(f"Processed {index} frames -> {run_dir}")
    return run_dir


def run_image(path: str, cfg: Config, out_path: str | None = None,
              crop: tuple[int, int, int, int] | None = None) -> tuple[Path, StepResult]:
    """Run one still image (crop = x0, y0, x1, y1 in pixels, optional)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {path}")
    if crop:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
    pipe = LanePipeline(cfg)
    pipe.controller.last_speed = 100.0   # a still image has no speed ramp: show the planned Speed
    res = pipe.step(img, 0.0)
    out = Path(out_path) if out_path else Path("outputs") / (Path(path).stem + "_overlay.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), res.overlay)
    return out, res


# ------------------------------------------------------------------ live
class FrameReader(threading.Thread):
    """Reads EVERY frame from the stream in the background (so the RTSP buffer
    never builds up), cuts it at the fixed crop row, saves the crop to
    original.mp4 (only when recording) and keeps the newest crop for the
    pipeline. Reconnects when the stream drops (REQ-24).

    Optional (config `stream`, `timing`; all off = exactly as before):
      validate_frames  None / wrong-shape frames are dropped and counted
      frozen_check     a stream repeating one picture does not feed on_frame
                       (the REQ-23 watchdog), see stream.FrozenDetector
      timing           arrival / reader-work times per frame for TimingLog"""

    def __init__(self, url: str, cfg: Config, rec: Recorder, pipe: "LanePipeline", on_frame=None,
                 opener=None, write_original=None, counters: StreamCounters | None = None,
                 timing: TimingLog | None = None, is_moving=None):
        super().__init__(daemon=True)
        self.url, self.cfg, self.rec, self.pipe, self.on_frame = url, cfg, rec, pipe, on_frame
        self.opener = opener or (lambda url: open_capture(url, cfg))   # sim: SimCapture
        self.write_original = write_original or rec.write_original     # lean: queued, off this thread
        self.counters = counters or StreamCounters()
        self.timing = timing
        self.is_moving = is_moving or (lambda: True)
        s = cfg.stream
        self.validate = s.validate_frames
        self.max_bad = max(1, s.max_bad_frames)
        self.frozen = FrozenDetector(s.frozen_frames, s.frozen_diff) if s.frozen_check else None
        self.lock = threading.Lock()
        self.latest: tuple[int, float, Cropped] | None = None
        self.pending: list[tuple[int, float, Cropped]] = []   # frames not yet logged / drawn
        self.arrivals: dict[int, tuple[float, float]] = {}    # timing only: index -> (t_arrive, reader_ms)
        self.running = True
        self.t0 = time.monotonic()
        self.count = 0
        self.first_t: float | None = None   # arrival time of the first / last frame:
        self.last_t: float | None = None    # the measured stream fps for the videos

    def run(self) -> None:
        first_open = True
        while self.running:
            cap = self.opener(self.url)
            set_ok = cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                print(f"Cannot open {self.url} - retrying (is the laptop on the car's WiFi?)")
                time.sleep(self.cfg.video.reconnect_delay_s)
                continue
            if not first_open:
                self.counters.reconnects += 1
            if first_open and (self.cfg.stream.low_delay or self.timing is not None):
                print(describe_capture(cap, set_ok))
            first_open = False
            ref_shape = None
            bad_in_row = 0
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    print("Stream dropped - reconnecting (car gets Speed 0 meanwhile).")
                    break
                t_arrive = time.perf_counter() if self.timing is not None else 0.0
                self.counters.frames_read += 1
                if self.validate:
                    if not frame_is_valid(frame, ref_shape):
                        self.counters.bad_frames += 1
                        bad_in_row += 1
                        if bad_in_row >= self.max_bad:
                            print(f"{bad_in_row} bad frames in a row - reconnecting.")
                            break
                        continue
                    bad_in_row = 0
                    if ref_shape is None:
                        ref_shape = frame.shape
                t = time.monotonic() - self.t0
                c = self.pipe.crop(frame)          # resize + fixed crop
                self.write_original(c.frame)
                frozen = False
                if self.frozen is not None:
                    frozen = self.frozen.update(c.frame, moving=bool(self.is_moving()))
                    if frozen:
                        self.counters.frozen_frames += 1
                with self.lock:
                    self.latest = (self.count, t, c)
                    self.pending.append((self.count, t, c))
                    if self.timing is not None:
                        self.arrivals[self.count] = (t_arrive, (time.perf_counter() - t_arrive) * 1000.0)
                    if self.first_t is None:
                        self.first_t = t
                    self.last_t = t
                if self.timing is not None:
                    self.timing.note_arrival(t_arrive)
                self.count += 1
                if self.on_frame and not frozen:
                    self.on_frame()
            cap.release()
            time.sleep(self.cfg.video.reconnect_delay_s)

    def pop_arrival(self, index: int) -> tuple[float, float] | None:
        """timing only: (t_arrive, reader_ms) of a frame, then forget it."""
        with self.lock:
            return self.arrivals.pop(index, None)

    def measured_fps(self) -> float | None:
        """Frames per second of the stream as received (None if < 2 frames)."""
        with self.lock:
            if self.count < 2 or self.first_t is None or self.last_t <= self.first_t:
                return None
            return (self.count - 1) / (self.last_t - self.first_t)

    def take(self):
        """Return (newest frame or None, list of frames since the last call)."""
        with self.lock:
            latest, pending = self.latest, self.pending
            self.latest, self.pending = None, []
        return latest, pending


def _say(msg: str) -> None:
    try:
        print(msg, flush=True)
    except OSError:                         # the Terminal window is already gone
        pass


# SIGTSTP = Ctrl+Z: it used to suspend the run (car's commands stop, nothing saved);
# now it stops and saves like Ctrl+C.
_STOP_SIGNALS = tuple(getattr(signal, n) for n in ("SIGINT", "SIGHUP", "SIGTERM", "SIGTSTP")
                      if hasattr(signal, n))


def _set_handlers(handler) -> dict:
    """Set `handler` (a function, or a dict signal -> handler) for the stop signals;
    returns the previous ones. Only possible in the main thread (else: no change)."""
    old = {}
    for sig in _STOP_SIGNALS:
        h = handler.get(sig) if isinstance(handler, dict) else handler
        if h is None:
            continue
        try:
            old[sig] = signal.signal(sig, h)
        except (ValueError, OSError):       # not the main thread
            pass
    return old


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def run_live(url: str, cfg: Config, out_base: str = "outputs", drive: bool = False,
             show: bool = True, seconds: float | None = None, record: bool = False,
             opener=None, link=None, run_dir: Path | None = None, map_drive: int | None = None,
             board_cm=None) -> Path:
    """Run on the car's RTSP stream. UDP commands are sent ONLY if drive=True.
    commands.csv is always written; original.mp4 / overlay.mp4 only if record.
    When recording, overlay.mp4 gets a frame for EVERY camera frame (a frame
    that was not processed gets the previous result drawn on it), so both
    videos and the CSV have the same frames, saved at the measured stream fps.

    Optional, all off by default (config `stream`, `timing`, `live`):
      timing.enabled  per-frame timing + counters (timing.csv, console line)
      live.lean       with record: the disk writes and the redraw of skipped
                      frames run on a recorder thread (bounded queue that
                      drops, never blocks), and no bird's-eye inset"""
    from .asg_engine import AsgPipeline, make_pipeline
    pipe = make_pipeline(cfg)
    mapped = None
    if map_drive is not None:
        if map_drive not in (18, 19, 20, 21) or not isinstance(pipe, AsgPipeline):
            raise ValueError("Mapped driving requires an ASG4 profile and demo 18, 19, 20 or 21.")
        from .mapped_drive import MappedDrive, map_line

        if map_drive == 18:
            from .demo18 import Demo18Drive

            mapped = Demo18Drive.for_live(pipe, accelerate=False)
        elif map_drive == 19:                   # room map: display only, in its own thread
            from .room_map import RoomMapDrive

            mapped = RoomMapDrive.for_live(pipe, accelerate=False)
            mapped.learner.board_cm = board_cm
        else:
            mapped = MappedDrive.for_live(pipe, accelerate=map_drive == 21)
    run_dir = run_dir or make_run_dir(out_base)
    rec = Recorder(run_dir, cfg.video.live_fps, save_original=record, save_overlay=record)
    counters = StreamCounters()
    tcfg = cfg.timing
    timing = TimingLog(run_dir, tcfg, counters) if tcfg.enabled else None
    lean = cfg.live.lean
    writer = None
    if lean and record:
        writer = AsyncRecorderWriter(rec, cfg.live.record_queue, counters)
        writer.start()
    birdseye_was = cfg.overlay.show_birdseye
    if lean and cfg.live.hide_birdseye:
        cfg.overlay.show_birdseye = False             # restored in finally
    if link is None and drive:
        from .car_link import CarLink
        link = CarLink(cfg.car)
    if link is not None:
        link.start()
        print("DRIVE MODE: sending commands. Press q / Ctrl+C to stop.")
    else:
        print("Watch-only mode: no commands are sent (add --drive to drive).")
    if opener is None and cfg.stream.source == "udp":
        from .udp_video import LiveOpener

        def to_rtsp_delay():
            lat = cfg.stream.rtsp_latency_s
            if isinstance(pipe, AsgPipeline):
                pipe.set_latency(lat)
            else:
                pipe.controller.cfg.latency_s = lat
                cfg.lap.latency_s = lat
        opener = LiveOpener(cfg, on_fallback=to_rtsp_delay)
    if isinstance(pipe, AsgPipeline):
        print(f"Engine: ASG4 (detector + edge tracker + PD, delay model {pipe.latency_s()} s).")
    # frozen-frame check: a stopped car may legitimately see an unchanging picture
    is_moving = (lambda: link.speed > 0.0) if link is not None else None
    reader = FrameReader(url, cfg, rec, pipe, on_frame=link.frame_received if link else None,
                         opener=opener, write_original=writer.put_original if writer else None,
                         counters=counters, timing=timing, is_moving=is_moving)
    reader.start()
    wheel, speed = 50.0, 0.0
    t_start = time.monotonic()
    # a closed Terminal window (SIGHUP) or kill (SIGTERM) stops the run like Ctrl+C:
    # the car gets Speed 0 and the run is saved
    saved_handlers = _set_handlers({s: _raise_interrupt for s in _STOP_SIGNALS if s != signal.SIGINT})
    try:
        while seconds is None or time.monotonic() - t_start < seconds:
            latest, pending = reader.take()
            if latest is None:
                time.sleep(0.002)
                continue
            t_take = time.perf_counter() if timing else 0.0
            idx, t, frame = latest
            prev = pipe.last                    # result in force for the skipped frames
            res = pipe.step(frame, t, render=False)
            display_only = map_drive in (18, 19)
            if mapped is not None:
                latency = pipe.latency_s()
                if latency is not None and latency != mapped.motion.p.latency_s:
                    mapped.motion.p = replace(mapped.motion.p, latency_s=latency)
                camera = pipe.curve.cl if pipe.curve is not None else None
                if not display_only:
                    line, tier = map_line(res, camera, mapped.learner.project)
                    mapped.observe(res.frame, t, line, tier)
                    base = res.command
                    res.command = mapped.command(pipe, res, line, tier, t)
                    if res.command is not base:
                        pipe._set_history(t, wheel=res.command.wheel, speed=res.command.speed)
                    mapped.issued(t, res.command.wheel, res.command.speed)
            t_step = time.perf_counter() if timing else 0.0
            if link:                            # send first: lowest delay (NFR-03)
                link.set_command(res.command.wheel, res.command.speed)
            t_cmd = time.perf_counter() if timing else 0.0
            if map_drive == 19:                  # hand over only; the map thread does the work
                line, tier = mapped.measure(res)
                mapped.submit(res.frame.copy(), t, line, tier, res.command.wheel, res.command.speed)
            elif display_only:
                line, tier = mapped.measure(res)
                mapped.observe(res.frame, t, line, tier)
                mapped.issued(t, res.command.wheel, res.command.speed)
            if show or record:
                pipe.render_result(res)  # display work follows the steering command
                if display_only:
                    res.overlay = mapped.draw_overlay(res.overlay)
            for p_idx, p_t, p_c in pending:     # REQ-16: a row for every original frame
                if p_idx == idx:
                    wheel, speed = res.command.wheel, res.command.speed
                    rec.log(p_t, p_idx, wheel, speed, True)
                    if record:
                        if writer:
                            writer.put_overlay(res.overlay)
                        else:
                            rec.write_overlay(res.overlay)
                else:
                    rec.log(p_t, p_idx, wheel, speed, False)
                    if record:
                        if writer:              # lean: drawn on the recorder thread
                            writer.put_redraw(pipe.redraw, p_c, prev)
                        else:
                            rec.write_overlay(pipe.redraw(p_c, prev))
            keep_going = True
            if show:
                shown = res.overlay
                if mapped is not None and map_drive != 18:
                    phase = "LEARNING" if mapped.complete_laps == 0 else (
                        "MAP ASSIST" if mapped.assisted else "CAMERA")
                    label = f"DEMO {map_drive}  LAP {mapped.complete_laps + 1}  {phase}"
                    if mapped.boost:
                        label += f"  +{mapped.boost:.0f} speed"
                    cv2.putText(shown, label, (8, 37), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (120, 255, 190), 2, cv2.LINE_AA)
                if timing and tcfg.overlay:     # live window only, never in the saved videos
                    shown = shown.copy()
                    cv2.putText(shown, f"in {timing.fps_in():.0f} / proc {timing.fps_proc():.0f} fps  "
                                       f"lat {timing.last_total_ms():.0f} ms", (8, 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                keep_going = _show("mobilcar LIVE (q = quit)", shown)
            if timing:
                arrived = reader.pop_arrival(idx)
                for p_idx, _, _ in pending:     # forget the skipped ones (keeps the dict small)
                    if p_idx != idx:
                        reader.pop_arrival(p_idx)
                t_arrive, reader_ms = arrived if arrived else (t_take, 0.0)
                timing.log(idx, t_arrive, t_take, t_step, t_cmd if link else t_step,
                           time.perf_counter(), reader_ms, len(pending) - 1)
            if not keep_going:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Saving the videos takes a few seconds: a second Ctrl+C (or a closed Terminal
        # window) used to kill it halfway, which left only .raw files and an empty CSV.
        _set_handlers(signal.SIG_IGN)
        if record:
            _say("Saving the run - please wait, do not press Ctrl+C or close the window...")
        reader.running = False
        if link:
            link.stop()
        reader.join(timeout=2.0)
        if writer:
            writer.close()                      # write what is still queued, before rec.close()
        fps = reader.measured_fps()
        if fps:
            # videos play at the real stream speed; 2 decimals keep the mp4
            # time base within what the MPEG-4 encoder accepts
            rec.fps = round(fps, 2)
        rec.close()
        cfg.overlay.show_birdseye = birdseye_was
        if timing:
            timing.close()
        if map_drive == 19:
            mapped.close()
        if map_drive in (18, 19):
            mapped.save(run_dir / "lap_map.json")
        if show:
            cv2.destroyAllWindows()
        _set_handlers(saved_handlers)
    print(f"Run saved to {run_dir}")
    return run_dir


# ------------------------------------------------------------------ simulator
def apply_sim_settings(cfg: Config) -> None:
    """The settings that differ in the simulator, in ONE place (see SimConfig):
    its camera (horizon at another row), its paint (white after the recolor)
    and its start (on the start line). The car's settings are not touched."""
    from .roi import move_trapezoid_to_vp, widen_trapezoid
    s = cfg.sim
    cfg.roi.crop_enabled = s.crop_enabled
    cfg.roi.horizon_auto = s.horizon_auto               # avoid false early cutoffs on changing sim ground
    cfg.roi.horizon_adaptive = s.adaptive_horizon          # grey / tan asphalt is not the mat
    move_trapezoid_to_vp(cfg.roi, s.vp_x, s.vp_y, s.roi_top_gap)
    widen_trapezoid(cfg.roi, s.lane_scale)                 # cover the full 2-lane road in bird's-eye view
    # Scale horizontal BEV geometry parameters to match lane_scale (reference: 0.76 -> half_lane 140 px)
    h_scale = 0.76 / max(s.lane_scale, 0.2)
    cfg.detector.half_lane_px = max(30, int(round(cfg.detector.half_lane_px * h_scale)))
    cfg.detector.boundary_match_px = max(25.0, cfg.detector.boundary_match_px * h_scale)
    cfg.detector.white_v_min = s.paint_v_min               # sim paint is V >= 220
    cfg.detector.center_any_color = not s.white_only
    if s.white_only:
        cfg.detector.curb_requires_contrast = True         # yellow-green grass fills the curb mask on Warren
    cfg.detector.road_check = s.road_check                 # the sim road is not the dark mat
    cfg.controller.lookahead_far_frac = s.lookahead_far_frac
    cfg.controller.start_creep_speed = s.start_creep_speed  # the sim starts on the start line
    cfg.controller.start_creep_s = s.start_creep_s
    cfg.controller.steer_gain = cfg.controller.steer_gain / max(h_scale, 0.35) * 0.65
    cfg.controller.curve_straight_deg = max(4.5, cfg.controller.curve_straight_deg * max(h_scale, 0.55))
    cfg.controller.curve_sharp_deg = max(14.0, cfg.controller.curve_sharp_deg * max(h_scale, 0.45))
    cfg.controller.vehicle_width_px = max(24.0, cfg.controller.vehicle_width_px * h_scale)
    cfg.controller.obstacle_safety_margin_px = max(6.0, cfg.controller.obstacle_safety_margin_px * h_scale)
    cfg.controller.avoid_max_lateral_slope = 0.85
    cfg.obstacle.enabled = True                            # enable obstacle detection & avoidance in simulator profile
    cfg.controller.avoidance_enabled = True


def run_sim(cfg: Config, scene: str | None = None, out_base: str = "outputs", show: bool = True,
            seconds: float | None = None, record: bool = False) -> Path:
    """Drive the Donkey Car Simulator (REQ-17) with exactly the live pipeline:
    the same FrameReader, LanePipeline, heartbeat and watchdog as on the car.
    Adds sim_telemetry.csv (cte, speed, hit, laps per frame) and
    sim_summary.json (laps, lap times) for the benchmark (REQ-18)."""
    import csv
    import json
    from .sim_link import SimCapture, SimLink, SimSession

    apply_sim_settings(cfg)
    session = SimSession(cfg.sim, scene)
    print(f"Connecting to the simulator at {cfg.sim.host}:{cfg.sim.port}, scene '{session.scene}' ...")
    session.start()
    run_dir = make_run_dir(out_base)
    link = SimLink(cfg.car, session)
    try:
        run_live(f"sim://{session.scene}", cfg, out_base, show=show, seconds=seconds, record=record,
                 opener=lambda url: SimCapture(session), link=link, run_dir=run_dir)
    finally:
        session.close()
    s = session.state
    with open(run_dir / "commands.csv", encoding="utf-8") as f:
        n_rows = max(0, sum(1 for _ in f) - 1)
    log = s.log[:n_rows]     # frames read after the loop ended have no command row
    t0 = log[0][0] if log else 0.0
    with open(run_dir / "sim_telemetry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "sim_time", "sim_frame", "cte", "speed", "hit", "laps"])
        for wall, st, fid, cte, speed, hit, laps in log:
            w.writerow([f"{wall - t0:.3f}", f"{st:.3f}", fid, f"{cte:.4f}", f"{speed:.4f}", hit, laps])
    ctes = [abs(row[3]) for row in log]
    # real-time factor: simulator seconds per wall-clock second. About 1.0 means
    # the simulator runs in real time on this computer; much less means the
    # computer is too slow to render it, and the timing does not match the car.
    rtf = None
    if len(log) >= 2 and log[-1][0] > log[0][0]:
        rtf = round((log[-1][1] - log[0][1]) / (log[-1][0] - log[0][0]), 3)
    summary = {"scene": session.scene, "frames": len(log), "real_time_factor": rtf, "laps": s.laps,
               "lap_times_s": [round(t, 2) for t in s.lap_times],
               "best_lap_s": round(min(s.lap_times), 2) if s.lap_times else None,
               "max_abs_cte": round(max(ctes), 3) if ctes else None,
               "mean_abs_cte": round(sum(ctes) / len(ctes), 3) if ctes else None,
               "hits": sorted({row[5] for row in log} - {"none"})}
    (run_dir / "sim_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Simulator: {summary['laps']} laps, lap times {summary['lap_times_s']} s, "
          f"real-time factor {rtf}")
    if rtf is not None and rtf < 0.8:
        print("WARNING: the simulator runs slower than real time on this computer "
              "(GPU needed); timing does not match the real car.")
    return run_dir
