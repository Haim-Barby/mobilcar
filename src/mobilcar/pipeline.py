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

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .controller import Command, Controller
from .lane_detector import Detection, LaneDetector
from .obstacle_detector import Obstacle, ObstacleDetector
from .overlay import draw_overlay
from .recorder import Recorder, make_run_dir
from .roi import Roi, crop_row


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
        self.controller = Controller(cfg.controller, r.bird_width, r.bird_height)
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

    def step(self, frame: np.ndarray | Cropped, t: float) -> StepResult:
        """Process one frame (raw, or already cropped by crop())."""
        c = frame if isinstance(frame, Cropped) else self.crop(frame)
        roi = self.roi
        horizon = roi.find_horizon(c.frame)                    # safety inside the trapezoid
        bird = roi.warp(c.frame, horizon)                      # blanking only in the bird's-eye source
        det = self.detector.detect(bird, roi.visible_top_bird(horizon))
        obstacles = self.obstacle_detector.detect(c.frame, roi, det, horizon)
        cmd = self.controller.update(det, t, obstacles=obstacles)
        over = self._draw(c, roi, det, cmd, horizon, obstacles)
        self.last = StepResult(c.frame, horizon, over, det, cmd, c.y0, roi, obstacles)
        return self.last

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
    pipe = LanePipeline(cfg)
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
    pipeline. Reconnects when the stream drops (REQ-24)."""

    def __init__(self, url: str, cfg: Config, rec: Recorder, pipe: "LanePipeline", on_frame=None,
                 opener=None):
        super().__init__(daemon=True)
        self.url, self.cfg, self.rec, self.pipe, self.on_frame = url, cfg, rec, pipe, on_frame
        self.opener = opener or (lambda url: cv2.VideoCapture(url))   # sim: SimCapture
        self.lock = threading.Lock()
        self.latest: tuple[int, float, Cropped] | None = None
        self.pending: list[tuple[int, float, Cropped]] = []   # frames not yet logged / drawn
        self.running = True
        self.t0 = time.monotonic()
        self.count = 0
        self.first_t: float | None = None   # arrival time of the first / last frame:
        self.last_t: float | None = None    # the measured stream fps for the videos

    def run(self) -> None:
        while self.running:
            cap = self.opener(self.url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                print(f"Cannot open {self.url} - retrying (is the laptop on the car's WiFi?)")
                time.sleep(self.cfg.video.reconnect_delay_s)
                continue
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    print("Stream dropped - reconnecting (car gets Speed 0 meanwhile).")
                    break
                t = time.monotonic() - self.t0
                c = self.pipe.crop(frame)          # resize + fixed crop
                self.rec.write_original(c.frame)
                with self.lock:
                    self.latest = (self.count, t, c)
                    self.pending.append((self.count, t, c))
                    if self.first_t is None:
                        self.first_t = t
                    self.last_t = t
                self.count += 1
                if self.on_frame:
                    self.on_frame()
            cap.release()
            time.sleep(self.cfg.video.reconnect_delay_s)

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


def run_live(url: str, cfg: Config, out_base: str = "outputs", drive: bool = False,
             show: bool = True, seconds: float | None = None, record: bool = False,
             opener=None, link=None, run_dir: Path | None = None) -> Path:
    """Run on the car's RTSP stream. UDP commands are sent ONLY if drive=True.
    commands.csv is always written; original.mp4 / overlay.mp4 only if record.
    When recording, overlay.mp4 gets a frame for EVERY camera frame (a frame
    that was not processed gets the previous result drawn on it), so both
    videos and the CSV have the same frames, saved at the measured stream fps."""
    run_dir = run_dir or make_run_dir(out_base)
    rec = Recorder(run_dir, cfg.video.live_fps, save_original=record, save_overlay=record)
    if link is None and drive:
        from .car_link import CarLink
        link = CarLink(cfg.car)
    if link is not None:
        link.start()
        print("DRIVE MODE: sending commands. Press q / Ctrl+C to stop.")
    else:
        print("Watch-only mode: no commands are sent (add --drive to drive).")
    pipe = LanePipeline(cfg)
    reader = FrameReader(url, cfg, rec, pipe, on_frame=link.frame_received if link else None,
                         opener=opener)
    reader.start()
    wheel, speed = 50.0, 0.0
    t_start = time.monotonic()
    try:
        while seconds is None or time.monotonic() - t_start < seconds:
            latest, pending = reader.take()
            if latest is None:
                time.sleep(0.002)
                continue
            idx, t, frame = latest
            prev = pipe.last                    # result in force for the skipped frames
            res = pipe.step(frame, t)
            if link:                            # send first: lowest delay (NFR-03)
                link.set_command(res.command.wheel, res.command.speed)
            for p_idx, p_t, p_c in pending:     # REQ-16: a row for every original frame
                if p_idx == idx:
                    wheel, speed = res.command.wheel, res.command.speed
                    rec.log(p_t, p_idx, wheel, speed, True)
                    if record:
                        rec.write_overlay(res.overlay)
                else:
                    rec.log(p_t, p_idx, wheel, speed, False)
                    if record:
                        rec.write_overlay(pipe.redraw(p_c, prev))
            if show and not _show("mobilcar LIVE (q = quit)", res.overlay):
                break
    except KeyboardInterrupt:
        pass
    finally:
        reader.running = False
        if link:
            link.stop()
        reader.join(timeout=2.0)
        fps = reader.measured_fps()
        if fps:
            # videos play at the real stream speed; 2 decimals keep the mp4
            # time base within what the MPEG-4 encoder accepts
            rec.fps = round(fps, 2)
        rec.close()
        if show:
            cv2.destroyAllWindows()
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
    cfg.detector.single_edge_ambiguity_px = max(12.0, 25.0 * h_scale)
    cfg.detector.white_v_min = s.paint_v_min               # sim paint is V >= 220
    cfg.detector.center_any_color = not s.white_only
    if s.white_only:
        cfg.detector.curb_requires_contrast = True                 # yellow-green grass fills the curb mask on Warren
    cfg.detector.solid_center = False                      # yellow stripe is a lane boundary, not lane center
    cfg.detector.dashed_center = s.dash_center             # dashes are lane dividers unless dash_center is enabled
    cfg.detector.yellow_divider = not s.recolor_yellow     # preserve yellow divider as unambiguous left lane boundary
    cfg.detector.road_check = s.road_check                 # the sim road is not the dark mat
    cfg.controller.lookahead_far_frac = s.lookahead_far_frac
    cfg.controller.start_creep_speed = s.start_creep_speed  # the sim starts on the start line
    cfg.controller.start_creep_s = s.start_creep_s
    cfg.controller.lost_creep_speed = 12.0                 # if stopped from line loss in sim, creep slowly straight until lane is found
    cfg.controller.steer_gain = cfg.controller.steer_gain / max(h_scale, 0.35) * 0.65
    cfg.controller.curve_straight_deg = max(4.5, cfg.controller.curve_straight_deg * max(h_scale, 0.55))
    cfg.controller.curve_sharp_deg = max(14.0, cfg.controller.curve_sharp_deg * max(h_scale, 0.45))
    cfg.controller.vehicle_width_px = max(24.0, cfg.controller.vehicle_width_px * h_scale)
    cfg.controller.obstacle_safety_margin_px = max(6.0, cfg.controller.obstacle_safety_margin_px * h_scale)
    cfg.controller.avoid_max_lateral_slope = 0.85
    cfg.controller.curve_use_inner_lane = s.curve_use_inner_lane  # cut into left lane on left curves unless disabled for walled tracks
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
