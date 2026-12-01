"""The control pipeline, shared by every input (REQ-02):

    frame -> resize -> road end -> CROP to the road -> trapezoid for the crop
          -> horizon -> ROI warp (bird's-eye) -> lane detection
          -> control (near: steering, far: speed) -> overlay on the crop

v0.3: the frame is cut to the road (roi.RoadCropper) right after the resize.
Everything after that, and both saved videos, use only the cropped frame.

Three ways to run it:
  run_video()  - a recorded video file (offline, never sends UDP)
  run_image()  - a single still image (offline)
  run_live()   - the car's RTSP stream; sends UDP only when drive=True
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .controller import Command, Controller
from .lane_detector import Detection, LaneDetector
from .overlay import draw_overlay
from .recorder import Recorder, make_run_dir
from .roi import RoadCropper, Roi


@dataclass
class StepResult:
    frame: np.ndarray        # the CROPPED camera frame (what is saved as original)
    horizon_row: int         # row of the cropped frame where the visible road ends
    overlay: np.ndarray      # the cropped frame with the overlay
    detection: Detection
    command: Command
    y0: int = 0              # first row of the crop in the resized (640x360) frame
    road_end: int = 0        # row of the resized frame where the road ends
    roi: Roi | None = None   # trapezoid of this crop


@dataclass
class Cropped:
    """A resized frame cut to the road."""
    frame: np.ndarray
    y0: int
    road_end: int


class LanePipeline:
    """One object = one run. Call step(frame, t) for every processed frame."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        v, r = cfg.video, cfg.roi
        self.size = (v.work_width, v.work_height)
        self.roi = Roi(r, *self.size)            # full-frame trapezoid (crop disabled)
        self.cropper = RoadCropper(r)            # keeps the previous road end (hold)
        self.detector = LaneDetector(cfg.detector, r.bird_width, r.bird_height)
        self.controller = Controller(cfg.controller, r.bird_width, r.bird_height)
        self.last: StepResult | None = None

    def resize(self, frame: np.ndarray) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame

    def crop(self, frame: np.ndarray) -> Cropped:
        """Resize, then cut the frame to the road (uses and updates the hold)."""
        frame = self.resize(frame)
        crop, y0, end = self.cropper.crop(frame)
        return Cropped(crop, y0, end)

    def roi_for(self, c: Cropped) -> Roi:
        if not self.cfg.roi.crop_enabled:
            return self.roi
        return Roi.for_crop(self.cfg.roi, self.size[0], self.size[1], c.y0, c.road_end)

    def _draw(self, c: Cropped, roi: Roi, det, cmd, horizon) -> np.ndarray:
        return draw_overlay(c.frame, roi, det, cmd, self.cfg.overlay.show_birdseye, horizon,
                            ref_height=self.size[1])

    def step(self, frame: np.ndarray | Cropped, t: float) -> StepResult:
        """Process one frame. frame may already be cropped (live reader / offline
        loop crop every frame once, so the hold sees every frame)."""
        c = frame if isinstance(frame, Cropped) else self.crop(frame)
        roi = self.roi_for(c)
        horizon = roi.find_horizon(c.frame)                    # safety inside the trapezoid
        bird = roi.warp(c.frame, horizon)                      # blanking only in the bird's-eye source
        det = self.detector.detect(bird, roi.visible_top_bird(horizon))
        cmd = self.controller.update(det, t)
        over = self._draw(c, roi, det, cmd, horizon)
        self.last = StepResult(c.frame, horizon, over, det, cmd, c.y0, c.road_end, roi)
        return self.last

    def redraw(self, frame: np.ndarray | Cropped) -> np.ndarray:
        """Overlay of the LAST result on a new (not processed) frame, cropped
        the same way (own road end + hold). Bird's-eye coordinates of the last
        detection are reused (the bird size is constant); they are drawn
        through the trapezoid of THIS crop."""
        c = frame if isinstance(frame, Cropped) else self.crop(frame)
        if self.last is None:
            return c.frame.copy()
        roi = self.roi_for(c)
        return self._draw(c, roi, self.last.detection, self.last.command, roi.find_horizon(c.frame))


def _show(window: str, img: np.ndarray) -> bool:
    """Show a frame; returns False if the user pressed q / ESC."""
    cv2.imshow(window, img)
    key = cv2.waitKey(1) & 0xFF
    return key not in (ord("q"), 27)


# ------------------------------------------------------------------ offline
def run_video(path: str, cfg: Config, out_base: str = "outputs", show: bool = False,
              process_every: int = 1, max_frames: int | None = None) -> Path:
    """Run on a recorded video file. Time comes from the frame index, so the
    same video + config always gives the same CSV (NFR-05). No UDP is sent."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    run_dir = make_run_dir(out_base)
    rec = Recorder(run_dir, fps)   # v0.3: original.mp4 = the cropped camera frames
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
                over, processed = pipe.redraw(c), False
            cmd = pipe.last.command
            rec.log(t, index, cmd.wheel, cmd.speed, processed)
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
    never builds up), crops it to the road with the pipeline's cropper (v0.3),
    saves the crop to original.mp4 and keeps the newest crop for the pipeline.
    Reconnects when the stream drops (REQ-24)."""

    def __init__(self, url: str, cfg: Config, rec: Recorder, pipe: "LanePipeline", on_frame=None):
        super().__init__(daemon=True)
        self.url, self.cfg, self.rec, self.pipe, self.on_frame = url, cfg, rec, pipe, on_frame
        self.lock = threading.Lock()
        self.latest: tuple[int, float, Cropped] | None = None
        self.pending: list[tuple[int, float]] = []   # frames not yet logged to the CSV
        self.running = True
        self.t0 = time.monotonic()
        self.count = 0

    def run(self) -> None:
        while self.running:
            cap = cv2.VideoCapture(self.url)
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
                c = self.pipe.crop(frame)          # resize + crop, same hold for every frame
                self.rec.write_original(c.frame)
                with self.lock:
                    self.latest = (self.count, t, c)
                    self.pending.append((self.count, t))
                self.count += 1
                if self.on_frame:
                    self.on_frame()
            cap.release()
            time.sleep(self.cfg.video.reconnect_delay_s)

    def take(self):
        """Return (newest frame or None, list of frames since the last call)."""
        with self.lock:
            latest, pending = self.latest, self.pending
            self.latest, self.pending = None, []
        return latest, pending


def run_live(url: str, cfg: Config, out_base: str = "outputs", drive: bool = False,
             show: bool = True, seconds: float | None = None) -> Path:
    """Run on the car's RTSP stream. UDP commands are sent ONLY if drive=True."""
    run_dir = make_run_dir(out_base)
    rec = Recorder(run_dir, cfg.video.live_fps)
    link = None
    if drive:
        from .car_link import CarLink
        link = CarLink(cfg.car)
        link.start()
        print("DRIVE MODE: sending commands to the car. Press q / Ctrl+C to stop.")
    else:
        print("Watch-only mode: no commands are sent (add --drive to drive).")
    pipe = LanePipeline(cfg)
    reader = FrameReader(url, cfg, rec, pipe, on_frame=link.frame_received if link else None)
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
            res = pipe.step(frame, t)
            for p_idx, p_t in pending:          # REQ-16: a row for every original frame
                if p_idx == idx:
                    wheel, speed = res.command.wheel, res.command.speed
                    rec.log(p_t, p_idx, wheel, speed, True)
                else:
                    rec.log(p_t, p_idx, wheel, speed, False)
            if link:
                link.set_command(wheel, speed)
            rec.write_overlay(res.overlay)
            if show and not _show("mobilcar LIVE (q = quit)", res.overlay):
                break
    except KeyboardInterrupt:
        pass
    finally:
        reader.running = False
        if link:
            link.stop()
        reader.join(timeout=2.0)
        rec.close()
        if show:
            cv2.destroyAllWindows()
    print(f"Run saved to {run_dir}")
    return run_dir
