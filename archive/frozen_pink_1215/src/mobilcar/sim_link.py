"""Donkey Car Simulator link (REQ-17): drive a simulated FPV car with the SAME
pipeline as the real car.

The simulator (Unity, https://github.com/tawnkramer/gym-donkeycar) runs as its
own process and talks JSON over TCP (default port 9091). We use that TCP API
directly, not the Gym wrapper: the Gym step() waits for the client, while the
simulator itself does not - it keeps driving the car with the last command,
like the real car. So a slow control loop costs the same here as on the track.

Two objects give the pipeline the same interface as the real car:
  SimCapture - like cv2.VideoCapture: read() returns the newest camera frame (BGR)
  SimLink    - like car_link.CarLink: set_command(wheel, speed), heartbeat and
               the REQ-23 watchdog; it sends "control" messages instead of UDP

Messages used (sim -> us): scene_selection_ready, scene_names, car_loaded,
telemetry (image + cte, speed, hit, ...), collision_with_starting_line (laps).
(us -> sim): get_scene_names, load_scene, cam_config, control, reset_car,
exit_scene.
"""

from __future__ import annotations

import base64
import json
import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .car_link import CarLink
from .config import CarConfig, SimConfig


@dataclass
class SimState:
    """Latest telemetry and lap data from the simulator."""
    frame_id: int = 0                 # number of camera frames received
    frame: np.ndarray | None = None   # newest camera frame, BGR
    cte: float = 0.0                  # cross-track error from the sim's center path
    speed: float = 0.0
    hit: str = "none"
    sim_time: float = 0.0             # simulator clock (s); 0.05 s per frame
    laps: int = 0                     # completed laps (start line crossed again)
    last_lap_s: float = 0.0
    lap_times: list[float] = field(default_factory=list)
    lap_start: float | None = None    # sim timeStamp of the last start-line crossing
    line_index: int | None = None
    log: list[tuple] = field(default_factory=list)
    # one row per frame read by the pipeline:
    # (wall time s, sim time s, sim frame, cte, speed, hit, laps)


def wheel_to_steering(cfg: SimConfig, wheel: float) -> float:
    """Wheel 0..100 (50 = straight, > 50 = right) -> sim steering -1..1."""
    wheel = max(0.0, min(100.0, wheel))
    return cfg.steering_sign * cfg.steering_scale * (wheel - 50.0) / 50.0


def speed_to_throttle(cfg: SimConfig, speed: float) -> float:
    """Speed 0..100 (forward only) -> sim throttle 0..throttle_max."""
    speed = max(0.0, min(100.0, speed))
    return cfg.throttle_max * speed / 100.0


_COMMA_NUMBER = re.compile(r'("[A-Za-z_]+":)(-?[0-9]+),([0-9]+(?:E-?[0-9]+)?)(?=[,}])')


def _fix_decimal_commas(line: str) -> str:
    """Unity on a PC with a comma locale writes 1,5 instead of 1.5 (not JSON)."""
    return _COMMA_NUMBER.sub(r"\1\2.\3", line)


def yellow_paint(frame_bgr: np.ndarray) -> np.ndarray:
    """Mask of yellow road paint: yellow (OpenCV hue 12-32, saturated) AND
    brighter than its surroundings (yellow-green grass has the same hue but is
    not brighter than the grass around it); isolated specks removed."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    local = cv2.blur(v, (121, 121)).astype(np.int16)   # wider than the widest line (near the car)
    yellow = (h >= 12) & (h <= 32) & (s >= 90) & (v.astype(np.int16) - local >= 20)
    return cv2.morphologyEx(yellow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def dash_rows(height: int, horizon_y: float, period_c: float) -> np.ndarray:
    """Rows (bool per image row) where a dash is kept. On flat ground the
    distance ahead is about c / (row - horizon), so alternating bands of
    c / (row - horizon) give dashes of equal length on the ground: long near
    the car, short near the horizon, like the mat's dashed line."""
    d = np.arange(height, dtype=float) - horizon_y
    keep = np.zeros(height, bool)
    ok = d > 1.0
    keep[ok] = (np.floor(period_c / d[ok]) % 2) == 0
    return keep


def recolor_yellow(frame_bgr: np.ndarray, dash: bool = False, horizon_y: float | None = None,
                   period_c: float = 700.0) -> np.ndarray:
    """Yellow road paint -> white (the simulator's center lines are yellow;
    the mat's are white). With dash=True the line is also cut into dashes
    (dash_rows): the gaps are filled with the road around them (inpaint), so
    the simulator's solid center line looks like the mat's dashed one and is
    not mistaken for an edge line."""
    yellow = yellow_paint(frame_bgr)
    out = frame_bgr.copy()
    if not yellow.any():
        return out
    if dash:
        h = frame_bgr.shape[0]
        hy = horizon_y if horizon_y is not None else 0.538 * h
        keep = dash_rows(h, hy, period_c * h / 360.0)[:, None]
        # erase the WHOLE line first (fill it from the road around it), then
        # draw only the dashes: filling just the gaps pulled in the yellow
        # of the line next to them
        line = cv2.dilate(yellow.astype(np.uint8), np.ones((5, 5), np.uint8))
        out = cv2.inpaint(out, line, 5, cv2.INPAINT_TELEA)
        yellow &= keep
    v = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[..., 2]
    out[yellow] = np.maximum(v[yellow], 220)[:, None]      # white, at least as bright
    return out


def split_messages(buffer: str) -> tuple[list[dict], str]:
    """Split the received text into JSON messages (one per line). Returns the
    parsed messages and the unfinished rest of the buffer."""
    msgs = []
    while "\n" in buffer:
        line, buffer = buffer.split("\n", 1)
        line = line.strip()
        if len(line) < 2:
            continue
        try:
            m = json.loads(line)
        except ValueError:
            try:
                m = json.loads(_fix_decimal_commas(line))
            except ValueError:
                continue
        if isinstance(m, dict) and "msg_type" in m:
            msgs.append(m)
    return msgs, buffer


class SimSession:
    """One TCP connection to the simulator: loads the scene, sets the camera,
    keeps the newest frame and the telemetry, sends controls."""

    def __init__(self, cfg: SimConfig, scene: str | None = None):
        self.cfg = cfg
        self.scene = scene or cfg.scene
        self.state = SimState()
        self.loaded = threading.Event()
        self.new_frame = threading.Condition()
        self._send_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    # ---------------------------------------------------------- connection
    def start(self, timeout_s: float | None = None) -> None:
        """Start the simulator binary (if exe_path is set), connect, load the
        scene and wait until the car is in it."""
        if self.cfg.exe_path:
            self._proc = subprocess.Popen([self.cfg.exe_path, "--port", str(self.cfg.port),
                                           *self.cfg.quality_args.split()],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + (timeout_s or self.cfg.connect_timeout_s)
        while True:
            try:
                self._sock = socket.create_connection((self.cfg.host, self.cfg.port), timeout=2.0)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise ConnectionError(
                        f"No simulator at {self.cfg.host}:{self.cfg.port}. Start donkey_sim "
                        f"first, or set sim.exe_path in the config.") from None
                time.sleep(1.0)
        self._sock.settimeout(0.2)
        self._running = True
        self._thread = threading.Thread(target=self._receive, daemon=True)
        self._thread.start()
        load_deadline = time.monotonic() + 60.0      # loading a scene takes a while
        while not self.loaded.wait(0.2):
            if self.error:
                raise ConnectionError(f"Simulator: {self.error}")
            if time.monotonic() > load_deadline:
                raise TimeoutError(f"Scene '{self.scene}' did not load")
        self.send({"msg_type": "cam_config", **self.cam_config()})

    def cam_config(self) -> dict:
        c = self.cfg
        values = {"img_w": c.img_w, "img_h": c.img_h, "img_d": 3, "img_enc": "JPG",
                  "fov": c.fov, "fish_eye_x": 0, "fish_eye_y": 0,
                  "offset_x": 0, "offset_y": c.cam_offset_y, "offset_z": c.cam_offset_z,
                  "rot_x": c.cam_rot_x, "rot_y": 0, "rot_z": 0}
        return {k: str(v) for k, v in values.items()}   # the sim expects strings

    def close(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self.send({"msg_type": "exit_scene"})
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._sock is not None:
            self._sock.close()
        if self._proc is not None:
            self._proc.terminate()

    # ---------------------------------------------------------- sending
    def send(self, msg: dict) -> None:
        with self._send_lock:
            # no newline: the simulator does not parse a message that ends with one
            self._sock.sendall(json.dumps(msg).encode("utf-8"))

    def send_control(self, steering: float, throttle: float, brake: float = 0.0) -> None:
        self.send({"msg_type": "control", "steering": f"{steering:.4f}",
                   "throttle": f"{throttle:.4f}", "brake": f"{brake:.4f}"})

    # ---------------------------------------------------------- receiving
    def _receive(self) -> None:
        buffer = ""
        while self._running:
            try:
                data = self._sock.recv(1 << 20)
            except socket.timeout:
                continue
            except OSError as e:
                self.error = str(e)
                break
            if not data:
                self.error = "simulator closed the connection"
                break
            msgs, buffer = split_messages(buffer + data.decode("utf-8", errors="replace"))
            for m in msgs:
                self.handle(m)
        with self.new_frame:
            self.new_frame.notify_all()      # wake a waiting read() so it can fail

    def handle(self, m: dict) -> None:
        t = m["msg_type"]
        if t == "scene_selection_ready":
            self.send({"msg_type": "get_scene_names"})
        elif t == "scene_names":
            names = m.get("scene_names", [])
            if self.scene not in names:
                self.error = f"scene '{self.scene}' not in {names}"
                self._running = False
                return
            self.send({"msg_type": "load_scene", "scene_name": self.scene})
        elif t in ("car_loaded", "need_car_config"):
            self.loaded.set()
        elif t == "telemetry":
            self.on_telemetry(m)
        elif t == "collision_with_starting_line":
            self.on_start_line(float(m.get("timeStamp", 0.0)), m.get("starting_line_index"))

    def on_telemetry(self, m: dict) -> None:
        img = cv2.imdecode(np.frombuffer(base64.b64decode(m["image"]), np.uint8), cv2.IMREAD_COLOR)
        with self.new_frame:
            s = self.state
            if img is not None:
                s.frame = img
                s.frame_id += 1
            s.cte = float(m.get("cte", s.cte))
            s.speed = float(m.get("speed", s.speed))
            s.hit = str(m.get("hit", s.hit))
            s.sim_time = float(m.get("time", s.sim_time))
            self.new_frame.notify_all()

    def on_start_line(self, stamp: float, index) -> None:
        """A lap = the car crosses the same start line again."""
        s = self.state
        if s.lap_start is None:
            s.lap_start, s.line_index = stamp, index
        elif index == s.line_index and stamp - s.lap_start > self.cfg.min_lap_s:
            s.last_lap_s = stamp - s.lap_start
            s.lap_times.append(s.last_lap_s)
            s.laps += 1
            s.lap_start = stamp

    def wait_frame(self, after_id: int, timeout_s: float) -> tuple[int, np.ndarray | None]:
        """Block until a frame newer than after_id arrives (or timeout)."""
        with self.new_frame:
            self.new_frame.wait_for(lambda: self.state.frame_id > after_id or not self._running,
                                    timeout=timeout_s)
            return self.state.frame_id, self.state.frame


class SimCapture:
    """cv2.VideoCapture look-alike for the pipeline's FrameReader."""

    def __init__(self, session: SimSession):
        self.session = session
        self.last_id = 0

    def isOpened(self) -> bool:
        return self.session.loaded.is_set() and self.session.error is None

    def set(self, *args) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        fid, frame = self.session.wait_frame(self.last_id, self.session.cfg.frame_timeout_s)
        if fid <= self.last_id or frame is None:
            return False, None
        self.last_id = fid
        s = self.session.state
        s.log.append((time.monotonic(), s.sim_time, fid, s.cte, s.speed, s.hit, s.laps))
        c = self.session.cfg
        if c.recolor_yellow:
            frame = recolor_yellow(frame, dash=c.dash_center, horizon_y=c.vp_y * frame.shape[0])
        return True, frame

    def release(self) -> None:
        pass


class SimLink(CarLink):
    """Same as CarLink (heartbeat, REQ-23 watchdog, stop), but the command goes
    to the simulator as a 'control' message instead of a UDP packet."""

    def __init__(self, car_cfg: CarConfig, session: SimSession, clock=time.monotonic):
        self.session = session
        super().__init__(car_cfg, sock=_NoSocket(), clock=clock)

    def _send(self, wheel: float, speed: float) -> None:
        c = self.session.cfg
        brake = 1.0 if speed <= 0.0 else 0.0     # Speed 0 = stop, not roll on
        self.session.send_control(wheel_to_steering(c, wheel), speed_to_throttle(c, speed), brake)

    def close(self) -> None:
        pass


class _NoSocket:
    """CarLink needs a socket object; the sim link never uses it."""

    def sendto(self, *args) -> None:
        raise RuntimeError("SimLink does not send UDP")

    def close(self) -> None:
        pass
