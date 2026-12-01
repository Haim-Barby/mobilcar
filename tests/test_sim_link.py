"""REQ-17: Donkey Car Simulator link, tested against a fake simulator that
speaks the same JSON-over-TCP protocol (the real one needs a GPU to run in
real time)."""

import base64
import json
import socket
import threading
import time

import cv2
import numpy as np
import pytest

from mobilcar import pipeline
from mobilcar.config import load_config
from mobilcar.sim_link import (SimCapture, SimLink, SimSession, split_messages,
                               speed_to_throttle, wheel_to_steering)
from synthetic import make_frame


@pytest.fixture
def cfg():
    c = load_config()
    c.sim.connect_timeout_s = 5.0
    c.sim.frame_timeout_s = 1.0
    return c


class FakeSim:
    """Accepts one client, runs the scene handshake, then sends telemetry
    frames at `fps` and records every message it receives."""

    def __init__(self, frame: np.ndarray, fps: float = 50.0, scenes=("generated_road", "warren"),
                 start_lines=()):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        ok, jpg = cv2.imencode(".jpg", frame)
        self.image = base64.b64encode(jpg.tobytes()).decode()
        self.fps, self.scenes, self.start_lines = fps, list(scenes), list(start_lines)
        self.received: list[dict] = []
        self.raw: list[bytes] = []
        self.loaded_scene = None
        self.running = True
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def send(self, conn, msg):
        conn.sendall((json.dumps(msg) + "\n").encode())

    def serve(self):
        conn, _ = self.server.accept()
        conn.settimeout(0.01)
        self.send(conn, {"msg_type": "scene_selection_ready"})
        n, sim_time, buf = 0, 0.0, ""
        while self.running:
            try:
                data = conn.recv(65536)
                if not data:
                    break
                self.raw.append(data)
                buf += data.decode()
            except socket.timeout:
                pass
            except OSError:
                break
            # the real sim gets one JSON object per send, without a newline
            while buf.count("}") and buf.strip():
                end = buf.index("}") + 1
                msg = json.loads(buf[:end])
                buf = buf[end:]
                self.received.append(msg)
                if msg["msg_type"] == "get_scene_names":
                    self.send(conn, {"msg_type": "scene_names", "scene_names": self.scenes})
                elif msg["msg_type"] == "load_scene":
                    self.loaded_scene = msg["scene_name"]
                    self.send(conn, {"msg_type": "car_loaded"})
            if self.loaded_scene:
                n += 1
                sim_time += 0.05
                try:
                    self.send(conn, {"msg_type": "telemetry", "image": self.image, "time": sim_time,
                                     "cte": 0.1 * (n % 5), "speed": 1.5, "hit": "none"})
                    for k, stamp in self.start_lines:
                        if n == k:
                            self.send(conn, {"msg_type": "collision_with_starting_line",
                                             "starting_line_index": 0, "timeStamp": stamp})
                except OSError:
                    break
                time.sleep(1.0 / self.fps)
        conn.close()

    def controls(self):
        return [m for m in self.received if m["msg_type"] == "control"]

    def stop(self):
        self.running = False
        self.server.close()


@pytest.fixture
def sim(cfg):
    s = FakeSim(make_frame(cfg))
    cfg.sim.port = s.port
    yield s
    s.stop()


def test_mapping_wheel_speed_to_sim(cfg):
    c = cfg.sim
    assert wheel_to_steering(c, 50) == 0.0
    k = c.steering_scale
    assert wheel_to_steering(c, 100) == pytest.approx(k) and wheel_to_steering(c, 0) == pytest.approx(-k)  # > 50 = right
    assert speed_to_throttle(c, 0) == 0.0
    assert speed_to_throttle(c, 100) == pytest.approx(c.throttle_max)
    assert speed_to_throttle(c, 250) == pytest.approx(c.throttle_max)            # clamped
    c.steering_sign = -1.0
    assert wheel_to_steering(c, 100) == pytest.approx(-k)


def test_split_messages_handles_partial_and_comma_decimals():
    msgs, rest = split_messages('{"msg_type":"a","cte":-1,25}\n{"msg_type":"b"}\n{"msg_ty')
    assert [m["msg_type"] for m in msgs] == ["a", "b"] and msgs[0]["cte"] == -1.25
    assert rest == '{"msg_ty'


def test_handshake_camera_and_frames(cfg, sim):
    session = SimSession(cfg.sim, "warren")
    session.start()
    try:
        assert sim.loaded_scene == "warren"
        for _ in range(100):                                 # the fake sim parses in its own thread
            cam = [m for m in sim.received if m["msg_type"] == "cam_config"]
            if cam:
                break
            time.sleep(0.01)
        assert cam and cam[0]["img_w"] == str(cfg.sim.img_w) and cam[0]["img_h"] == str(cfg.sim.img_h)
        assert cam[0]["rot_x"] == str(cfg.sim.cam_rot_x)
        assert all(not r.endswith(b"\n") for r in sim.raw)   # the real sim ignores a trailing newline
        cap = SimCapture(session)
        assert cap.isOpened()
        ok1, f1 = cap.read()
        ok2, f2 = cap.read()
        assert ok1 and ok2 and f1.shape == (360, 640, 3)
        assert cap.last_id >= 2 and len(session.state.log) == 2
    finally:
        session.close()


def test_unknown_scene_is_an_error(cfg, sim):
    session = SimSession(cfg.sim, "no_such_scene")
    t = time.monotonic()
    with pytest.raises(ConnectionError, match="no_such_scene"):
        session.start()
    assert time.monotonic() - t < 3.0                        # fails at once, lists the scenes
    assert "warren" in session.error
    session.close()


def test_laps_from_start_line(cfg):
    s = FakeSim(make_frame(cfg), start_lines=[(3, 10.0), (5, 11.0), (8, 31.5), (12, 52.0)])
    cfg.sim.port = s.port
    session = SimSession(cfg.sim)
    session.start()
    try:
        cap = SimCapture(session)
        while cap.last_id < 14:
            assert cap.read()[0]
        st = session.state
        # 10.0 = start; 11.0 is < min_lap_s after it (a bump, not a lap)
        assert st.laps == 2 and st.lap_times == [pytest.approx(21.5), pytest.approx(20.5)]
    finally:
        session.close()
        s.stop()


def test_sim_link_sends_controls_and_watchdog(cfg, sim):
    session = SimSession(cfg.sim)
    session.start()
    now = [100.0]
    link = SimLink(cfg.car, session, clock=lambda: now[0])
    try:
        link.frame_received()
        link.set_command(75, 50)
        time.sleep(0.2)
        c = sim.controls()[-1]
        assert float(c["steering"]) == pytest.approx(0.5 * cfg.sim.steering_scale, abs=1e-4)
        assert float(c["throttle"]) == pytest.approx(0.5 * cfg.sim.throttle_max)
        assert float(c["brake"]) == 0.0
        now[0] += 0.31                                       # REQ-23: no frame, no command
        link.send_now()
        time.sleep(0.2)
        c = sim.controls()[-1]
        assert float(c["throttle"]) == 0.0 and float(c["brake"]) == 1.0
    finally:
        session.close()


def test_run_sim_drives_with_the_live_pipeline(cfg, sim, tmp_path):
    """The whole live pipeline (reader, lane detection, controller, link)
    drives the fake sim; outputs: commands.csv, sim_telemetry.csv, summary."""
    run_dir = pipeline.run_sim(cfg, None, str(tmp_path / "out"), show=False, seconds=1.5)
    assert sim.loaded_scene == cfg.sim.scene
    rows = (run_dir / "commands.csv").read_text().splitlines()
    assert len(rows) > 10
    controls = sim.controls()
    assert any(float(c["throttle"]) > 0 for c in controls)   # it drove
    assert float(controls[-1]["throttle"]) == 0.0            # and stopped at the end
    tele = (run_dir / "sim_telemetry.csv").read_text().splitlines()
    assert tele[0] == "time,sim_time,sim_frame,cte,speed,hit,laps" and len(tele) == len(rows)
    summary = json.loads((run_dir / "sim_summary.json").read_text())
    assert summary["scene"] == cfg.sim.scene and summary["frames"] == len(rows) - 1
    assert summary["real_time_factor"] is not None and summary["max_abs_cte"] <= 0.4 + 1e-6


def test_no_simulator_gives_a_clear_error(cfg):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    cfg.sim.port = s.getsockname()[1]
    s.close()                                                # nothing listens there
    cfg.sim.connect_timeout_s = 0.5
    with pytest.raises(ConnectionError, match="donkey_sim"):
        SimSession(cfg.sim).start()


def test_sim_trapezoid_moves_to_the_sim_vanishing_point(cfg):
    """Sim runs rebuild the course trapezoid around the sim camera's vanishing
    point: same side angles, same gap to the top edge."""
    from mobilcar.roi import move_trapezoid_to_vp, trapezoid_vp
    vx0, vy0 = trapezoid_vp(cfg.roi)
    assert vx0 == pytest.approx(0.5, abs=1e-3) and vy0 == pytest.approx(0.514, abs=1e-3)
    gap = cfg.roi.top_y - vy0
    move_trapezoid_to_vp(cfg.roi, cfg.sim.vp_x, cfg.sim.vp_y)
    vx, vy = trapezoid_vp(cfg.roi)
    assert vx == pytest.approx(cfg.sim.vp_x) and vy == pytest.approx(cfg.sim.vp_y)
    assert cfg.roi.top_y - vy == pytest.approx(gap) and cfg.roi.bottom_y == 1.0


def test_sim_settings_extend_roi_toward_the_horizon(cfg):
    """The simulator sees a little farther ahead without changing the car ROI."""
    from mobilcar.pipeline import apply_sim_settings
    from mobilcar.roi import trapezoid_vp
    car_cfg = load_config()
    apply_sim_settings(cfg)
    vx, vy = trapezoid_vp(cfg.roi)
    assert vx == pytest.approx(cfg.sim.vp_x) and vy == pytest.approx(cfg.sim.vp_y)
    assert cfg.roi.top_y - vy == pytest.approx(cfg.sim.roi_top_gap)
    assert cfg.roi.bottom_y == 1.0
    assert cfg.roi.horizon_auto is cfg.sim.horizon_auto is False
    assert cfg.controller.lookahead_far_frac == cfg.sim.lookahead_far_frac
    assert cfg.detector.solid_center is False
    assert cfg.roi.crop_enabled is False and car_cfg.roi.crop_enabled is True
    assert car_cfg.roi.top_y == pytest.approx(0.58)
    assert car_cfg.controller.lookahead_far_frac == pytest.approx(0.90)
    assert car_cfg.detector.solid_center is True

