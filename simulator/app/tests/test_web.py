"""S11: web drive session (kill, watchdogs, race bundle) and the FastAPI endpoints."""
import csv
import io
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from app.pipeline import Pipeline
from app.web.server import build_session, create_app
from app.web.session import DriveSession, SessionConfig


class FakeCar:
    """25 fps black frames; `freeze` stops new frames (camera stalled); logs every command."""

    def __init__(self, fps: float = 25.0):
        self.fps, self.t, self.idx = fps, 0.0, -1
        self.freeze = threading.Event()
        self.cmds: list[tuple[float, float, float]] = []   # (wall, wheel, speed)

    def get_frame(self):
        if self.freeze.is_set():
            time.sleep(0.02)
            return None
        self.idx += 1
        self.t = self.idx / self.fps
        return np.zeros((180, 320, 3), np.uint8), self.t, self.idx

    def set_control(self, wheel, speed):
        self.cmds.append((time.perf_counter(), float(wheel), float(speed)))

    def stop(self):
        pass


def _wait(cond, timeout=3.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def fake(tmp_path):
    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path)).start()
    yield s, car
    s.close()


def test_manual_joystick_drives_and_dead_man(fake):
    s, car = fake
    assert s.manual()
    s.joystick(70, 40)
    assert _wait(lambda: car.cmds and car.cmds[-1][1:] == (70.0, 40.0))
    # no joystick message for > joy_timeout_s -> speed 0, wheel kept
    assert _wait(lambda: car.cmds[-1][1:] == (70.0, 0.0), timeout=1.5)


def test_kill_sends_zero_speed_within_200ms_and_latches(fake):
    s, car = fake
    s.manual()
    s.joystick(50, 80)
    assert _wait(lambda: car.cmds[-1][2] == 80.0)
    w0 = time.perf_counter()
    ms = s.kill()
    sent = [c for c in car.cmds if c[0] >= w0 and c[2] == 0.0]
    assert sent and (sent[0][0] - w0) * 1e3 < 200 and ms < 200      # NFR-05
    assert s.status.mode == "killed"
    s.joystick(50, 80)
    time.sleep(0.2)
    assert all(c[2] == 0.0 for c in car.cmds if c[0] >= w0)        # latched
    assert not s.manual() and not s.start_race()
    s.arm()
    assert s.status.mode == "idle" and s.manual()


def test_frame_watchdog_zero_speed_after_500ms(fake):
    s, car = fake
    s.manual()
    s.joystick(50, 60)
    assert _wait(lambda: car.cmds[-1][2] == 60.0)
    t_freeze = time.perf_counter()
    car.freeze.set()
    s.joystick(50, 60)
    assert _wait(lambda: s.status.watchdog, timeout=1.5)            # REQ-05
    z = [c for c in car.cmds if c[0] >= t_freeze and c[2] == 0.0]
    assert z and 0.45 <= z[0][0] - t_freeze <= 0.65


def test_client_watchdog_kills_when_phone_goes_silent(tmp_path):
    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(client_timeout_s=0.3, races_dir=tmp_path)).start()
    try:
        s.manual()
        s.joystick(50, 50)
        assert _wait(lambda: s.status.mode == "killed", timeout=1.5)
        assert s.status.kill_reason == "client lost" and car.cmds[-1][2] == 0.0
    finally:
        s.close()


def test_sim_race_writes_bundle(tmp_path):
    cfg = SessionConfig(race_s=1.0, require_client=False, realtime=False, races_dir=tmp_path)
    s = build_session("sim", track="oval", cfg=cfg).start()
    try:
        assert s.start_race()
        assert _wait(lambda: s.status.mode == "idle" and s.bundles(), timeout=20)
    finally:
        s.close()
    (b,) = s.bundles()
    assert {"telemetry.csv", "debug.csv", "summary.json", "original.mp4", "overlay.mp4"} <= set(b["files"])
    rows = list(csv.reader(open(tmp_path / b["id"] / "telemetry.csv", encoding="utf-8")))
    assert rows[0] == ["time", "frame", "wheel", "speed"]
    assert 20 <= len(rows) - 1 <= 30                                 # 1 s at 25 fps
    assert max(float(r[3]) for r in rows[1:]) > 0                    # the pipeline drove


def test_http_and_websocket(tmp_path):
    from fastapi.testclient import TestClient

    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path)).start()
    try:
        with TestClient(create_app(s)) as c:
            assert c.get("/").status_code == 200
            assert c.get("/api/status").json()["mode"] == "idle"
            with c.websocket_connect("/ws") as ws:
                assert "mode" in ws.receive_json()
                ws.send_json({"type": "cmd", "cmd": "manual"})
                ws.send_json({"type": "cmd", "cmd": "record"})
                ws.send_json({"type": "joy", "wheel": 30, "speed": 20})
                assert _wait(lambda: car.cmds and car.cmds[-1][1:] == (30.0, 20.0))
                time.sleep(0.3)
                ws.send_json({"type": "cmd", "cmd": "stop_record"})
                r = c.post("/api/kill").json()
                assert r["ok"] and r["kill_ms"] < 200
            assert _wait(lambda: s.bundles())
            name = s.bundles()[0]["id"]
            z = c.get(f"/api/bundle/{name}")
            assert z.status_code == 200
            assert f"{name}/telemetry.csv" in zipfile.ZipFile(io.BytesIO(z.content)).namelist()
            assert c.get("/api/bundle/..%2Fsecret").status_code == 404
            assert c.post("/api/nope").status_code == 404
    finally:
        s.close()


def test_race_lap_count_in_status(tmp_path):
    """REQ-69: laps completed since the race started, from the source's lap counter."""
    car = FakeCar()
    total = {"laps": 3}                                  # laps the source counted before the race
    cfg = SessionConfig(require_client=False, races_dir=tmp_path)
    s = DriveSession(car, Pipeline(), cfg, lap_count=lambda: total["laps"]).start()
    try:
        snap = s.snapshot()
        assert snap["lap_counting"] is True and snap["laps"] is None
        assert s.start_race()
        assert _wait(lambda: s.status.laps == 0)
        total["laps"] = 5
        assert _wait(lambda: s.snapshot()["laps"] == 2)
        total["laps"] = 0                                # source restarted (new SimCar)
        assert _wait(lambda: s.snapshot()["laps"] == 0)
    finally:
        s.close()


def test_no_lap_counting_reports_na(fake):
    """REQ-69: a source without lap counting (video, real car) -> no count, page shows N/A."""
    s, _ = fake
    assert s.start_race()
    assert _wait(lambda: s.status.race_left_s is not None)
    snap = s.snapshot()
    assert snap["lap_counting"] is False and snap["laps"] is None
    page = (Path(__file__).parents[1] / "web" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="laps"' in page and '"N/A"' in page


def test_sim_session_counts_laps(tmp_path):
    cfg = SessionConfig(require_client=False, realtime=False, races_dir=tmp_path)
    s = build_session("sim", track="oval", cfg=cfg)
    assert s.status.lap_counting and s.lap_count() == 0


def test_race_timer_counts_down_and_stop_ends_the_race(fake):
    """REQ-68 remaining time during a race; REQ-63 Stop -> speed 0, idle, bundle closed."""
    s, car = fake
    assert s.start_race()
    assert _wait(lambda: s.status.race_left_s is not None)
    first = s.status.race_left_s
    assert 59.0 <= first <= 60.0
    assert _wait(lambda: s.status.race_left_s < first - 0.2)
    s.idle()                                              # the page's Stop
    assert s.status.mode == "idle" and car.cmds[-1][2] == 0.0
    assert _wait(lambda: s.status.race_left_s is None)
    assert _wait(lambda: s.bundles())                    # race bundle closed (summary.json written)


def test_race_speed_follows_the_page_cap(tmp_path):
    """S13r: the page's speed cap (keys 1-0) also caps the pipeline's race speed, live."""
    cfg = SessionConfig(require_client=False, realtime=False, races_dir=tmp_path)
    s = build_session("sim", track="oval", cfg=cfg).start()
    try:
        assert s.start_race()
        assert _wait(lambda: s.status.speed > 15.0, timeout=10.0)
        s.set_race_cap(10.0)
        time.sleep(0.3)
        seen = []
        assert not _wait(lambda: seen.append(s.status.speed) or seen[-1] > 10.0, timeout=1.0)
        s.set_race_cap(float("nan"))                     # ignored: the cap stays 10
        assert s._race_cap == 10.0
    finally:
        s.close()


def test_mjpeg_stream_gets_overlay_jpegs(fake):
    """REQ-65: the output thread publishes a new JPEG of the overlay for the stream."""
    s, _ = fake
    seq, jpg = s.wait_jpeg(0, timeout=2.0)
    assert seq > 0 and jpg[:2] == b"\xff\xd8"
    seq2, _ = s.wait_jpeg(seq, timeout=2.0)
    assert seq2 > seq


def test_kill_during_race_stops_race_and_bundle(fake):
    """State machine Race -> Killed: speed 0, race timer cleared, bundle closed; arm -> Idle."""
    s, car = fake
    assert s.start_race()
    assert _wait(lambda: s.status.race_left_s is not None)
    s.kill()
    assert s.status.mode == "killed" and car.cmds[-1][2] == 0.0
    assert _wait(lambda: s.status.race_left_s is None and s.bundles())
    s.arm()
    assert s.status.mode == "idle"


# ---------------- hardening pass: race-day failure modes ----------------

def _drive_threads():
    return [t for t in threading.enumerate() if t.name.startswith("drive-") and t.is_alive()]


def test_race_survives_silent_phone_by_default(tmp_path):
    """A race is autonomous (SRS: no human in the loop): a sleeping phone only flags the link."""
    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(client_timeout_s=0.3, races_dir=tmp_path)).start()
    try:
        assert s.start_race()
        assert _wait(lambda: s.status.client_ok is False, timeout=1.5)
        time.sleep(0.3)
        assert s.status.mode == "race" and s.status.kill_reason is None
        assert s.snapshot()["client_ok"] is False
        s.heartbeat()
        assert _wait(lambda: s.status.client_ok)
    finally:
        s.close()


def test_race_client_kill_is_opt_in(tmp_path):
    car = FakeCar()
    cfg = SessionConfig(client_timeout_s=0.3, race_client_kill=True, races_dir=tmp_path)
    s = DriveSession(car, Pipeline(), cfg).start()
    try:
        assert s.start_race()
        assert _wait(lambda: s.status.mode == "killed", timeout=1.5)
        assert s.status.kill_reason == "client lost" and car.cmds[-1][2] == 0.0
    finally:
        s.close()


def test_joystick_rejects_non_finite_values(fake):
    s, car = fake
    s.manual()
    s.joystick(60, 30)
    s.joystick(float("nan"), 90)
    s.joystick(50, float("inf"))
    assert s._joy == (60.0, 30.0)
    assert _wait(lambda: car.cmds[-1][1:] == (60.0, 30.0))
    assert all(np.isfinite(c[1]) and np.isfinite(c[2]) for c in car.cmds)


def test_websocket_ignores_malformed_messages(tmp_path):
    from fastapi.testclient import TestClient

    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path)).start()
    try:
        with TestClient(create_app(s)) as c, c.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.send_json({"type": "cmd", "cmd": "manual"})
            for bad in ("not json", "[1, 2]", "", '{"type": "joy", "wheel": "abc", "speed": 50}',
                        '{"type": "joy", "wheel": NaN, "speed": 50}', '{"type": "cmd", "cmd": "rm -rf"}'):
                ws.send_text(bad)
            ws.send_bytes(b"\x00\xff")
            ws.send_json({"type": "joy", "wheel": 20, "speed": 35})      # the link still works
            assert _wait(lambda: car.cmds and car.cmds[-1][1:] == (20.0, 35.0))
        assert s.status.mode == "manual" and s.alive
        assert all(np.isfinite(cm[1]) and np.isfinite(cm[2]) for cm in car.cmds)
    finally:
        s.close()


def test_websocket_reconnect_storm_mid_race(tmp_path):
    """30 connect / disconnect cycles during a race: the race keeps running, nothing leaks."""
    from fastapi.testclient import TestClient

    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(client_timeout_s=0.5, races_dir=tmp_path)).start()
    try:
        with TestClient(create_app(s)) as c:
            assert c.post("/api/race").json()["ok"]
            for _ in range(30):
                with c.websocket_connect("/ws") as ws:
                    ws.send_json({"type": "ping"})
                    assert "mode" in ws.receive_json()
            assert s.status.mode == "race" and s.status.client_ok and s.alive
            assert len(_drive_threads()) == 3
            assert c.post("/api/idle").json()["ok"]
        assert _wait(lambda: s.bundles())
    finally:
        s.close()


def test_rapid_command_storm_from_many_threads(tmp_path):
    """Start / Stop / Kill / Arm / Manual / Record hammered from 4 threads: no thread dies, kill
    still latches at 0 %, every bundle that was opened is closed, no two bundles share a name."""
    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path)).start()
    cmds = [s.start_race, s.idle, s.kill, s.arm, s.manual, s.start_recording, s.stop_recording,
            lambda: s.joystick(70, 50)]
    rng_seeds = range(4)

    def hammer(seed):
        r = np.random.default_rng(seed)
        for _ in range(150):
            cmds[r.integers(len(cmds))]()
            time.sleep(float(r.uniform(0, 0.004)))

    try:
        ths = [threading.Thread(target=hammer, args=(k,)) for k in rng_seeds]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        assert s.alive
        w0 = time.perf_counter()
        s.kill()
        time.sleep(0.2)
        assert all(c[2] == 0.0 for c in car.cmds if c[0] >= w0)
    finally:
        s.close()
    dirs = [d for d in tmp_path.iterdir() if d.is_dir()]
    assert dirs and all((d / "summary.json").exists() for d in dirs)          # all closed
    assert len({d.name for d in dirs}) == len(dirs)


class FlakyCar(FakeCar):
    """Every 5th read fails to decode, every 7th is an empty image, every 11th is float data."""

    def get_frame(self):
        f = super().get_frame()
        if self.idx % 5 == 1:
            raise RuntimeError("decode error")
        if self.idx % 7 == 1:
            return np.zeros((0, 0, 3), np.uint8), f[1], f[2]
        if self.idx % 11 == 1:
            return f[0].astype(np.float32), f[1], f[2]
        return f


def test_corrupt_frames_and_source_errors_do_not_stop_the_loop(tmp_path):
    car = FlakyCar()
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path)).start()
    try:
        s.manual()
        end = time.perf_counter() + 1.0
        while time.perf_counter() < end:
            s.joystick(55, 40)
            time.sleep(0.05)
        assert s.alive and s.status.errors >= 5
        assert sum(c[2] == 40.0 for c in car.cmds) > 5                  # good frames still drive
        seq, jpg = s.wait_jpeg(0, timeout=2.0)
        assert jpg is not None
    finally:
        s.close()


class FailingPipeline(Pipeline):
    """Raises on every other step; records which thread resets it."""

    def __init__(self):
        super().__init__()
        self.n, self.reset_threads = 0, []

    def step(self, frame, t):
        self.n += 1
        if self.n % 2 == 0:
            raise FloatingPointError("bad fit")
        return super().step(frame, t)

    def reset(self):
        self.reset_threads.append(threading.current_thread().name)
        super().reset()


def test_pipeline_error_sends_zero_and_race_goes_on(tmp_path):
    car, pipe = FakeCar(), FailingPipeline()
    s = DriveSession(car, pipe, SessionConfig(require_client=False, races_dir=tmp_path)).start()
    try:
        assert s.start_race()
        assert _wait(lambda: pipe.n >= 10)
        assert s.status.mode == "race" and s.alive and s.status.errors >= 4
        assert "bad fit" in s.status.message or s.status.errors
        assert set(pipe.reset_threads) == {"drive-control"}    # never reset mid-step from another thread
    finally:
        s.close()


def test_back_to_back_sessions_shut_down_cleanly(tmp_path):
    base = len(_drive_threads())
    for k in range(3):
        car = FakeCar()
        s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path / str(k))).start()
        assert s.start_race()
        assert _wait(lambda: s.status.race_left_s is not None)
        s.close()
        s.close()                                           # idempotent
        assert not s.alive and len(_drive_threads()) == base
        assert car.cmds[-1][2] == 0.0
        (b,) = s.bundles()
        assert b["id"].startswith("web_race_")


def test_enqueue_never_blocks_or_raises_when_output_stalls(tmp_path):
    from app.web.session import _Out
    s = DriveSession(FakeCar(), Pipeline(), SessionConfig(races_dir=tmp_path))    # not started: no consumer
    while not s._out_q.full():
        s._out_q.put_nowait(None)
    w0 = time.perf_counter()
    s._enqueue(_Out(np.zeros((4, 4, 3), np.uint8), 0, 0, 50, 0, "idle", None, None, 0, 0))   # stream frame
    s._enqueue(_Out(np.zeros((4, 4, 3), np.uint8), 0, 0, 50, 0, "race", None, object(), 0, 0))
    assert time.perf_counter() - w0 < 1.0 and s.status.errors == 1


def test_bundle_names_unique_within_one_second(tmp_path):
    s = DriveSession(FakeCar(), Pipeline(), SessionConfig(races_dir=tmp_path))
    names = []
    for _ in range(3):
        names.append(s.start_recording("race"))
        s.stop_recording()
    assert len(set(names)) == 3


PAGE = Path(__file__).parents[1] / "web" / "static" / "index.html"


def test_page_has_desktop_layout_keyboard_and_dead_man():
    """Responsive page (phone + desktop cockpit), keyboard driving with kill keys, dead man on
    blur / hidden tab, Stop button (REQ-63), KILL on the only screen (REQ-64)."""
    page = PAGE.read_text(encoding="utf-8")
    assert 'name="viewport"' in page and "@media (min-width: 900px)" in page
    assert page.count('id="kill"') == 1 and 'data-cmd="idle"' in page          # KILL, Stop
    for key in ('KeyW', 'ArrowUp', 'KeyA', 'ArrowRight', '"Space"', '"Escape"'):
        assert key in page
    assert 'addEventListener("blur", releaseAll)' in page
    assert '"visibilitychange"' in page and '"/api/kill"' in page


def test_page_script_parses():
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    script = re.search(r"<script>(.*)</script>", PAGE.read_text(encoding="utf-8"), re.S).group(1)
    r = subprocess.run([node, "--check", "--input-type=commonjs", "-"], input=script, text=True,
                       capture_output=True, timeout=30)
    assert r.returncode == 0, r.stderr


def test_video_source_session(tmp_path):
    """REQ-01: the recorded-video operating mode; it has no lap counting (REQ-69 N/A)."""
    import cv2
    from app.car_interface import VideoFileCar
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 36))
    for _ in range(3):
        w.write(np.zeros((36, 64, 3), np.uint8))
    w.release()
    s = build_session("video", video=p, cfg=SessionConfig(require_client=False, races_dir=tmp_path))
    assert isinstance(s.car, VideoFileCar) and not s.status.lap_counting
    with pytest.raises(ValueError):
        build_session("rc")


# ---------------- overnight hardening: kill latch and active neutral ----------------

def test_stale_control_send_after_kill_is_forced_neutral(tmp_path):
    """Race: a control step read mode "manual" and computed the joystick command, then a kill
    landed before its send. The latch in `_send` turns that late send into neutral, so the
    kill's 0 % is the last word (before the fix the late 80 % overwrote it for a frame)."""
    car = FakeCar()
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path))
    s.manual()
    s.kill("test")
    s._send(70.0, 80.0)                       # the stale control step's send
    assert car.cmds[-1][1:] == (50.0, 0.0)
    assert (s.status.wheel, s.status.speed) == (50.0, 0.0)
    s.arm()
    s._send(70.0, 80.0)                       # after arm the latch is gone
    assert car.cmds[-1][1:] == (70.0, 80.0)


def test_kill_race_with_running_control_thread_never_leaves_speed(fake):
    """Many kill / arm / manual cycles while the control thread drives at 80 %: after every
    kill returns, every later command is speed 0 until arm."""
    s, car = fake
    for _ in range(20):
        s.arm()
        assert s.manual()
        s.joystick(50, 80)
        assert _wait(lambda: car.cmds[-1][2] == 80.0, timeout=1.0)
        s.kill("race test")
        n = len(car.cmds)
        time.sleep(0.06)                      # >= one control frame after the kill
        assert all(c[2] == 0.0 for c in car.cmds[n:])
        assert car.cmds[-1][2] == 0.0


def test_killed_car_gets_active_neutral_when_frames_stop(fake):
    """Kill must actively command neutral, not go silent: with the stream stalled the control
    thread sends nothing, so the watchdog re-sends wheel 50 / speed 0 every tick."""
    s, car = fake
    s.manual()
    s.joystick(30, 60)
    assert _wait(lambda: car.cmds[-1][2] == 60.0)
    car.freeze.set()
    s.kill("test")
    time.sleep(0.15)                          # let a frame in flight drain
    t0 = time.perf_counter()
    time.sleep(1.0)
    resent = [c for c in car.cmds if c[0] >= t0]
    assert len(resent) >= 5                   # ~50 ms ticks once frames are 0.5 s stale
    assert all(c[1:] == (50.0, 0.0) for c in resent)


def test_idle_car_gets_active_neutral_when_frames_stop(fake):
    s, car = fake
    car.freeze.set()
    time.sleep(0.15)
    t0 = time.perf_counter()
    time.sleep(1.0)
    resent = [c for c in car.cmds if c[0] >= t0]
    assert resent and all(c[1:] == (50.0, 0.0) for c in resent)
    assert not s.status.watchdog              # the NO FRAMES chip is for driving modes only


class SlowSendCar(FakeCar):
    """set_control blocks for `slow_s` while `slow` is set (a car link that stalls)."""

    def __init__(self):
        super().__init__()
        self.slow = threading.Event()
        self.slow_s = 0.8

    def set_control(self, wheel, speed):
        if self.slow.is_set():
            time.sleep(self.slow_s)
        super().set_control(wheel, speed)


def test_slow_websocket_command_does_not_block_http_kill(tmp_path):
    """A WS command that blocks (car link stalled) runs off the event loop, so the HTTP
    /api/kill fallback and the status push are still served meanwhile."""
    from fastapi.testclient import TestClient

    car = SlowSendCar()
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, races_dir=tmp_path))
    try:
        with TestClient(create_app(s)) as c, c.websocket_connect("/ws") as ws:
            ws.receive_json()
            car.slow.set()
            ws.send_json({"type": "cmd", "cmd": "idle"})   # blocks ~0.8 s in set_control
            time.sleep(0.1)
            w0 = time.perf_counter()
            assert c.get("/api/status").status_code == 200
            assert time.perf_counter() - w0 < 0.4               # the loop was not blocked
            car.slow.clear()
    finally:
        s.close()


def test_page_dead_man_kill_and_cap_behaviour():
    """Runs the page script under Node with a stub DOM (web_page_harness.js): throttle ramp and
    release, key auto-repeat, one WS + one HTTP kill per Space press, dead man on context menu,
    blur, hidden tab and Cmd, speed cap 1-9 / 0 with a lower cap applied at once, pad
    pointercancel, no joystick command outside manual mode."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    harness = Path(__file__).with_name("web_page_harness.js")
    r = subprocess.run([node, str(harness), str(PAGE)], text=True, capture_output=True, timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("ok ") == 10
