"""v3.0: the car's UDP video (ASG4 capture worker) and the ASG4 command map, against ASG4's fake car."""
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar.config import CarConfig, Config  # noqa: E402
from mobilcar.car_link import asg4_bytes, speed_to_byte, wheel_to_byte  # noqa: E402
from mobilcar.udp_video import LiveOpener, UdpCapture, use_vendor  # noqa: E402

use_vendor()
pytest.importorskip("av")


def _free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def frames():
    from app.real.fake_car import synthetic_frames
    return synthetic_frames(50, 320, 192)


@pytest.fixture
def fake(frames):
    from app.real.fake_car import FakeCar
    f = FakeCar(frames)
    yield f
    f.close()


def _udp_cfg(fake) -> tuple[Config, dict]:
    cfg = Config()
    cfg.car.ip = "127.0.0.1"
    cfg.stream.source = "udp"
    cfg.stream.udp_video_port = _free_udp_port()
    cfg.stream.udp_first_frame_s = 8.0
    over = {"car_cmd_port": fake.cmd_port, "local_cmd_port": 0}
    return cfg, over


def test_udp_capture_gives_newest_frames_in_order(fake):
    from app.real.fake_car import read_marker
    cfg, over = _udp_cfg(fake)
    cap = UdpCapture(cfg, **over)
    try:
        got = []
        end = time.perf_counter() + 4.0
        while time.perf_counter() < end:
            ok, img = cap.read()
            assert ok
            got.append(read_marker(img))
        assert len(got) >= 40                       # ~25 fps once the worker runs
        steps = [(b - a) % 50 for a, b in zip(got, got[1:])]
        assert all(s >= 1 for s in steps)           # never repeated, never older
        assert np.median(steps) == 1                # almost every frame
    finally:
        cap.release()


def test_opener_falls_back_to_rtsp_when_no_udp():
    cfg = Config()
    cfg.stream.source = "udp"
    cfg.stream.udp_first_frame_s = 0.05
    calls = []

    class NoFrames:
        frames = 0

        def read(self):
            return False, None

        def release(self):
            pass

    op = LiveOpener(cfg, on_fallback=lambda: calls.append(1), udp_factory=NoFrames,
                    rtsp_factory=lambda url: ("rtsp", url))
    first = op("rtsp://x")
    assert first.read() == (False, None)
    assert op("rtsp://x") == ("rtsp", "rtsp://x")
    assert op("rtsp://x") == ("rtsp", "rtsp://x")
    assert calls == [1]


def test_opener_keeps_udp_after_it_worked_once():
    cfg = Config()
    cfg.stream.source = "udp"

    class Once:
        def __init__(self):
            self.frames = 0

        def read(self):
            self.frames += 1
            return True, np.zeros((2, 2, 3), np.uint8)

        def release(self):
            pass

    op = LiveOpener(cfg, udp_factory=Once, rtsp_factory=lambda url: "rtsp")
    c = op("u")
    assert c.read()[0]
    assert op("u") != "rtsp"                       # a dropped stream reconnects to UDP, not RTSP


def test_asg4_command_map_matches_vendored():
    from app.real.config import RealCarConfig
    m = RealCarConfig.from_yaml().mapping
    c = CarConfig(command_map="asg4")
    for w in range(0, 101):
        for s in (0, 1, 16, 30, 55, 100):
            assert (wheel_to_byte(c, w), speed_to_byte(c, s)) == m.channels(w, s)
    assert asg4_bytes(c, 50, 0) == (0x80, 0x80)


def test_linear_map_unchanged():
    c = CarConfig(steering_min_byte=32, steering_max_byte=0xC0, throttle_max_byte=166)
    assert wheel_to_byte(c, 0) == 32 and wheel_to_byte(c, 100) == 0xC0
    assert speed_to_byte(c, 0) == 0x80 and speed_to_byte(c, 50) == 147


def test_run_live_udp_asg_end_to_end(fake, tmp_path):
    """run_live over UDP with the ASG4 engine: frames arrive, commands reach the fake car, run saved."""
    from mobilcar import pipeline
    from mobilcar.car_link import CarLink
    from mobilcar.udp_video import LiveOpener
    cfg, over = _udp_cfg(fake)
    cfg.asg.enabled = True
    cfg.car.command_map = "asg4"
    cfg.car.port = fake.ctl_port
    opener = LiveOpener(cfg, udp_factory=lambda: UdpCapture(cfg, **over))
    link = CarLink(cfg.car)
    run_dir = pipeline.run_live("unused", cfg, str(tmp_path), drive=False, show=False, seconds=4.0,
                                record=True, opener=opener, link=link)
    rows = (Path(run_dir) / "commands.csv").read_text().splitlines()
    assert len(rows) > 40
    assert (Path(run_dir) / "overlay.mp4").exists()
    assert len(fake.controls) > 10                 # packets reached the car
    assert all(ch1 == 0x80 or 0 <= ch1 <= 255 for _, ch1, _ in fake.controls)
