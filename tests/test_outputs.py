"""REQ-02, 09, 14-16, 23, NFR-05: offline runs, CSV format, UDP packets, watchdog."""

import csv
import socket
import time

import cv2
import numpy as np
import pytest

from mobilcar import pipeline
from mobilcar.car_link import CarLink, build_packet, speed_to_byte, wheel_to_byte, BASE_PACKET
from mobilcar.config import load_config
from synthetic import make_frame


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def video(tmp_path, cfg):
    path = tmp_path / "synthetic.mp4"
    w, h = cfg.video.work_width, cfg.video.work_height
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
    for i in range(12):
        wr.write(make_frame(cfg, shift=float(i * 3)))
    wr.release()
    return path


def read_csv(run_dir):
    with open(run_dir / "commands.csv", newline="") as f:
        return list(csv.reader(f))


def test_offline_run_outputs_and_no_udp(cfg, video, tmp_path, monkeypatch):
    def no_socket(*a, **k):
        raise AssertionError("offline mode must not open a socket")
    monkeypatch.setattr(socket, "socket", no_socket)
    run_dir = pipeline.run_video(str(video), cfg, str(tmp_path / "out"), record=True)
    rows = read_csv(run_dir)
    assert rows[0] == ["time", "frame", "wheel", "speed", "processed"]
    assert len(rows) == 1 + 12
    assert [int(r[1]) for r in rows[1:]] == list(range(12))
    assert float(rows[2][0]) == pytest.approx(0.05, abs=1e-3)
    for r in rows[1:]:
        assert 0 <= int(r[2]) <= 100 and 0 <= int(r[3]) <= 100 and r[4] == "1"
    assert (run_dir / "overlay.mp4").exists()
    # offline runs also save original.mp4, cut at the fixed crop row
    orig = run_dir / "original.mp4"
    assert orig.exists()
    cap = cv2.VideoCapture(str(orig))
    sizes, frames = set(), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        sizes.add(f.shape)
        frames.append(f)
    cap.release()
    assert len(frames) == 12 and len(sizes) == 1      # constant frame size
    h, w = frames[0].shape[:2]
    assert w == 640 and h < 360
    # the crop has no overlay drawings: its pixels are the camera frame cut at the
    # same rows (only video compression noise), unlike overlay.mp4
    src = make_frame(cfg, shift=0.0)[360 - h:].astype(int)
    cap = cv2.VideoCapture(str(run_dir / "overlay.mp4"))
    ok, over = cap.read()
    cap.release()
    assert ok and over.shape == frames[0].shape
    d_orig = float(np.abs(frames[0].astype(int) - src).mean())
    d_over = float(np.abs(over.astype(int) - src).mean())
    assert d_orig < 12.0 and d_over > 2 * d_orig


def test_no_videos_without_record(cfg, video, tmp_path):
    """Videos are saved only with --record; the CSV is always saved."""
    run_dir = pipeline.run_video(str(video), cfg, str(tmp_path / "out"), process_every=2)
    assert len(read_csv(run_dir)) == 1 + 12
    assert not list(run_dir.glob("*.mp4")) and not list(run_dir.glob(".*.raw"))


def _count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def test_live_record_overlay_has_every_frame(cfg, tmp_path, monkeypatch):
    """Live + record: frames arrive faster than they are processed, so some
    are skipped; overlay.mp4 must still have one frame per camera frame, like
    original.mp4 and the CSV, and the videos use the measured stream fps."""
    cfg.video.reconnect_delay_s = 0.01
    frames = [make_frame(cfg, shift=float(i % 7)) for i in range(40)]
    opened = []

    class FakeCap:
        def __init__(self, url):
            opened.append(url)
            self.i = 0
            self.ok = len(opened) == 1                    # the stream ends after one pass

        def set(self, *a):
            pass

        def isOpened(self):
            return self.ok

        def read(self):
            if self.i < len(frames):
                time.sleep(0.005)                         # 200 fps
                self.i += 1
                return True, frames[self.i - 1]
            return False, None

        def release(self):
            pass

    real_step = pipeline.LanePipeline.step

    def slow_step(self, frame, t):                            # 50 fps, slower than the stream
        time.sleep(0.02)                                      # on any computer (a fast Mac
        return real_step(self, frame, t)                      # skipped no frames before)

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(pipeline.LanePipeline, "step", slow_step)
    run_dir = pipeline.run_live("rtsp://fake", cfg, str(tmp_path / "out"), drive=False,
                                show=False, seconds=1.0, record=True)
    monkeypatch.undo()                                     # real VideoCapture to read the results
    rows = read_csv(run_dir)[1:]
    assert len(rows) == len(frames)
    assert "0" in [r[4] for r in rows]                     # some frames were skipped
    assert _count_frames(run_dir / "original.mp4") == len(frames)
    assert _count_frames(run_dir / "overlay.mp4") == len(frames)
    cap = cv2.VideoCapture(str(run_dir / "overlay.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert fps > 60                                        # measured (~200), not the 25 fps default


def test_skipped_frames_carry_last_command(cfg, video, tmp_path):
    run_dir = pipeline.run_video(str(video), cfg, str(tmp_path / "out"), process_every=3)
    rows = read_csv(run_dir)[1:]
    assert [r[4] for r in rows] == ["1", "0", "0"] * 4
    for i in range(0, 12, 3):
        assert rows[i + 1][2:4] == rows[i][2:4] == rows[i + 2][2:4]


def test_same_input_same_csv(cfg, video, tmp_path):
    a = read_csv(pipeline.run_video(str(video), cfg, str(tmp_path / "a")))
    b = read_csv(pipeline.run_video(str(video), cfg, str(tmp_path / "b")))
    assert a == b                                     # NFR-05


def test_image_mode(cfg, tmp_path):
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), make_frame(cfg, shift=30.0))
    out, res = pipeline.run_image(str(path), cfg, str(tmp_path / "o.png"))
    assert out.exists() and res.command.wheel > 50


# ---------------- car link (UDP) ----------------
def test_packet_matches_starter_code():
    assert build_packet(0x80, 0x80) == BASE_PACKET          # template already has checksum 0x80
    p = build_packet(0xC0, 0x8A)
    assert p[9] == 0xC0 and p[10] == 0x8A and p[14] == 0xC0 ^ 0x8A ^ 0x80
    assert len(p) == 16 and p[:9] == BASE_PACKET[:9]


def test_byte_mapping(cfg):
    c = cfg.car
    assert wheel_to_byte(c, 0) == 0x40 and wheel_to_byte(c, 50) == 0x80 and wheel_to_byte(c, 100) == 0xC0
    assert wheel_to_byte(c, 150) == 0xC0                     # clamped
    assert speed_to_byte(c, 0) == 0x80 and speed_to_byte(c, 100) == c.throttle_max_byte
    assert speed_to_byte(c, -20) == 0x80                     # never reverse


class FakeSocket:
    def __init__(self):
        self.sent = []

    def sendto(self, data, addr):
        self.sent.append((bytes(data), addr))

    def close(self):
        pass


def test_watchdog_sends_stop_without_frames(cfg):
    now = [100.0]
    sock = FakeSocket()
    link = CarLink(cfg.car, sock=sock, clock=lambda: now[0])
    link.frame_received()
    link.set_command(70, 60)
    assert sock.sent[-1][0][10] == speed_to_byte(cfg.car, 60)
    assert sock.sent[-1][1] == (cfg.car.ip, cfg.car.port)
    now[0] += 0.29
    link.send_now()
    assert sock.sent[-1][0][10] == speed_to_byte(cfg.car, 60)
    now[0] += 0.02                                            # 310 ms without a frame
    link.send_now()
    assert sock.sent[-1][0][10] == 0x80                       # REQ-23: Speed 0
    assert sock.sent[-1][0][9] == wheel_to_byte(cfg.car, 70)


def test_watchdog_sends_stop_when_control_loop_hangs(cfg):
    """Frames keep arriving, but no new command: the loop is stuck -> Speed 0."""
    now = [100.0]
    sock = FakeSocket()
    link = CarLink(cfg.car, sock=sock, clock=lambda: now[0])
    link.frame_received()
    link.set_command(40, 60)
    for _ in range(3):                                        # frames every 100 ms, no command
        now[0] += 0.1
        link.frame_received()
    now[0] += 0.01                                            # 310 ms since the last command
    link.send_now()
    assert sock.sent[-1][0][10] == 0x80                       # REQ-23: Speed 0
    assert sock.sent[-1][0][9] == wheel_to_byte(cfg.car, 40)
    link.set_command(40, 60)                                  # the loop is back
    assert sock.sent[-1][0][10] == speed_to_byte(cfg.car, 60)


def test_watchdog_keeps_speed_while_commands_are_fresh(cfg):
    now = [100.0]
    sock = FakeSocket()
    link = CarLink(cfg.car, sock=sock, clock=lambda: now[0])
    for _ in range(10):                                       # 40 ms per frame, 400 ms in all
        now[0] += 0.04
        link.frame_received()
        link.set_command(50, 55)
        link.send_now()
        assert sock.sent[-1][0][10] == speed_to_byte(cfg.car, 55)


def test_stop_sends_stop_packets(cfg, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    sock = FakeSocket()
    link = CarLink(cfg.car, sock=sock)
    link.stop()
    assert len(sock.sent) == 10
    assert all(p[10] == 0x80 and p[9] == 0x80 for p, _ in sock.sent)


def test_config_rejects_unknown_key(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"controller": {"no_such_key": 1}}')
    with pytest.raises(KeyError):
        load_config(p)
