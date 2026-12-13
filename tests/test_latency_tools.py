"""Latency work: timing log, low-delay capture options, frozen / bad frame
handling, lean recording. Every feature is OFF by default (flag-off tests)."""

import json
import os
import threading
import time

import cv2
import numpy as np
import pytest

from mobilcar import pipeline
from mobilcar.config import DEFAULT_CONFIG_PATH, Config, load_config
from mobilcar.pipeline import FrameReader, LanePipeline
from mobilcar.recorder import AsyncRecorderWriter, Recorder
from mobilcar.stream import (ENV_NAME, FrozenDetector, ffmpeg_capture_options, frame_is_valid,
                             low_delay_env, open_capture)
from mobilcar.timing import StreamCounters, TimingLog
from synthetic import make_frame


@pytest.fixture
def cfg():
    c = load_config()
    c.video.reconnect_delay_s = 0.0
    return c


def _frames(cfg, n=8, big=False):
    out = [make_frame(cfg, shift=float(i % 5)) for i in range(n)]
    return [cv2.resize(f, (1280, 720)) for f in out] if big else out


class FakeCap:
    """Yields `frames` once, then the stream ends (read -> False)."""
    def __init__(self, frames, on_end=None):
        self.frames, self.i, self.on_end = frames, 0, on_end

    def set(self, *a):
        return True

    def get(self, *a):
        return 0.0

    def isOpened(self):
        return True

    def read(self):
        if self.i < len(self.frames):
            self.i += 1
            return True, self.frames[self.i - 1]
        if self.on_end:
            self.on_end()
        return False, None

    def release(self):
        pass


def _count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def run_reader(cfg, tmp_path, frames, on_frame=None, timing=None, is_moving=None):
    rec = Recorder(tmp_path, 25.0, save_original=False, save_overlay=False)
    holder = {}
    cap = FakeCap(frames, on_end=lambda: setattr(holder["r"], "running", False))
    counters = StreamCounters()
    r = FrameReader("rtsp://fake", cfg, rec, LanePipeline(cfg), on_frame=on_frame,
                    opener=lambda url: cap, counters=counters, timing=timing, is_moving=is_moving)
    holder["r"] = r
    r.run()                                   # synchronous: ends when the fake stream ends
    rec.close()
    return r, counters


# ------------------------------------------------------------ flags are off
def test_every_new_flag_defaults_to_off():
    c = Config()
    assert (c.stream.low_delay, c.stream.frozen_check, c.stream.validate_frames) == (False, False, False)
    assert c.stream.rtsp_transport == ""                       # transport: as today
    assert c.timing.enabled is False and c.timing.console_every_s == 0 and c.timing.overlay is False
    assert c.live.lean is False
    j = json.loads(DEFAULT_CONFIG_PATH.read_text())
    for sec in ("stream", "timing", "live"):
        assert j[sec] == c.to_dict()[sec]                        # default.json == dataclass defaults


def test_flags_off_live_run_writes_only_the_old_files(cfg, tmp_path, monkeypatch):
    frames = _frames(cfg, 10)
    n = []
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda url: (n.append(1), FakeCap(frames) if len(n) == 1
                                                                     else FakeCap([]))[1])
    run_dir = pipeline.run_live("rtsp://fake", cfg, str(tmp_path / "o"), show=False, seconds=0.6,
                                record=False)
    assert sorted(p.name for p in run_dir.iterdir()) == ["commands.csv"]    # no timing files, no videos
    assert not [t for t in threading.enumerate() if isinstance(t, AsyncRecorderWriter)]


def test_default_open_is_plain_videocapture_when_low_delay_is_off(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda *a: calls.append(a) or object())
    monkeypatch.delenv(ENV_NAME, raising=False)
    open_capture("rtsp://x", cfg)
    assert calls == [("rtsp://x",)] and ENV_NAME not in os.environ


# ------------------------------------------------------------ low-delay options
def test_ffmpeg_options_string(cfg):
    s = ffmpeg_capture_options(cfg.stream)
    assert s == "fflags;nobuffer|flags;low_delay|probesize;32768|analyzeduration;0|max_delay;0"
    cfg.stream.rtsp_transport = "udp"
    cfg.stream.extra_options = "reorder_queue_size;0"
    s = ffmpeg_capture_options(cfg.stream)
    assert s.startswith("rtsp_transport;udp|fflags;nobuffer") and s.endswith("|reorder_queue_size;0")


def test_low_delay_sets_env_only_while_opening_and_uses_ffmpeg_backend(cfg, monkeypatch):
    seen = []

    def fake_vc(*a):
        seen.append((a, os.environ.get(ENV_NAME)))
        return object()

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", fake_vc)
    monkeypatch.setenv(ENV_NAME, "x")
    monkeypatch.delenv(ENV_NAME)                     # (registers: absent again after the test)
    cfg.stream.low_delay = True
    open_capture("rtsp://x", cfg)
    (args, env_during), = seen
    assert args == ("rtsp://x", cv2.CAP_FFMPEG)
    assert "fflags;nobuffer" in env_during and "rtsp_transport" not in env_during
    assert ENV_NAME not in os.environ                # the process is left as it was


def test_options_the_user_exported_are_respected(cfg, monkeypatch):
    monkeypatch.setenv(ENV_NAME, "rtsp_transport;tcp")
    with low_delay_env(cfg.stream) as used:
        assert used == "rtsp_transport;tcp"
    assert os.environ[ENV_NAME] == "rtsp_transport;tcp"


def test_low_delay_options_do_not_leak_into_other_captures(cfg, tmp_path, monkeypatch):
    """ffmpeg options apply to the capture opened with them (they dropped a
    frame of a plain mp4 in a trial) - a capture opened afterwards is plain."""
    monkeypatch.setenv(ENV_NAME, "x")
    monkeypatch.delenv(ENV_NAME)
    path = tmp_path / "v.mp4"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 360))
    for i in range(20):
        wr.write(make_frame(cfg, shift=float(i)))
    wr.release()
    cfg.stream.low_delay = True
    open_capture(str(path), cfg).release()
    assert _count_frames(path) == 20


# ------------------------------------------------------------ frozen / bad frames
def test_frame_is_valid():
    good = np.zeros((360, 640, 3), np.uint8)
    assert frame_is_valid(good) and frame_is_valid(good, good.shape)
    assert not frame_is_valid(None)
    assert not frame_is_valid(np.zeros((360, 640), np.uint8))
    assert not frame_is_valid(np.zeros((360, 640, 4), np.uint8))
    assert not frame_is_valid(np.zeros((2, 2, 3), np.uint8))
    assert not frame_is_valid(np.zeros((300, 640, 3), np.uint8), good.shape)
    assert not frame_is_valid(good.astype(np.float32))


def test_frozen_detector_flags_n_identical_frames():
    rng = np.random.default_rng(1)
    f = rng.integers(0, 255, (164, 640, 3), dtype=np.uint8)
    d = FrozenDetector(limit=3, diff=0.05)
    assert [d.update(f.copy()) for _ in range(6)] == [False, False, False, True, True, True]
    assert d.update(rng.integers(0, 255, f.shape, dtype=np.uint8)) is False      # a new picture resets
    assert d.run == 0 and d.total == 3


def test_frozen_detector_ignores_small_noise_and_a_stopped_car():
    rng = np.random.default_rng(2)
    base = rng.integers(40, 200, (164, 640, 3), dtype=np.uint8)
    d = FrozenDetector(limit=2, diff=0.05)
    for _ in range(8):                           # sensor noise: pictures differ -> never frozen
        noisy = np.clip(base.astype(int) + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8)
        assert d.update(noisy) is False
    d = FrozenDetector(limit=2)
    assert not any(d.update(base.copy(), moving=False) for _ in range(10))   # car told to stand still


def test_reader_frozen_check_stops_feeding_the_watchdog(cfg, tmp_path):
    cfg.stream.frozen_check, cfg.stream.frozen_frames = True, 3
    f = _frames(cfg, 1, big=True)[0]
    calls = []
    r, counters = run_reader(cfg, tmp_path, [f.copy() for _ in range(6)], on_frame=lambda: calls.append(1))
    assert len(calls) == 3 and counters.frozen_frames == 3 and r.count == 6   # frames still reach the pipeline


def test_reader_frozen_check_off_feeds_every_frame(cfg, tmp_path):
    f = _frames(cfg, 1, big=True)[0]
    calls = []
    run_reader(cfg, tmp_path, [f.copy() for _ in range(6)], on_frame=lambda: calls.append(1))
    assert len(calls) == 6


def test_reader_frozen_check_not_while_the_car_stands_still(cfg, tmp_path):
    cfg.stream.frozen_check, cfg.stream.frozen_frames = True, 3
    f = _frames(cfg, 1, big=True)[0]
    calls = []
    run_reader(cfg, tmp_path, [f.copy() for _ in range(6)], on_frame=lambda: calls.append(1),
               is_moving=lambda: False)
    assert len(calls) == 6                                  # no deadlock at the start line


def test_reader_validate_drops_bad_frames_without_stalling(cfg, tmp_path):
    cfg.stream.validate_frames = True
    g = _frames(cfg, 1, big=True)[0]
    seq = [g, None, g, np.zeros((10, 10), np.uint8), g, g[:300]]     # last: wrong shape vs the first
    r, counters = run_reader(cfg, tmp_path, seq)
    assert r.count == 3 and counters.bad_frames == 3 and counters.frames_read == 6


def test_too_many_bad_frames_reconnect(cfg, tmp_path, capsys):
    cfg.stream.validate_frames, cfg.stream.max_bad_frames = True, 4
    r, counters = run_reader(cfg, tmp_path, [None] * 10)
    assert counters.bad_frames == 10 and counters.reconnects == 2   # gave up after 4, again after 4, then 2 left
    assert "reconnecting" in capsys.readouterr().out


# ------------------------------------------------------------ timing
def _run_live(cfg, tmp_path, monkeypatch, frames, record=False, slow=0.0, seconds=1.0):
    opened = []

    class Cap(FakeCap):
        def __init__(self, url):
            super().__init__(frames if not opened else [])
            opened.append(url)

        def read(self):
            if self.i < len(self.frames):
                time.sleep(0.004)
            return super().read()

        def isOpened(self):
            return len(opened) == 1

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", Cap)
    if slow:
        real = pipeline.LanePipeline.step
        monkeypatch.setattr(pipeline.LanePipeline, "step",
                            lambda self, f, t, **kw: (time.sleep(slow), real(self, f, t, **kw))[1])
    run_dir = pipeline.run_live("rtsp://fake", cfg, str(tmp_path / "out"), show=False, seconds=seconds,
                                record=record)
    monkeypatch.undo()
    return run_dir


def test_timing_log_files_and_ordering(cfg, tmp_path, monkeypatch):
    cfg.timing.enabled = True
    frames = _frames(cfg, 40)
    run_dir = _run_live(cfg, tmp_path, monkeypatch, frames, slow=0.02)
    lines = (run_dir / "timing.csv").read_text().splitlines()
    header = lines[0].split(",")
    assert header[:4] == ["frame", "t_arrive", "t_step_done", "t_cmd_sent"]
    rows = [dict(zip(header, l.split(","))) for l in lines[1:]]
    assert 3 <= len(rows) <= len(frames)
    for r in rows:
        assert float(r["t_arrive"]) <= float(r["t_step_done"]) <= float(r["t_cmd_sent"])
        assert float(r["total_ms"]) >= float(r["step_ms"]) - 0.01
    summ = json.loads((run_dir / "timing_summary.json").read_text())
    assert summ["processed_frames"] == len(rows)
    assert summ["skipped_frames"] + summ["processed_frames"] == len(frames)   # every frame accounted for
    assert summ["skipped_frames"] > 0                                          # step was slower than the stream
    assert summ["counters"]["frames_read"] == len(frames)
    assert summ["step_ms"]["p50"] >= 20.0
    # the control output file keeps its format and has a row for every frame
    cmd = (run_dir / "commands.csv").read_text().splitlines()
    assert cmd[0] == "time,frame,wheel,speed,processed" and len(cmd) == 1 + len(frames)


def test_timing_without_csv_writes_nothing_but_counts(cfg, tmp_path, monkeypatch, capsys):
    cfg.timing.enabled, cfg.timing.csv, cfg.timing.console_every_s = True, False, 0.05
    run_dir = _run_live(cfg, tmp_path, monkeypatch, _frames(cfg, 30), slow=0.02)
    assert sorted(p.name for p in run_dir.iterdir()) == ["commands.csv"]
    out = capsys.readouterr().out
    assert "[timing] in" in out and "CAP_PROP_BUFFERSIZE" in out


def test_timing_counters_and_rates_unit(tmp_path):
    c = StreamCounters()
    from mobilcar.config import TimingConfig
    tl = TimingLog(tmp_path, TimingConfig(enabled=True), c)
    t = tl.t0
    for i in range(10):
        tl.note_arrival(t + i * 0.05)                        # 20 fps
        tl.log(i, t + i * 0.05, t + i * 0.05 + 0.001, t + i * 0.05 + 0.011, t + i * 0.05 + 0.012,
               t + i * 0.05 + 0.013, 0.5, 2 if i == 3 else 0)
    assert tl.fps_in() == pytest.approx(20.0, rel=0.01) and tl.fps_proc() == pytest.approx(20.0, rel=0.01)
    s = tl.close()
    assert s["skipped_frames"] == 2 and s["processed_frames"] == 10
    assert s["total_ms"]["p50"] == pytest.approx(12.0, abs=0.01) and s["step_ms"]["p50"] == pytest.approx(10.0, abs=0.01)
    assert s["wait_ms"]["p50"] == pytest.approx(1.0, abs=0.01)


# ------------------------------------------------------------ lean recording
def test_async_writer_never_blocks_and_counts_drops(tmp_path, monkeypatch):
    rec = Recorder(tmp_path, 25.0)
    gate = threading.Event()
    real = rec.write_original
    monkeypatch.setattr(rec, "write_original", lambda f: (gate.wait(5), real(f))[1])   # a stalled disk
    counters = StreamCounters()
    w = AsyncRecorderWriter(rec, maxsize=3, counters=counters)
    w.start()
    frame = np.zeros((20, 30, 3), np.uint8)
    t0 = time.perf_counter()
    results = [w.put_original(frame) for _ in range(20)]
    assert time.perf_counter() - t0 < 0.5                       # did not wait for the stalled writer
    assert counters.record_dropped == results.count(False) >= 15
    gate.set()
    w.close()
    rec.close()
    assert len(rec._orig.shapes) == results.count(True)          # what was accepted was written


def test_async_writer_keeps_order_and_redraws_off_thread(tmp_path):
    rec = Recorder(tmp_path, 25.0)
    w = AsyncRecorderWriter(rec, maxsize=32)
    w.start()
    names = []

    def redraw(c, result):
        names.append(threading.current_thread().name)
        return np.full((4, 6, 3), 9, np.uint8)

    w.put_overlay(np.full((4, 6, 3), 1, np.uint8))
    w.put_redraw(redraw, None, None)
    w.put_overlay(np.full((4, 6, 3), 2, np.uint8))
    w.close()
    rec.close()
    assert len(rec._over.shapes) == 3 and names and names[0] != threading.main_thread().name
    assert _count_frames(tmp_path / "overlay.mp4") == 3


def test_lean_record_has_every_frame_and_restores_birdseye(cfg, tmp_path, monkeypatch):
    cfg.live.lean = True
    frames = _frames(cfg, 40)
    shown_before = cfg.overlay.show_birdseye
    run_dir = _run_live(cfg, tmp_path, monkeypatch, frames, record=True, slow=0.02)
    rows = (run_dir / "commands.csv").read_text().splitlines()[1:]
    assert len(rows) == len(frames) and "0" in [r.split(",")[4] for r in rows]   # some skipped
    for name in ("original.mp4", "overlay.mp4"):
        assert _count_frames(run_dir / name) == len(frames)
    assert cfg.overlay.show_birdseye is shown_before


def test_lean_flag_off_still_redraws_in_the_loop(cfg, tmp_path, monkeypatch):
    seen = []
    real = pipeline.LanePipeline.redraw
    monkeypatch.setattr(pipeline.LanePipeline, "redraw",
                        lambda self, *a, **k: (seen.append(threading.current_thread().name), real(self, *a, **k))[1])
    run_dir = _run_live(cfg, tmp_path, monkeypatch, _frames(cfg, 30), record=True, slow=0.02)
    assert seen and set(seen) == {threading.main_thread().name}     # as before: the main loop draws


def test_deferred_render_matches_normal_overlay(cfg):
    frame=make_frame(cfg)
    normal=LanePipeline(cfg).step(frame,0.)
    pipe=LanePipeline(cfg)
    deferred=pipe.step(frame,0.,render=False)
    np.testing.assert_array_equal(deferred.overlay,deferred.frame)
    np.testing.assert_array_equal(pipe.render_result(deferred),normal.overlay)
    assert deferred.command.wheel==normal.command.wheel


def test_live_sends_control_before_drawing_overlay(cfg,tmp_path,monkeypatch):
    events=[]
    class Link:
        speed=0.
        def start(self):pass
        def stop(self):pass
        def frame_received(self):pass
        def set_command(self,wheel,speed):events.append('command')
    real_draw=LanePipeline._draw
    def draw(self,*args,**kwargs):
        events.append('draw')
        return real_draw(self,*args,**kwargs)
    monkeypatch.setattr(LanePipeline,'_draw',draw)
    frames=_frames(cfg,3)
    cap=FakeCap(frames)
    monkeypatch.setattr(pipeline.cv2,'VideoCapture',lambda url:cap)
    pipeline.run_live('fake://',cfg,str(tmp_path),show=False,seconds=.1,record=True,link=Link())
    assert 'command' in events and 'draw' in events
    assert events.index('command')<events.index('draw')
