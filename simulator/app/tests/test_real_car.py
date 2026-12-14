"""RealCar (S13): protocol, command mapping (no reverse, deadzone, per-side steering), and the live path
against a FakeCar on localhost: correct frames, immediate sends, dead man, worker restart, session kill."""
from __future__ import annotations

import math
import socket
import time

import numpy as np
import pytest

from app.real.config import CommandMap, LinkConfig, RealCarConfig
from app.real.protocol import (NEUTRAL, NEUTRAL_PACKET, Reassembler, control_packet, fragment,
                               parse_header, video_start_packet)


# ---------------- protocol ----------------
def test_packets_match_the_s13a_capture():
    assert video_start_packet(1234) == bytes.fromhex("a88a200008000000010002000000d204")
    assert NEUTRAL_PACKET == bytes.fromhex("ca47d500000000006680808000008099")
    p = control_packet(0xA6, 0x5F)
    assert p[14] == p[9] ^ p[10] ^ p[11] ^ p[12] ^ p[13] and p[15] == 0x99


def test_fragment_reassemble_roundtrip_out_of_order():
    rs = Reassembler()
    frame = bytes(range(256)) * 20                       # 5120 B -> 4 fragments
    frags = fragment(frame, 7, 123)
    assert len(frags) == 4 and parse_header(frags[0]).n_frags == 4
    for f in (frags[2], frags[0], frags[3]):
        assert rs.push(f) is None
    assert rs.push(frags[1]) == (7, 123, frame)


def test_late_and_incomplete_frames_are_dropped():
    rs = Reassembler()
    a, b = fragment(b"x" * 3000, 1, 0), fragment(b"y" * 100, 2, 0)
    rs.push(a[0])                                        # frame 1 partial
    assert rs.push(b[0])[0] == 2                         # frame 2 completes first
    assert rs.incomplete == 1                            # frame 1 can no longer be shown
    assert rs.push(a[1]) is None and rs.late == 1        # its late fragment is not delivered


# ---------------- mapping ----------------
@pytest.mark.parametrize("speed", [-100, -1, -0.01, 0, float("nan"), float("-inf"), 1, 50, 100, 1e9])
def test_no_reverse_ever(speed):
    assert CommandMap().ch2(speed) >= NEUTRAL


def test_throttle_mapping_deadzone_and_cap():
    m = CommandMap(throttle_deadzone=14, throttle_max=38)
    assert m.ch2(0) == NEUTRAL                           # exact neutral = the brake
    assert m.ch2(0.5) == NEUTRAL + 14                    # first non-zero speed starts at the deadzone
    assert m.ch2(100) == m.ch2(500) == NEUTRAL + 38      # traction-safe cap
    assert NEUTRAL + 14 < m.ch2(50) < NEUTRAL + 38


def test_steering_per_side_scale_and_trim():
    m = CommandMap(steer_trim=3, steer_right_max=64, steer_left_max=48)
    assert m.ch1(50) == NEUTRAL + 3
    assert m.ch1(100) == NEUTRAL + 3 + 64 and m.ch1(0) == NEUTRAL + 3 - 48
    assert m.ch1(float("nan")) == NEUTRAL + 3 and m.ch1(1e6) == m.ch1(100)


def test_steering_extension_is_identical_below_the_knee_monotone_and_ends_at_sat():
    """S13s: right side extends 61 -> 96 only past the knee (wheel > 95); the left (no sat) is untouched."""
    old = CommandMap(steer_trim=-1, steer_right_max=61, steer_left_max=64)
    ext = CommandMap(steer_trim=-1, steer_right_max=61, steer_left_max=64, steer_right_sat=96, steer_ext_knee=0.9)
    wheels = np.linspace(0, 100, 2001)
    for w in wheels:
        if w <= 95.0:
            assert ext.ch1(w) == old.ch1(w)
    ch = [ext.ch1(w) for w in wheels]
    assert all(b >= a for a, b in zip(ch, ch[1:]))                 # monotone over the whole wheel range
    assert ext.ch1(100) == NEUTRAL - 1 + 96 and ext.ch1(1e6) == ext.ch1(100)
    assert ext.ch1(0) == old.ch1(0) == NEUTRAL - 1 - 64
    assert old.ch1(97.5) < ext.ch1(97.5) < ext.ch1(100)
    left = CommandMap(steer_right_max=61, steer_left_max=48, steer_left_sat=96)
    assert left.ch1(0) == NEUTRAL - 96 and left.ch1(5) == NEUTRAL - round(0.9 * 48)


def test_bad_mapping_is_rejected():
    with pytest.raises(ValueError):
        CommandMap(throttle_deadzone=40, throttle_max=38)
    with pytest.raises(ValueError):
        CommandMap(steer_right_max=0)
    with pytest.raises(ValueError):
        CommandMap(steer_right_max=61, steer_right_sat=50)       # below the max
    with pytest.raises(ValueError):
        CommandMap(steer_right_sat=130)
    with pytest.raises(ValueError):
        CommandMap(steer_ext_knee=1.0)


def test_yaml_loads_and_rejects_unknown_keys(tmp_path):
    cfg = RealCarConfig.from_yaml()
    assert cfg.link.keepalive_hz == 20 and cfg.link.deadman_s == pytest.approx(0.3)
    assert cfg.mapping.throttle_max <= 64
    bad = tmp_path / "bad.yaml"
    bad.write_text("mapping:\n  throttle_maxx: 30\n", encoding="utf-8")
    with pytest.raises(ValueError):
        RealCarConfig.from_yaml(bad)


# ---------------- live path against a FakeCar ----------------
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
def rig(frames):
    from app.real.fake_car import FakeCar
    from app.real.real_car import RealCar
    fake = FakeCar(frames)
    cfg = RealCarConfig(LinkConfig(car_ip="127.0.0.1", car_cmd_port=fake.cmd_port, local_cmd_port=0,
                                   car_ctl_port=fake.ctl_port, video_port=_free_udp_port(), frame_restart_s=1.5))
    car = RealCar(cfg)
    yield fake, car
    car.stop()
    fake.close()


def _collect(car, seconds):
    out, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        if car.wait_frame(0.2):
            f = car.get_frame()
            if f is not None:
                out.append(f)
    return out


def test_frames_are_the_newest_and_correct(rig):
    from app.real.fake_car import read_marker
    fake, car = rig
    got = _collect(car, 4.0)
    assert len(got) >= 50                                # ~25 fps after the worker starts
    assert all(read_marker(img) == idx % 50 for img, _, idx in got)
    idxs = [i for _, _, i in got]
    assert idxs == sorted(set(idxs))                     # never repeated, never older
    t = time.perf_counter()
    car.get_frame()                                      # non-blocking, also when nothing is new
    assert time.perf_counter() - t < 0.02
    ages = [(time.perf_counter() - fake.sent_at[idx]) for _, _, idx in got[-5:]]
    assert all(math.isfinite(a) for a in ages)


def test_set_control_is_sent_at_once_and_dead_man_neutralises(rig):
    fake, car = rig
    _collect(car, 1.0)
    n0 = len(fake.controls)
    t = time.perf_counter()
    car.set_control(100, 50)
    end = t + 0.2
    while time.perf_counter() < end and not any(c[1] != NEUTRAL for c in fake.controls[n0:]):
        time.sleep(0.001)
    first = next(c for c in fake.controls[n0:] if c[1] != NEUTRAL)
    assert first[0] - t < 0.03                           # not waiting for the 20 Hz tick
    assert first[2] > NEUTRAL
    time.sleep(0.6)                                      # no set_control for > deadman_s (0.3 s)
    assert fake.controls[-1][1:] == (car.map.ch1(50), NEUTRAL)
    assert car.deadman_trips == 1
    car.set_control(50, -80)                             # a negative speed never becomes reverse
    time.sleep(0.05)
    assert fake.controls[-1][2] == NEUTRAL


def test_worker_crash_restarts_and_frames_resume(rig):
    fake, car = rig
    assert len(_collect(car, 1.5)) > 10
    car.src.proc.kill()                                  # native crash stand-in
    time.sleep(0.2)
    got = _collect(car, 4.0)
    assert car.src.restarts >= 1 and len(got) > 10


def test_stop_sends_neutral(rig):
    fake, car = rig
    car.set_control(80, 60)
    time.sleep(0.1)
    car.stop()
    time.sleep(0.1)
    assert fake.controls[-1][1:] == (car.map.ch1(50), NEUTRAL)
    # live run 2026-12-03: stats() after stop() crashed and lost the latency result
    st = car.stats()
    assert st["rc_worker_alive"] is False and st["rc_decoded"] >= 0
    assert car.get_frame() is None and car.wait_frame(0.01) is False


def test_session_kill_reaches_the_car_fast(rig):
    from app.pipeline import Pipeline
    from app.web.session import DriveSession, SessionConfig
    fake, car = rig
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, realtime=False), truth=car.stats).start()
    try:
        assert s.manual()
        end = time.perf_counter() + 3.0
        while time.perf_counter() < end:
            s.joystick(70, 60)
            time.sleep(0.03)
            if fake.controls and fake.controls[-1][2] > NEUTRAL:
                break
        assert fake.controls[-1][2] > NEUTRAL            # manual drive reached the car
        n0 = len(fake.controls)
        t = time.perf_counter()
        ms = s.kill("test")
        assert ms < 50
        end = t + 0.2
        while time.perf_counter() < end and not any(c[2] == NEUTRAL for c in fake.controls[n0:]):
            time.sleep(0.001)
        # a keepalive with the old command may already be in flight at kill time; the first neutral must be fast
        first = next(c for c in fake.controls[n0:] if c[2] == NEUTRAL)
        assert first[0] - t < 0.05
        time.sleep(0.2)
        k = fake.controls.index(first)
        assert all(c[2] == NEUTRAL for c in fake.controls[k:])
        assert s.snapshot()["rc_frames"] > 0
    finally:
        s.close()
    assert np.isfinite(s.status.proc_ms)


# ---------------- sysid helpers ----------------
def test_set_raw_never_reverses(rig):
    fake, car = rig
    car.set_raw(40, -60)
    time.sleep(0.05)
    assert fake.controls[-1][1:] == (NEUTRAL + 40, NEUTRAL)


def test_sysid_steering_suggestion_equalises_sides():
    from app.training.sysid import suggest_steering
    yaw_r = {32: 50.0, 64: 120.0, 96: 128.0, 127: 130.0}            # saturates at 64
    yaw_l = {32: -70.0, 64: -150.0, 96: -160.0, 127: -160.0}        # left stronger
    s = suggest_steering(yaw_r, yaw_l)
    assert s["sat_right"] == 64 and s["sat_left"] == 64
    assert s["steer_right_max"] == 64
    assert 32 < s["steer_left_max"] < 64                             # left needs less command for 120 deg/s
    assert s["asymmetry_left_over_right"] == 1.4


def test_sysid_flags_stalled_steps():
    """Home run 2026-12-03: right 96 / 127 at +28 gave ~10 deg/s (car nearly stopped) -> no radius from them."""
    from app.training.sysid import stalled_steps, suggest_steering
    sweep = {32: 75.4, 64: 124.5, 96: 10.7, 127: 9.5, -32: -62.7, -64: -110.2, -96: -125.0, -127: -124.9}
    assert stalled_steps(sweep) == [96, 127]
    s = suggest_steering({c: sweep[c] for c in (32, 64, 96, 127)}, {c: sweep[-c] for c in (32, 64, 96, 127)})
    assert s["steer_right_max"] == 64 and s["sat_left"] == 96


def test_sysid_onset_ignores_single_keyframe_spikes():
    """Home run 2: a 1-frame spike (~8x the still median) about once a second must not count as motion,
    while a sustained crawl at ~3.5x must; the limit comes from the median, not a p99 that holds the spikes."""
    import numpy as np
    from app.training.sysid import ramp_onsets
    G, T, steps = [], [], []
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 255, (90, 160)).astype(np.float32)
    for v in range(15):                                      # ramp1: thr v for 0.2 s, 5 frames at 25 fps
        steps.append({"label": f"ramp1_{v}", "t": 0.2 * v, "thr": v, "dur": 0.2})
        for j in range(5):
            i = len(G)
            amp = 0.35 if v >= 10 else (0.7 if i % 25 == 3 else 0.09)      # crawl from thr 10; keyframe spikes
            G.append(base + (amp if i % 2 else 0.0))
            T.append(0.2 * v + 0.04 * j + 0.16)                # frames arrive 160 ms after the camera
    on = ramp_onsets(G, np.asarray(T), steps, noise_median=0.09)
    assert on == [10]


# ---------------- S13c-a: stage timing + latest-frame audit ----------------
def test_is_idr_finds_nal5(frames):
    from app.real.capture import is_idr
    assert is_idr(frames[0]) and is_idr(frames[25])          # GOP 25
    assert not any(is_idr(frames[k]) for k in (1, 2, 24, 26))


def test_stale_gate_skips_a_backlog_by_car_timestamp_and_reanchors():
    from app.real.capture import StaleGate
    g = StaleGate(stale_ms=150, reanchor_s=0.5)
    off = 123_456_789                                         # unknown laptop - car clock offset (us)
    ns = lambda t: int(t * 1e9)                               # noqa: E731
    us = lambda t: int(t * 1e6)                               # noqa: E731
    assert all(g.fresh(ns(1 + 0.04 * k + 0.003), us(1 + 0.04 * k) - off) for k in range(25))
    # a 1 s stall: the backlog arrives at t=3.0 with car times 2.0 .. 2.96, then live frames again
    assert not any(g.fresh(ns(3.0), us(2.0 + 0.04 * k) - off) for k in range(21))   # >= 160 ms late
    assert g.fresh(ns(3.0), us(2.96) - off)                  # 37 ms late: shown
    assert g.fresh(ns(3.003), us(3.0) - off)
    # car clock jumps 5 s back (reboot): every frame looks late; after 0.5 s the gate re-anchors
    late = [g.fresh(ns(4 + 0.04 * k), us(4 + 0.04 * k - 5) - off) for k in range(20)]
    assert not late[0] and late.index(True) <= 14 and all(late[late.index(True):])


def test_stage_row_and_idr_flag_come_with_every_frame(rig):
    from app.real.real_car import STAGE_FIELDS, stage_table
    fake, car = rig
    rows, got = [], 0
    end = time.perf_counter() + 3.0
    while time.perf_counter() < end:
        if not car.wait_frame(0.2) or (f := car.get_frame()) is None:
            continue
        _, _, idx = f
        rows.append(car.stage_row(time.perf_counter(), time.perf_counter()))
        assert car.frame_meta["idr"] == (idx % 25 == 0)      # fake: 50 frames, IDR every 25
        got += 1
    assert got > 40 and set(rows[0]) == set(STAGE_FIELDS)
    for r in rows:
        assert all(r[k] >= 0 for k in ("ms_decode", "ms_publish", "ms_wait", "ms_copy", "ms_step", "ms_send"))
        assert r["rx_cts_ms"] < 100                          # fake car stamps with the laptop clock
    tab = stage_table(rows)
    assert tab["idr"]["n"] >= 1 and tab["p"]["n"] > 30
    assert car.stats()["rc_rcvbuf"] >= 256 << 10


def test_stalled_worker_shows_the_newest_frame_after_the_stall(frames):
    """Worker frozen 0.6 s every 1.2 s (socket keeps filling): within 0.5 s after each stall the frame age
    by car timestamp is <= 2 frames (80 ms), and backlog frames are decoded but not shown."""
    from app.real.fake_car import FakeCar
    from app.real.real_car import RealCar, rx_minus_cts_ms
    from app.tools.real_soak import RECOVER_S, stall_recovery
    fake = FakeCar(frames)
    cfg = RealCarConfig(LinkConfig(car_ip="127.0.0.1", car_cmd_port=fake.cmd_port, local_cmd_port=0,
                                   car_ctl_port=fake.ctl_port, video_port=_free_udp_port(), frame_restart_s=3.0))
    car = RealCar(cfg, capture_opts={"stall": (1.2, 0.6)})
    reads = []
    try:
        end = time.perf_counter() + 6.0
        while time.perf_counter() < end:
            if car.wait_frame(0.2) and car.get_frame() is not None:
                m = car.frame_meta
                reads.append((m["t_read"], rx_minus_cts_ms({**m, "t_rx": m["t_read"]})))
        st = car.stats()
    finally:
        car.stop()
        fake.close()
    rec = stall_recovery(reads, 0.3)
    assert st["rc_stalls"] >= 2 and len(rec) >= 2
    assert all(x <= RECOVER_S for x in rec), rec
    assert st["rc_stale"] + st["rc_skipped"] > 0             # the backlog was decoded, not shown
    assert max(age for _, age in reads[5:]) < 200


def test_session_writes_stage_columns_and_caps_stream_frames(rig, tmp_path):
    import csv
    from app.pipeline import Pipeline
    from app.web.session import DriveSession, SessionConfig, _Out
    fake, car = rig
    s = DriveSession(car, Pipeline(), SessionConfig(require_client=False, realtime=False, races_dir=tmp_path))
    for _ in range(6):                                       # output thread not started: the queue fills
        s._enqueue(_Out(np.zeros((16, 16, 3), np.uint8), 0, 0, 50, 0, "idle", None, None, 0, 0))
    assert s._out_q.qsize() == s.cfg.stream_q_max and s.status.stream_drops == 2
    while not s._out_q.empty():
        s._out_q.get_nowait()
    s.start()
    try:
        assert s.manual()
        s.start_recording()
        end = time.perf_counter() + 1.5
        while time.perf_counter() < end:
            s.joystick(50, 0)
            time.sleep(0.03)
        s.stop_recording()
        time.sleep(0.5)
    finally:
        s.close()
    dbg = next(tmp_path.glob("web_manual_*/debug.csv"))
    rows = list(csv.DictReader(dbg.open(encoding="utf-8")))
    assert len(rows) > 10 and "ms_decode" in rows[0] and "ms_rx_to_send" in rows[0]
    assert all(r["ms_decode"] != "" and float(r["ms_rx_to_send"]) >= 0 for r in rows)
