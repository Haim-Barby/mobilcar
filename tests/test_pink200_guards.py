"""Demo 200 guards (tools/pink200/guards.py): freeze stop, spin stop by the visual gyro, edge stop off by default."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from tools.pink200.guards import Guard200, Guard200Config, VisualGyro  # noqa: E402

FRAME = np.zeros((360, 640, 3), np.uint8)


def guard(yaw_per_frame=0.0, **kw):
    g = Guard200(Guard200Config(**kw))
    g.gyro.update = lambda frame: yaw_per_frame
    return g


def until(g, t0, t1, wheel, speed, state, board=1.0):
    """Frames every 0.04 s from t0 to t1 (no gap); returns the last result and its time."""
    t, out = t0, None
    while t <= t1 + 1e-9:
        out = g.apply(FRAME, t, wheel, speed, state, board)
        t += 0.04
    return out


def test_freeze_stops_for_settle_time():
    g = guard()
    assert g.apply(FRAME, 1.00, 60, 20, "TRACKING", 1.0) == (60, 20, "")
    assert g.apply(FRAME, 3.00, 60, 20, "TRACKING", 1.0) == (50.0, 0.0, "freeze")   # 2 s gap (run 20:21)
    assert until(g, 3.04, 3.44, 60, 20, "TRACKING")[2] == "freeze"
    assert until(g, 3.48, 3.56, 60, 20, "TRACKING") == (60, 20, "")


def test_spin_cap_at_210_deg_then_look_and_go_on():
    g = guard(yaw_per_frame=-5.0)               # full LEFT, turning left 5 deg per frame
    t, tag = 0.0, ""
    for i in range(60):
        t = i * 0.04
        _, s, tag = g.apply(FRAME, t, 0.0, 20, "HOLD", 1.0)
        if tag:
            break
    assert tag == "spin" and s == 0.0 and 41 <= i <= 43          # 42 frames x 5 = 210 deg
    assert until(g, t + 0.04, t + 0.2, 0.0, 20, "HOLD")[2] == "spin"      # look >= 0.3 s
    assert until(g, t + 0.24, t + 0.5, 0.0, 20, "HOLD")[2] == "spin"      # not tracked: still looking
    g.apply(FRAME, t + 0.54, 30.0, 20, "TRACKING", 1.0)
    assert g.apply(FRAME, t + 0.58, 30.0, 20, "TRACKING", 1.0) == (30.0, 20, "")   # 2 tracked frames: go


def test_spin_look_ends_after_max_even_blind():
    g = guard(yaw_per_frame=5.0)
    t = 0.0
    for i in range(50):
        t = i * 0.04
        if g.apply(FRAME, t, 100.0, 20, "HOLD", 1.0)[2] == "spin":
            break
    assert until(g, t + 0.04, t + 0.92, 100.0, 20, "HOLD")[2] == "spin"
    assert until(g, t + 0.96, t + 1.04, 100.0, 20, "HOLD")[2] == ""       # counter reset, drives on


def test_a_u_turn_is_not_a_spin():
    g = guard(yaw_per_frame=5.0)
    tags = [g.apply(FRAME, i * 0.04, 100.0, 20, "HOLD", 1.0)[2] for i in range(38)]   # 190 deg
    assert not any(tags)


def test_lock_blips_keep_the_run_and_a_real_release_resets_it():
    g = guard(yaw_per_frame=5.0)
    for i in range(30):
        g.apply(FRAME, i * 0.04, 100.0, 20, "HOLD", 1.0)
    g.apply(FRAME, 1.20, 60.0, 20, "TRACKING", 1.0)        # one-frame blip
    g.apply(FRAME, 1.24, 100.0, 20, "HOLD", 1.0)
    assert g.last_rot > 150
    for k in range(8):                                     # 0.3 s off the lock
        g.apply(FRAME, 1.28 + k * 0.04, 50.0, 20, "TRACKING", 1.0)
    g.apply(FRAME, 1.62, 100.0, 20, "HOLD", 1.0)
    assert g.last_rot < 10


def test_edge_stop_off_by_default_and_on_when_asked():
    off = guard()
    assert all(off.apply(FRAME, i * 0.04, 100.0, 20, "HOLD", 0.1)[2] == "" for i in range(5))
    on = guard(edge_stop=True)
    tags = [on.apply(FRAME, i * 0.04, 100.0, 20, "HOLD", 0.1)[2] for i in range(5)]
    assert "edge" in tags


def test_visual_gyro_sign_and_size():
    rng = np.random.default_rng(0)
    room = (rng.random((180, 900)) * 255).astype(np.uint8)
    room = np.dstack([room] * 3)
    g = VisualGyro()
    a = np.zeros((360, 640, 3), np.uint8)
    a[:180] = room[:, 100:740]
    b = np.zeros((360, 640, 3), np.uint8)
    b[:180] = room[:, 120:760]                   # scene moved 20 px left = car turned right
    g.update(a)
    yaw = g.update(b)
    assert yaw > 0 and abs(yaw - np.degrees(np.arctan(20 / 4 / 73.0))) < 1.0
