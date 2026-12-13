"""v2.0 ff_steer (demo9, run 23:20): pursuit of the line in ground metres from where the car is now,
never steering to the outside of a coming turn; speed only goes up on a straight seen ahead, and the
throttle pulses while a sharp turn is within reach."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import Controller
from types import SimpleNamespace

from mobilcar.lane_detector import CENTER

W, H = 320, 720
RUN = Path(__file__).resolve().parents[1] / "outputs" / "run_20261208_232042"


def make(**kw) -> Controller:
    c = load_config("config/archive/real_car_ff.json").controller
    c.ff_ground_fwd, c.ff_ground_left = [], []          # linear bird <-> ground, easy to draw lines in
    c.latency_s = 0.0
    for k, v in kw.items():
        assert hasattr(c, k), k
        setattr(c, k, v)
    return Controller(c, W, H)


def to_bird(ctl, fr):
    c = ctl.cfg
    fr = np.asarray(fr, float)
    return np.column_stack([W / 2.0 + fr[:, 1] * c.ff_px_per_m_side,
                            H - (fr[:, 0] - c.ff_bottom_ahead_m) * c.ff_px_per_m_fwd])


def line(offset_r=0.0, turn_at=None, radius=0.10, sign=-1, length=0.45):
    """Ground points (f, r): straight ahead at lateral offset_r, then (turn_at) an arc of `radius`
    to the left (sign -1) or right (+1)."""
    pts, f, r, h = [], 0.05, offset_r, 0.0
    ds = 0.005
    s = 0.0
    while s < length:
        pts.append((f, r))
        if turn_at is not None and s >= turn_at:
            h += sign * ds / radius
        f += ds * math.cos(h)
        r += ds * math.sin(h)
        s += ds
    return pts


def lin(ctl, fr):
    w, _ = ctl._ff_steer(to_bird(ctl, fr), 0.0, 0.0, 0.0)
    return w


def test_demo9_config_and_demo4_unchanged():
    c = load_config("config/archive/real_car_ff.json").controller
    assert c.ff_steer and c.ff_speed and not c.corner_hold and not c.s_exit_slow
    assert c.plan_median_frames == 0 and c.ff_ground_fwd and c.ff_ground_left
    d4 = load_config("config/real_car_slow.json").controller
    assert not d4.ff_steer and d4.corner_hold
    assert ControllerConfig().ff_steer is False


def test_on_the_line_straight_is_straight():
    assert lin(make(), line()) == pytest.approx(50.0, abs=1.0)


def test_offset_gives_a_gentle_correction_not_a_lock():
    # line 4 cm to the right: steer right, but far from the lock (old pursuit: full lock)
    w = lin(make(), line(offset_r=0.04))
    assert 55.0 < w < 75.0
    w = lin(make(), line(offset_r=-0.04))
    assert 25.0 < w < 45.0


def test_never_steers_to_the_outside_of_a_coming_turn():
    # left turn 12 cm ahead, the car 3 cm left of the line (its inside): pursuit alone says right
    ctl = make()
    w = lin(ctl, line(offset_r=0.03, turn_at=0.12, sign=-1))
    assert w <= 50.0
    ctl = make()
    w = lin(ctl, line(offset_r=-0.03, turn_at=0.12, sign=+1))
    assert w >= 50.0


def test_leaving_the_lane_on_the_inside_still_pulls_back():
    ctl = make()
    w = lin(ctl, line(offset_r=0.06, turn_at=0.12, sign=-1))
    assert w > 50.0


def test_turns_in_before_a_tight_turn_and_locks_in_it():
    ctl = make()
    before = lin(ctl, line(turn_at=0.10, radius=0.09, sign=-1))
    assert before < 45.0                                  # already turning in, 10 cm before
    inside = lin(make(), line(turn_at=0.0, radius=0.09, sign=-1))
    assert inside <= 5.0                                  # tighter than the lock: full lock


def _speeds(ctl, fr, seconds, fps=25.0, wheel=50.0):
    det = SimpleNamespace(source=CENTER)
    out, t = [], 0.0
    for _ in range(int(seconds * fps)):
        ctl._ff_steer(to_bird(ctl, fr), 0.04, t, t)
        nominal, send = ctl._ff_speed(t, 1.0 / fps, wheel, det)
        ctl.last_speed = nominal
        out.append((t, nominal, send))
        t += 1.0 / fps
    return out


def test_speeds_up_only_on_a_seen_straight():
    c = make().cfg
    out = _speeds(make(), line(length=0.40), 2.0)
    assert out[-1][1] == pytest.approx(c.speed_straight_max)
    assert all(n <= c.speed_curve_min + 1e-6 for t, n, _ in out if t < c.ff_straight_confirm_s - 0.01)
    out = _speeds(make(), line(turn_at=0.30, radius=0.30, sign=-1, length=0.45), 2.0)
    assert max(n for _, n, _ in out) <= c.speed_curve_min + 1e-6          # a bend in view: no speed-up


def test_pulses_while_a_sharp_turn_is_within_reach():
    out = _speeds(make(), line(turn_at=0.06, radius=0.09, sign=-1), 2.0)
    zeros = [s for _, _, s in out[5:] if s == 0.0]
    assert 0.3 < len(zeros) / len(out[5:]) < 0.7
    assert all(n > 0.0 for _, n, _ in out)                 # the pace itself is not zeroed


@pytest.mark.skipif(not (RUN / "original.mp4").exists(), reason="run 23:20 not on disk")
def test_run_2320_turns_the_right_way_where_it_left_the_board():
    """Teacher-forced replay: (B) the bottom-left corner, where pure pursuit sent 100 % right with
    a left corner ahead; (D) the left U after the dip, where it stayed at 16-31 %."""
    import cv2
    from mobilcar.pipeline import Cropped, LanePipeline
    cfg = load_config("config/archive/real_car_ff.json")
    pipe = LanePipeline(cfg)
    ctl = pipe.controller
    rows = list(csv.DictReader(open(RUN / "commands.csv")))
    cap = cv2.VideoCapture(str(RUN / "original.mp4"))
    raw = {}
    for i, r in enumerate(rows):
        ok, f = cap.read()
        if not ok or float(r["time"]) > 18.5:
            break
        if int(r["processed"]) == 0 and i > 0:
            continue
        t = float(r["time"])
        ctl.ff_info = {}
        pipe.step(Cropped(f, pipe.y0), t)
        if ctl.ff_info:
            k = ctl.ff_info["k"]
            raw[t] = 50.0 + 50.0 * math.degrees(math.atan(cfg.controller.ff_wheelbase_m * k)) / ctl._ff_lock_deg(k)
        if ctl.cmd_hist:
            ctl.cmd_hist[-1] = (ctl.cmd_hist[-1][0], float(r["wheel"]), float(r["speed"]))
        ctl.last_wheel = float(r["wheel"])
    b = [w for t, w in raw.items() if 6.5 <= t <= 6.95]
    assert b and max(b) <= 53.0                            # ~straight (linear 50); recorded 75-100 (right)
    d = [w for t, w in raw.items() if 17.8 <= t <= 18.4]
    assert d and max(d) < 35.0                             # linear wheel; recorded 14-52 (real)
