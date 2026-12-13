"""v0.15 S-exit slow (demo4, run 22:48): pulse the throttle from the end of a long right
hold (the dip) until the left U after it is over."""

import csv
from pathlib import Path

import pytest

from mobilcar.config import load_config
from mobilcar.controller import AVOID_NONE, Command, Controller, TRACKING

RUN = Path(__file__).resolve().parents[1] / "outputs" / "run_20261208_224849"


def make(**kw) -> Controller:
    cfg = load_config("config/real_car_slow.json")
    kw = {"s_exit_slow": True, **kw}             # demo4 has it off again since run 23:20
    for k, v in kw.items():
        assert hasattr(cfg.controller, k), k
        setattr(cfg.controller, k, v)
    return Controller(cfg.controller, 320, 720)


def drive(ctl: Controller, profile, fps=25.0):
    """profile: list of (seconds, wheel). Returns [(t, speed out, pulsing)]."""
    out, t = [], 0.0
    for dur, wheel in profile:
        for _ in range(int(round(dur * fps))):
            cmd = ctl._s_exit_slow(Command(wheel, 50.0, TRACKING, avoid_state=AVOID_NONE), t)
            out.append((t, cmd.speed, ctl.s_exit_pulsing))
            t += 1.0 / fps
    return out


def test_demo4_config_has_it_off_since_run_2320():
    c = load_config("config/real_car_slow.json").controller
    assert not c.s_exit_slow and c.s_exit_from_dir == 1


def test_pulses_after_right_hold_through_the_left_u():
    out = drive(make(), [(2.0, 50), (3.0, 100), (1.0, 60), (3.0, 0), (2.0, 50)])
    pulsing = [x for x in out if x[2]]
    assert pulsing, "no pulses"
    assert pulsing[0][0] == pytest.approx(5.0, abs=0.05)      # as soon as the right hold ends
    assert pulsing[-1][0] == pytest.approx(9.5, abs=0.1)      # left U over + tail 0.5 s
    zeros = sum(1 for x in pulsing if x[1] == 0.0)
    assert 0.35 < zeros / len(pulsing) < 0.65                 # duty 0.5
    assert all(x[1] == 50.0 for x in out if not x[2])


def test_no_pulses_after_left_hold():
    out = drive(make(), [(1.0, 50), (4.0, 0), (1.0, 50), (1.0, 100), (2.0, 50)])
    assert not any(x[2] for x in out)


def test_short_right_turn_does_not_arm():
    out = drive(make(), [(1.0, 50), (0.8, 100), (1.0, 50), (3.0, 0)])
    assert not any(x[2] for x in out)


def test_no_left_turn_follows_stops_after_window():
    out = drive(make(), [(1.0, 50), (3.0, 100), (5.0, 50)])
    pulsing = [x[0] for x in out if x[2]]
    assert pulsing and pulsing[-1] - pulsing[0] == pytest.approx(2.0, abs=0.1)


def test_off_by_default():
    ctl = make(s_exit_slow=False)
    assert not ctl.cfg.s_exit_slow
    from mobilcar.config import ControllerConfig
    assert ControllerConfig().s_exit_slow is False


@pytest.mark.skipif(not (RUN / "commands.csv").exists(), reason="run 22:48 not on disk")
def test_replay_run_2248_fires_only_at_the_dip_exit():
    ctl = make()
    rows = list(csv.DictReader(open(RUN / "commands.csv")))
    t0 = float(rows[0]["time"])
    starts, prev = [], False
    for r in rows:
        t = float(r["time"]) - t0
        ctl._s_exit_slow(Command(float(r["wheel"]), float(r["speed"]), TRACKING), t)
        if ctl.s_exit_pulsing and not prev:
            starts.append(t)
        prev = ctl.s_exit_pulsing
    # the two laps leave the dip at ~18.9 s and ~60.4 s (phone IMG_7939: off the board at 24 / 64 s)
    big = [s for s in starts if any(abs(s - x) < 0.3 for x in (18.9, 60.4))]
    assert len(big) == 2
    assert all(any(abs(s - x) < 6.5 for x in (18.9, 60.4)) for s in starts)
