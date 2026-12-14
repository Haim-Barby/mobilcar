"""car_calibration/calibrate_car.py analysis (no car, no stream): a known delay is found again,
tape + camera circles give wheel angles, and the config values come out right."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "car_calibration"))
import calibrate_car as cc  # noqa: E402
from mobilcar.config import load_config  # noqa: E402


def _samples(delay, ramp, fps=25.0, t_cmd=2.0, amp=200.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(np.arange(0, 5, 1 / fps) + rng.normal(0, 0.01, int(5 * fps)))
    mid = (t[1:] + t[:-1]) / 2
    dx = np.zeros_like(t)
    dx[1:] = amp * np.clip((mid - t_cmd - delay) / ramp, 0, 1) / fps + rng.normal(0, 0.3, len(mid))
    return np.column_stack([t, np.zeros_like(t), dx, np.full_like(t, 0.5)])


def test_step_timing_finds_known_delay():
    for seed in range(5):
        tm, rate, _ = cc.yaw_rate(_samples(0.30, 0.20, seed=seed), 25.0)
        r = cc.step_timing(tm, rate, 2.0, 1.4)
        assert abs(r["onset"] - 0.30) < 0.04
        assert abs(r["t50"] - 0.40) < 0.03


def test_step_timing_no_turn_is_none():
    tm, rate, _ = cc.yaw_rate(_samples(0.30, 0.20, amp=0.0), 25.0)
    assert cc.step_timing(tm, rate, 2.0, 1.4) is None


def test_circle_points_tape_and_camera():
    rows = [[0x20, -300.0, 26.0], [0x40, -150.0, None], [0xC0, 320.0, 27.0]]
    pts = {p["byte"]: p for p in cc.circle_points(rows, 4.4, 0x75)}
    assert abs(pts[0x20]["deg"] - (-np.degrees(np.arctan(4.4 / 13.0)))) < 1e-6
    assert pts[0x40]["deg"] < 0 and abs(pts[0x40]["diameter_cm"] - 52.0) < 0.5   # half the yaw rate = 2x diameter
    assert pts[0xC0]["deg"] > 0


def test_config_values_curve_passes_straight_byte():
    pts = cc.circle_points([[0x20, -300.0, 26.0], [0xC0, 320.0, 27.0]], 4.4, 0x75)
    rep = {"_raw": {"center": {"straight_byte": 0x75}, "delay": {"latency_s_for_config": 0.412},
                    "circle": {"points": pts}}}
    base = load_config(Path(__file__).resolve().parents[1] / "config" / "real_car_slow_v11.json")
    out = cc.config_values(rep, base)
    assert out["car"]["steering_center_byte"] == 0x75
    assert out["controller"]["latency_s"] == 0.41
    curve = out["controller"]["steer_curve"]
    w_straight = 100.0 * (0x75 - base.car.steering_min_byte) / (base.car.steering_max_byte - base.car.steering_min_byte)
    assert abs(np.interp(w_straight, [p[0] for p in curve], [p[1] for p in curve])) < 0.1
    assert curve[0][0] == 0.0 and curve[-1][0] == 100.0
