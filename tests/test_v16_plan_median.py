"""v0.16 (run 23:01): the far reading flickered +36/-9/+25/-9 deg frame to frame and armed the
corner hold the wrong way; the controller now uses the median of the last 5 plans."""

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import Controller, Plan


def make(n: int) -> Controller:
    cfg = load_config("config/real_car_slow.json")
    cfg.controller.plan_median_frames = n
    return Controller(cfg.controller, 320, 720)


def run(ctl, degs):
    return [ctl._median_plan(Plan(curve_deg=d, severity=min(abs(d) / 28.0, 1.0), curve_dist_frac=0.3)).curve_deg
            for d in degs]


def test_demo4_has_it_off_since_run_2320_default_off():
    # run 23:20: the median shrank the corner hold's target (52 vs 55 deg), the hold ended early
    assert load_config("config/real_car_slow.json").controller.plan_median_frames == 0
    assert ControllerConfig().plan_median_frames == 0


def test_single_frame_flips_are_dropped():
    # run 23:01, 68.27-68.79 s: the raw far reading
    raw = [36.5, -9.4, 25.2, 26.6, -9.2, 10.7, -10.9, -12.5, -12.8, -12.8, -12.6, -11.8, -48.8, 14.2, -47.2]
    out = run(make(5), raw)[4:]                  # once 5 frames are in the history
    flips = sum(1 for a, b in zip(out, out[1:]) if a * b < 0 and min(abs(a), abs(b)) >= 9)
    raw_flips = sum(1 for a, b in zip(raw, raw[1:]) if a * b < 0 and min(abs(a), abs(b)) >= 9)
    assert flips <= 1 < raw_flips
    assert all(v < 0 for v in out[-6:])          # settles on the left curve


def test_a_real_turn_comes_through_within_two_frames():
    out = run(make(5), [0.0] * 6 + [-90.0] * 6)
    assert out[5] == 0.0 and out[8] == -90.0


def test_returns_a_whole_plan_of_one_frame():
    ctl = make(5)
    plans = [Plan(curve_deg=d, curve_dist_frac=f) for d, f in [(10, 0.1), (-50, 0.2), (30, 0.3), (40, 0.4), (-5, 0.5)]]
    for p in plans:
        got = ctl._median_plan(p)
    assert (got.curve_deg, got.curve_dist_frac) == (10, 0.1)
