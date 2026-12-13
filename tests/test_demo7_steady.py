"""Demo 7 STEADY (2026-12-14): contra gate + adaptive board white balance (src/mobilcar/demo17.py)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar.asg_engine import BoardBalance  # noqa: E402
from mobilcar.demo17 import AdaptiveBalance, ContraGate, MirrorGuardConfig, load_demo17  # noqa: E402

DT = 0.033


def _gate(**kw):
    base = dict(gate_hold_s=0.2, gate_ef=1.2, gate_n=3, gate_count_s=0.4, gate_run_max_s=2.5, gate_window_s=0.8, cs_d=25.0)
    base.update(kw)
    return ContraGate(MirrorGuardConfig(**base))


def _hold(g, t, secs, sent=100.0):
    for _ in range(round(secs / DT)):
        g.apply(sent, t, "hold", False, 2.9, sent)
        t = round(t + DT, 3)
    return t


def test_one_false_frame_after_a_right_blind_turn_keeps_turning_right():
    """Run 22:48 11.90 s: a right HOLD, then 2 frames of the far border at e_far -2.2 / -2.5."""
    g = _gate()
    t = _hold(g, 0.0, 0.3)
    assert g.apply(0.0, t, "pass", True, -2.19, 100.0) == (100.0, "hold", False, 2.9)
    assert g.apply(0.0, t + DT, "pass", True, -2.55, 100.0) == (100.0, "hold", False, 2.9)
    assert g.active and g.fired == 1


def test_a_real_line_on_the_other_side_is_believed_after_three_frames():
    g = _gate()
    t = _hold(g, 0.0, 0.5)
    for k, ef in enumerate((-1.8, -1.7, -1.6)):
        w, mode, tracked, _ = g.apply(10.0, t + k * DT, "pass", True, ef, 100.0)
    assert (w, mode, tracked) == (10.0, "pass", True)
    assert not g.active


def test_contra_frames_with_hold_frames_between_them_still_count():
    """Sim x_home_rev s0: the real line came back as 2 + 2 frames with HOLD frames between them."""
    g = _gate()
    t = _hold(g, 0.0, 0.5)
    assert g.apply(0.0, t, "pass", True, -4.0, 100.0)[1] == "hold"
    assert g.apply(0.0, t + DT, "pass", True, -4.4, 100.0)[1] == "hold"
    t = _hold(g, t + 2 * DT, 0.1)
    assert g.apply(0.0, t, "pass", True, -7.0, 100.0)[1] == "pass"


def test_after_a_very_long_lock_the_other_side_is_believed_at_once():
    """Sim x_home_rev s7: 3.6 s at full right (over-rotated), one frame of the real line on the left."""
    g = _gate()
    t = _hold(g, 0.0, 3.0)
    assert g.apply(0.0, t, "pass", True, -5.1, 100.0)[1] == "pass"


def test_a_short_turn_does_not_arm_the_gate():
    """A short glitch (< 0.2 s at a lock): leave a following contra line alone."""
    g = _gate()
    g.apply(50.0, 0.0, "pass", True, 0.1, 50.0)
    t = _hold(g, 0.033, 0.1)
    assert g.apply(20.0, t, "pass", True, -2.5, 100.0) == (20.0, "pass", True, -2.5)


def test_a_tracked_lock_before_a_short_hold_arms_the_gate():
    """Run 22:48 28 s: full right tracked for 0.6 s, HOLD 0.17 s, then the far border at e_far -3.9."""
    g = _gate()
    t = 0.0
    for _ in range(18):
        g.apply(100.0, t, "pass", True, 1.7, 100.0)
        t = round(t + DT, 3)
    t = _hold(g, t, 0.17)
    assert g.apply(0.0, t, "pass", True, -3.93, 100.0)[1] == "hold"


def test_the_line_on_the_turn_side_disarms_the_gate():
    g = _gate()
    t = _hold(g, 0.0, 0.5)
    assert g.apply(80.0, t, "pass", True, 0.4, 100.0)[1] == "pass"
    assert g.apply(10.0, t + DT, "pass", True, -2.0, 100.0)[1] == "pass"     # gate no longer armed


def test_the_gate_expires_after_its_window():
    g = _gate()
    t = _hold(g, 0.0, 0.5)
    assert g.apply(10.0, t + 1.0, "pass", True, -2.0, 100.0)[1] == "pass"


def test_a_hold_near_straight_does_not_arm():
    g = _gate()
    t = _hold(g, 0.0, 0.5, sent=60.0)
    assert g.apply(10.0, t, "pass", True, -2.0, 60.0)[1] == "pass"


def test_left_side_mirror():
    g = _gate()
    t = _hold(g, 0.0, 0.4, sent=0.0)
    assert g.apply(100.0, t, "pass", True, 3.0, 0.0) == (0.0, "hold", False, -2.9)


def _frame(bgr, h=360, w=640):
    return np.full((h, w, 3), bgr, np.uint8)


def test_adaptive_balance_follows_a_board_colour_drift():
    cfg = MirrorGuardConfig(wb_rate=0.1)
    b = AdaptiveBalance(BoardBalance(8), cfg)
    for _ in range(8):
        b.update(_frame((180, 120, 220)))          # pink board at the start
    g0 = b.gains.copy()
    for _ in range(60):
        b.update(_frame((170, 100, 220)))          # later: less green light on the same board
    out = np.array((170, 100, 220)) * b.gains
    assert out.max() / out.min() < 1.1             # neutral again
    assert not np.allclose(g0, b.gains)


def test_adaptive_balance_ignores_the_floor():
    cfg = MirrorGuardConfig(wb_rate=0.1)
    b = AdaptiveBalance(BoardBalance(8), cfg)
    for _ in range(8):
        b.update(_frame((180, 120, 220)))
    g0 = b.gains.copy()
    for _ in range(60):
        b.update(_frame((90, 110, 120)))           # grey-brown floor: far from neutral with the board's gains
    assert np.allclose(g0, b.gains)


def test_demo7_config_is_demo2_plus_gate_and_wb_keys_only():
    base = json.loads((ROOT / "config/universal_pink_curveside.json").read_text())
    new = json.loads((ROOT / "config/universal_pink_steady.json").read_text())
    added = set(new["_demo17"]["mirror_guard"]) - set(base["_demo17"]["mirror_guard"])
    assert added == {"gate_hold_s", "gate_ef", "gate_n", "gate_count_s", "gate_run_max_s", "gate_window_s",
                     "wb_rate", "wb_ratio_max", "wb_v_lo", "wb_v_hi"}
    for k, v in base["_demo17"]["mirror_guard"].items():
        assert new["_demo17"]["mirror_guard"][k] == v
    for k in base:
        if not k.startswith("_"):
            assert new[k] == base[k], k
    mg = load_demo17(ROOT / "config/universal_pink_steady.json")
    assert mg.gate_hold_s > 0 and mg.wb_rate > 0 and mg.cs_s > 0 and mg.tb_left == 0 and mg.tb_right == 0
