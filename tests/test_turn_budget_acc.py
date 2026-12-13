"""Demo 6 (2026-12-13, after run 22:23): whole-turn budget, both sides (src/mobilcar/demo17.py TurnBudget, tb_acc)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar.demo17 import MirrorGuardConfig, TurnBudget, load_demo17  # noqa: E402


def _cfg(**kw):
    base = dict(tb_acc=True, tb_left=3.0, tb_right=3.4, tb_net_left=0.0)
    base.update(kw)
    return MirrorGuardConfig(**base)


def _drive(tb, t, secs, wheel, speed=20.0, dt=0.04):
    for _ in range(round(secs / dt)):
        tb.note(t, wheel, speed)
        t = round(t + dt, 3)
    return t


def test_one_frame_the_other_way_does_not_reset_the_turn():
    """Run 22:23 19.5 s: left U split by one tracked frame steering right -> still one turn."""
    tb = TurnBudget(_cfg())
    t = _drive(tb, 0.0, 1.6, 0.0)          # first half of the U
    t = _drive(tb, t, 0.12, 84.0)          # one short steer right (< tb_gap)
    t = _drive(tb, t, 1.5, 0.0)            # second half, blind
    assert tb.turn(t, -1) >= 3.0
    assert tb.apply(0.0, t, "hold") == (100.0, True)


def test_checked_on_every_hold_frame_not_only_the_first():
    tb = TurnBudget(_cfg())
    t = _drive(tb, 0.0, 2.0, 0.0)
    assert tb.apply(0.0, t, "hold") == (0.0, False)     # 2.0 < 3.0: the U itself is left alone
    t = _drive(tb, t, 1.2, 0.0)                         # the HOLD keeps full left
    assert tb.apply(0.0, t, "hold") == (100.0, True)    # now over budget, mid-HOLD
    assert tb.apply(0.0, t + 2.1, "hold") == (0.0, False)   # at most tb_max_s
    assert tb.apply(30.0, t + 2.2, "pass") == (30.0, False)


def test_right_side_spin_is_cut():
    """Run 22:23 29-33.5 s: 4.5 s at full right after the top-right U = 360 spin."""
    tb = TurnBudget(_cfg())
    t = _drive(tb, 0.0, 3.0, 100.0)
    assert tb.apply(100.0, t, "hold") == (100.0, False)  # a normal right U (<= 2.9)
    t = _drive(tb, t, 0.5, 100.0)
    assert tb.apply(100.0, t, "hold") == (0.0, True)


def test_a_real_turn_the_other_way_ends_the_turn():
    tb = TurnBudget(_cfg())
    t = _drive(tb, 0.0, 2.5, 0.0)          # left
    t = _drive(tb, t, 0.6, 100.0)          # right for >= tb_gap: new turn
    t = _drive(tb, t, 1.0, 0.0)
    assert tb.turn(t, -1) < 1.1
    assert tb.apply(0.0, t, "hold") == (0.0, False)


def test_straight_frames_add_nothing_and_stopped_frames_do_not_count():
    tb = TurnBudget(_cfg())
    t = _drive(tb, 0.0, 1.0, 0.0)
    t = _drive(tb, t, 1.0, 45.0)           # near straight: neither adds nor ends
    t = _drive(tb, t, 1.0, 0.0, speed=0.0) # stopped
    assert abs(tb.turn(t, -1) - 1.0) < 0.05


def test_demo5_first_frame_rule_kept_in_demo6():
    tb = TurnBudget(_cfg(tb_net_left=1.75, tb_s=2.5))
    t = _drive(tb, 0.0, 2.0, 0.0)          # 2.0 < 3.0 but net left 2.0 >= 1.75 on the FIRST HOLD frame
    assert tb.apply(0.0, t, "hold") == (100.0, True)
    late = TurnBudget(_cfg(tb_net_left=1.75, tb_s=2.5))
    t = _drive(late, 0.0, 1.0, 0.0)
    assert late.apply(0.0, t, "hold") == (0.0, False)
    t = _drive(late, t, 1.0, 0.0)
    assert late.apply(0.0, t, "hold") == (0.0, False)   # the net rule is first-frame only


def test_demo6_config_is_demo5_plus_turn_budget_keys_only():
    d5 = json.loads((ROOT / "config" / "universal_pink_leftbudget.json").read_text())
    d6 = json.loads((ROOT / "config" / "universal_pink_turnbudget.json").read_text())
    for d in (d5, d6):
        d.pop("_comment", None)
    m5, m6 = d5["_demo17"]["mirror_guard"], d6["_demo17"]["mirror_guard"]
    for k in ("tb_acc", "tb_left", "tb_right", "tb_net_left", "tb_d", "tb_gap", "tb_w"):
        m5.pop(k, None)
        m6.pop(k)
    assert d5 == d6
    c = load_demo17(ROOT / "config" / "universal_pink_turnbudget.json")
    assert (c.tb_acc, c.tb_left, c.tb_right, c.tb_net_left) == (True, 3.0, 3.4, 1.75)
    assert load_demo17(ROOT / "config" / "universal_pink_leftbudget.json").tb_acc is False
