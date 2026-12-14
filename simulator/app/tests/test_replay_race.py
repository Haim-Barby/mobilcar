"""S14t: replay_race starts where the live pipeline started and reads the live hold from debug.csv."""
from app.tools.replay_race import live_mode, race_start


def test_race_start_skips_manual_rows():
    rows = {0: {"tier": ""}, 1: {"tier": ""}, 2: {"tier": "0"}, 3: {"tier": "3"}}
    assert race_start(rows) == 2
    assert race_start({0: {"tier": "0"}}) == 0
    assert race_start({0: {"tier": ""}}) == 0


def test_live_mode_hold_only_for_the_constant_hold_state():
    assert live_mode({"tier": "3", "confidence": "0.200", "lateral_err": "-1.5000"}) == "hold"
    assert live_mode({"tier": "3", "confidence": "0.200", "lateral_err": "1.5"}) == "hold"
    assert live_mode({"tier": "3", "confidence": "0.640", "lateral_err": "0.31"}) == "other"   # filter's own hold
    assert live_mode({"tier": "0", "confidence": "0.900", "lateral_err": "0.1"}) == "other"
    assert live_mode({"tier": "", "confidence": "", "lateral_err": ""}) == "other"
