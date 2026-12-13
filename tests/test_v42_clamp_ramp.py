"""v4.2 continuous turn clamp (CurveAdapter.clamp_ramp): engages at once, lets go over clamp_release_s,
fades out above clamp_e_max instead of a hard gate; the binary clamp is unchanged when clamp_ramp is off."""
from mobilcar.asg_engine import CurveAdapter
from mobilcar.curve_lane import CurveLaneConfig, CurveResult


def adapter(**kw) -> CurveAdapter:
    a = CurveAdapter.__new__(CurveAdapter)        # no ASG4 pipeline needed for the clamp
    a.cfg = CurveLaneConfig(enabled=True, clamp_ramp=True, **kw)
    a._g, a._g_side, a._g_t, a._far_prev = 0.0, 0, None, None
    return a


def cue(turn=0, path_deg=0.0) -> CurveResult:
    return CurveResult(turn=turn, path_turn_deg=path_deg)


def test_engages_at_once():
    a = adapter()
    assert a.clamp(100.0, 0.0, cue(-1), 0.0) == 55.0     # left cue: no right burst, from the first frame
    assert a.clamp(0.0, 0.0, cue(-1), 0.04) == 0.0       # toward the turn is never limited


def test_release_is_gradual():
    a = adapter(clamp_release_s=0.3)
    a.clamp(100.0, 0.0, cue(-1), 0.0)
    lims = [a.clamp(100.0, 0.0, cue(0), 0.04 * k) for k in range(1, 10)]
    assert lims[0] > 55.0 and lims[0] < 70.0             # one frame later: a small step, not 55 -> 100
    assert all(b >= x for x, b in zip(lims, lims[1:]))   # monotone
    assert lims[-1] == 100.0                             # free after ~0.3 s


def test_partial_from_chain_bend():
    a = adapter(clamp_deg0=40.0, turn_deg=60.0)
    w = a.clamp(100.0, 0.0, cue(0, path_deg=-50.0), 0.0)  # halfway between 40 and 60 deg
    assert abs(w - (50.0 + 5.0 + 0.5 * 45.0)) < 1e-6


def test_inside_fade_band():
    a = adapter(clamp_e_max=0.5, clamp_e_band=0.15)
    assert a.clamp(100.0, 0.45, cue(-1), 0.0) == 55.0    # below e_max: full strength (as the binary clamp)
    a = adapter(clamp_e_max=0.5, clamp_e_band=0.15)
    assert 55.0 < a.clamp(100.0, 0.575, cue(-1), 0.0) < 100.0
    a = adapter(clamp_e_max=0.5, clamp_e_band=0.15)
    assert a.clamp(100.0, 0.7, cue(-1), 0.0) == 100.0    # far on the inside: the outward pull is allowed


def test_right_turn_mirror():
    a = adapter()
    assert a.clamp(0.0, 0.0, cue(1), 0.0) == 45.0


def test_binary_unchanged_when_off():
    a = adapter()
    a.cfg = CurveLaneConfig(enabled=True)
    assert a.clamp(100.0, 0.0, cue(-1), 0.0) == 55.0
    assert a.clamp(100.0, 0.0, cue(0), 0.04) == 100.0
