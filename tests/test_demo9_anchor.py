"""Demo 9 ANCHOR (src/mobilcar/demo17.py): anchored curve-lane cues and the anchored turn clamp."""
from types import SimpleNamespace

import numpy as np

from mobilcar import demo17


def cr(chain, turn=0, source="center", e_far=None):
    return SimpleNamespace(chain=np.array(chain, float).reshape(-1, 2), turn=turn, source=source, e_far=e_far)


def test_anchored_needs_a_chain_starting_at_the_car():
    assert demo17.anchored(cr([[-0.02, 0.10], [0.0, 0.14]]), 0.13, 0.05)
    assert not demo17.anchored(cr([[0.0, 0.17], [0.03, 0.2]]), 0.13, 0.05)     # run 13:25 6.70 s: line across ahead
    assert not demo17.anchored(cr([[0.10, 0.12]]), 0.13, 0.05)                  # run 13:25 15.56 s: the next line over
    assert not demo17.anchored(cr([]), 0.13, 0.05)


def test_curve_side_ignores_unanchored_votes():
    c = demo17.MirrorGuardConfig(cs_s=0.4, cs_anchor_z=0.13)
    cs = demo17.CurveSide(c)
    cs.note(1.0, cr([[0.0, 0.17]], turn=1))
    assert cs.votes == []
    cs.note(1.03, cr([[-0.02, 0.10]], turn=1))
    assert len(cs.votes) == 1
    off = demo17.CurveSide(demo17.MirrorGuardConfig(cs_s=0.4))                 # demos 2-8: every vote counts
    off.note(1.0, cr([[0.0, 0.17]], turn=1))
    assert len(off.votes) == 1


def test_anchored_clamp(monkeypatch):
    monkeypatch.setattr(demo17, "_installed", demo17.MirrorGuardConfig(ac_z=0.13))
    cad = SimpleNamespace(inner=SimpleNamespace(edge_track=SimpleNamespace(mode="pass")))
    right = cr([[-0.02, 0.10]], turn=1)
    assert demo17.anchored_clamp(cad, 20.0, -0.25, right, -0.76) == 45.0        # 13:25 36.05 s: no more left
    assert demo17.anchored_clamp(cad, 80.0, -0.25, right, -0.76) == 80.0        # with the cue: untouched
    assert demo17.anchored_clamp(cad, 20.0, -0.6, right, -0.5) == 20.0          # car already on the inside
    assert demo17.anchored_clamp(cad, 20.0, -0.25, right, -1.0) == 20.0         # ASG4 clearly sees the other way
    left = cr([[-0.02, 0.10]], turn=-1)
    assert demo17.anchored_clamp(cad, 90.0, 0.2, left, 0.94) == 90.0            # 36.50 s: stale left cue, right U
    assert demo17.anchored_clamp(cad, 70.0, 0.2, left, 0.3) == 55.0
    assert demo17.anchored_clamp(cad, 20.0, -0.25, cr([[0.0, 0.17]], turn=1), 0.0) == 20.0   # not anchored
    cad.inner.edge_track.mode = "hold"
    assert demo17.anchored_clamp(cad, 20.0, -0.25, right, -0.76) == 20.0        # HOLD: the guards decide
