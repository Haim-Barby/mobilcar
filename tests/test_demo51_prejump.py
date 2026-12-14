"""Demo 51 PRE JUMP (src/mobilcar/demo17.py cs_pre_ef_jump): one ASG4 jump frame must not block the curve side."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mobilcar import demo17

ROOT = Path(__file__).resolve().parents[1]


def cr(chain, turn=0, source="center", e_far=None):
    return SimpleNamespace(chain=np.array(chain, float).reshape(-1, 2), turn=turn, source=source, e_far=e_far)


def run_1944(jump: float) -> float:
    """Run 19:44 52.0-52.33 s: tracked wheels / e_far, anchored turn-R votes, then HOLD at full LEFT."""
    cs = demo17.CurveSide(demo17.MirrorGuardConfig(cs_s=0.4, cs_anchor_z=0.13, cs_pre_ef_jump=jump))
    for t, w, ef in [(52.03, 0, 0.17), (52.06, 0, 0.45), (52.10, 0, 0.43), (52.13, 0, 0.44),
                     (52.16, 45, 0.68), (52.23, 71, 0.63), (52.26, 63, 0.49), (52.29, 0, -3.0)]:
        cs.apply(w, t, "pass", True, ef)
        cs.note(t, cr([[-0.02, 0.10]], turn=1))
    return cs.apply(0.0, 52.33, "hold", False, -3.88)[0]


def test_one_jump_frame_blocks_demo9_but_not_demo51():
    assert run_1944(0.0) == 0.0            # demos 2-50: max |e_far| 3.0 >= 1.2 -> blocked, full LEFT stays
    assert run_1944(2.0) == 100.0          # demo 51: the -3.0 jump frame is dropped -> curve side locks RIGHT


def test_pre_ef():
    assert demo17._pre_ef([(0, 0.63), (0, 0.49), (0, -3.0)]) == 3.0
    assert demo17._pre_ef([(0, 0.63), (0, 0.49), (0, -3.0)], 2.0) == 0.63
    assert demo17._pre_ef([(0, 0.91), (0, 1.08), (0, 1.39)], 2.0) == 1.39   # 12-13 16:20: a real bend still blocks
    assert demo17._pre_ef([(0, 1.6), (0, 2.9), (0, 0.2)], 2.0) == 2.9       # no frame is 2.0 from the median 1.6
    assert demo17._pre_ef([(0, -2.0)], 2.0) == 2.0                          # fewer than 3 frames: plain max


def test_demo51_config_is_demo9_plus_one_key():
    a = json.loads((ROOT / "config/universal_pink_anchor.json").read_text())
    b = json.loads((ROOT / "config/universal_pink_prejump.json").read_text())
    assert b["_demo17"]["mirror_guard"].pop("cs_pre_ef_jump") == 2.0
    a.pop("_comment"), b.pop("_comment")
    assert a == b
    assert demo17.load_demo17(ROOT / "config/universal_pink_prejump.json").cs_pre_ef_jump == 2.0
    assert demo17.load_demo17(ROOT / "config/universal_pink_anchor.json").cs_pre_ef_jump == 0.0
