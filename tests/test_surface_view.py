"""asg.view (surface demos 22-25): what the detector is shown."""
import json
from pathlib import Path

import numpy as np
import pytest

from mobilcar.asg_engine import surface_view
from mobilcar.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_view_is_the_picture_itself():
    f = np.random.default_rng(1).integers(0, 256, (36, 64, 3), dtype=np.uint8)
    assert surface_view(f, "") is f


def test_invert_black_road_reads_as_paper():
    f = np.zeros((4, 4, 3), np.uint8)
    f[:] = (38, 38, 40)                  # black road
    f[1] = (235, 235, 235)               # white line
    g = surface_view(f, "invert")
    assert g[0].min() > 200 and g[1].max() < 30


def test_red_view_pink_paper_bright_blue_and_black_ink_dark():
    f = np.zeros((3, 1, 3), np.uint8)
    f[0] = (140, 128, 205)               # pink paper (BGR)
    f[1] = (200, 120, 80)                # light blue marker
    f[2] = (32, 30, 38)                  # black marker
    g = surface_view(f, "red")
    assert g[0, 0, 0] == 205 and g[1, 0, 0] == 80 and g[2, 0, 0] == 38
    assert (g[..., 0] == g[..., 1]).all() and (g[..., 1] == g[..., 2]).all()


def test_unknown_view_is_refused():
    with pytest.raises(ValueError):
        surface_view(np.zeros((2, 2, 3), np.uint8), "blue")


@pytest.mark.parametrize("name,view", [("universal_pink", "wb"), ("universal_black_white", "invert"),
                                       ("universal_black_yellow", "invert")])
def test_surface_configs_are_universal_plus_view(name, view):
    base = json.loads((ROOT / "config/universal.json").read_text())
    d = json.loads((ROOT / f"config/{name}.json").read_text())
    assert d["asg"].pop("view") == view and "view" not in base["asg"]
    for k, v in base.items():
        if not k.startswith("_comment"):
            assert d[k] == v, k
    assert load_config(ROOT / f"config/{name}.json").asg.view == view


def test_universal_config_has_no_track_specific_rule():
    d = json.loads((ROOT / "config/universal.json").read_text())
    assert not [k for k in d["asg"] if k.startswith("u_") or k.startswith("left_cap") or k.startswith("x_guard")]
    assert "asg_steer_right_max" not in d["car"] and "asg_steer_right_sat" not in d["car"]   # full lock (measured)
    assert "_demo17" in d                                                                       # mirror guard: generic


def test_board_balance_makes_pink_white_and_keeps_wood_warm():
    from mobilcar.asg_engine import BoardBalance
    f = np.zeros((40, 40, 3), np.uint8)
    f[:] = (140, 128, 205)               # pink board fills the lower part
    f[:10] = (92, 127, 165)              # wood floor far away
    f[35:, 18:22] = (32, 30, 38)         # a black marker line
    bb = BoardBalance(frames=3)
    for _ in range(3):
        g = bb.update(f)
    assert bb.gains is not None
    v = surface_view(f, "wb", g)
    import cv2
    hsv = cv2.cvtColor(v, cv2.COLOR_BGR2HSV)
    assert hsv[30, 5, 1] < 15 and hsv[30, 5, 2] > 195          # board -> white
    assert 5 <= hsv[2, 5, 0] <= 55 and hsv[2, 5, 1] > 40        # wood stays warm (paper guard warm hue 5-55)
    assert hsv[37, 20, 2] < 70                                  # ink stays dark
    assert surface_view(f, "wb", None) is f                     # before the first frame: as is


# ---- universal sharp rule (AsgPipeline.bend_ahead / sharp_turn) ----
class _Curve:
    def __init__(self, pts, source="center"):
        self.centre, self.source = np.asarray(pts, float), source


def _arc(radius, side, n=9, z0=0.10, straight=0.0):
    """Ground points (X right, Z ahead): `straight` m ahead, then a bend of `radius` to `side` (+1 right)."""
    pts = [(0.0, z0 + s) for s in np.linspace(0.0, straight, 3)] if straight > 0 else [(0.0, z0)]
    for a in np.linspace(0.0, 0.25 / radius, n)[1:]:
        pts.append((side * radius * (1 - np.cos(a)), z0 + straight + radius * np.sin(a)))
    return pts


def test_bend_ahead_measures_turn_side_and_radius():
    from mobilcar.asg_engine import AsgPipeline
    for side in (1, -1):
        turn, r, z, _ = AsgPipeline.bend_ahead(_Curve(_arc(0.10, side)), view=0.30)
        assert np.sign(turn) == side and r == pytest.approx(0.10, rel=0.05) and z == pytest.approx(0.10)
    straight = [(0.0, 0.1 + 0.03 * k) for k in range(8)]
    turn, r, _, _ = AsgPipeline.bend_ahead(_Curve(straight))
    assert abs(turn) < 1.0 and r > 1.0
    assert AsgPipeline.bend_ahead(_Curve(straight, source="none")) is None


def test_universal_sharp_rule_slows_both_sides_alike_and_never_steers():
    from mobilcar.asg_engine import make_pipeline
    cfg = load_config(ROOT / "config/universal.json")
    assert cfg.asg.sharp_k > 0 and not cfg.asg.sharp_lock
    for side, r_lock in ((1, cfg.asg.sharp_r_right), (-1, cfg.asg.sharp_r_left)):
        pipe = make_pipeline(cfg)
        w, v = pipe.sharp_turn(37.0, 25.0, _Curve(_arc(r_lock, side)), 1.0, False)
        assert w == 37.0 and v == cfg.asg.sharp_speed                   # tight bend: slower, wheel untouched
        w, v = pipe.sharp_turn(37.0, 25.0, _Curve(_arc(1.0, side)), 1.1, False)
        assert (w, v) == (37.0, 25.0)                                    # gentle bend: nothing
