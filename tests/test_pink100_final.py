"""Unit & integration tests for Pink Board Demo 100 FINAL (tools/pink100/)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor/asg4")]

from mobilcar import asg_engine, demo17
from mobilcar.config import load_config
from tools.pink100.drive import Demo100Pipeline, PROFILE
from tools.pink100.enhancer import EnhanceResult, PinkBoardEnhancer
from tools.pink100.guards import Demo100SafetyLayer, GuardConfig


def _enh(bot: float, left: float, right: float, top: float = 0.4) -> EnhanceResult:
    return EnhanceResult(np.zeros((10, 10, 3), np.uint8), bot, left, right, top, 150.0, 167.0, 1.0)


def _cr(source: str = "center", e_far: float | None = 0.0, turn: int = 0, chain=None):
    pts = np.array(chain if chain is not None else [[0.0, 0.12], [0.02, 0.18], [0.05, 0.24]], float)
    return SimpleNamespace(source=source, e_far=e_far, turn=turn, chain=pts)


def test_edge_shield_flips_blind_hold_steering_off_empty_edge():
    g = Demo100SafetyLayer()
    # Normal tracking: untouched
    o0 = g.apply(t=1.00, wheel=10.0, speed=22.0, state="TRACKING", enh=_enh(0.8, 0.10, 0.70), cr=None)
    assert not o0.changed and o0.wheel == 10.0 and o0.tag == ""

    # Frame 1 of blind HOLD steering LEFT toward empty floor (L=0.14, R=0.60): waits for 2nd frame
    o1 = g.apply(t=1.04, wheel=0.0, speed=20.0, state="HOLD", enh=_enh(0.65, 0.14, 0.60), cr=None)
    assert not o1.changed and o1.wheel == 0.0

    # Frame 2: flips immediately to RIGHT (100) toward the pink board!
    o2 = g.apply(t=1.08, wheel=0.0, speed=20.0, state="HOLD", enh=_enh(0.60, 0.12, 0.58), cr=None)
    assert o2.changed and o2.wheel == 100.0 and o2.tag == "edge"
    assert g.edge_fires == 1

    # Does NOT trigger when already steering TOWARD the pink board (R=0.60, wheel=100)
    g2 = Demo100SafetyLayer()
    for k in range(5):
        ok = g2.apply(t=2.0 + 0.04 * k, wheel=100.0, speed=20.0, state="HOLD", enh=_enh(0.70, 0.15, 0.65), cr=None)
        assert not ok.changed and ok.tag == ""
    assert g2.edge_fires == 0


def test_curve_hold_rescue_disabled_by_default_and_works_when_explicitly_enabled():
    # Default config: cresc is OFF so parallel-lane e_far never flips a real full-lock turn (run 200335)
    g_def = Demo100SafetyLayer()
    for k in range(4):
        od = g_def.apply(t=10.0 + 0.04 * k, wheel=0.0, speed=20.0, state="HOLD",
                         enh=_enh(0.90, 0.70, 0.75), cr=_cr("center", 1.50))
        assert not od.changed and od.wheel == 0.0 and od.tag == ""
    assert g_def.cresc_fires == 0

    # When explicitly enabled, requires anchored chain within 0.24 m
    g = Demo100SafetyLayer(GuardConfig(cresc_enabled=True))
    o1 = g.apply(t=10.00, wheel=0.0, speed=20.0, state="HOLD", enh=_enh(0.90, 0.70, 0.75), cr=_cr("center", 1.35))
    assert not o1.changed
    o2 = g.apply(t=10.04, wheel=0.0, speed=20.0, state="HOLD", enh=_enh(0.90, 0.70, 0.75), cr=_cr("center", 1.50))
    assert o2.changed and o2.wheel == 100.0 and o2.tag == "cresc"
    assert g.cresc_fires == 1

    # Unanchored distant chain (z0=0.40 > 0.24) must be ignored even when enabled
    g_far = Demo100SafetyLayer(GuardConfig(cresc_enabled=True))
    far_chain = [[0.0, 0.40], [0.02, 0.46], [0.05, 0.52]]
    for k in range(4):
        of = g_far.apply(t=1.0 + 0.04 * k, wheel=0.0, speed=20.0, state="HOLD",
                         enh=_enh(0.90, 0.70, 0.75), cr=_cr("center", 1.60, chain=far_chain))
        assert not of.changed
    assert g_far.cresc_fires == 0


def test_unstick_updates_direction_dynamically_from_live_curve_cue():
    # Reproduces run 200335 r=1422 -> r=1435: unstick starts RIGHT on neutral board, then CurveLane
    # reports turn=-1 / e_far=-1.62 (LEFT) -> unstick must immediately steer LEFT (0.0)!
    g = Demo100SafetyLayer()
    o1 = g.apply(t=62.40, wheel=50.0, speed=0.0, state="LOST",
                 enh=_enh(0.99, 0.72, 0.84), cr=_cr("center", -0.05, turn=0))
    assert o1.changed and o1.wheel == 100.0 and o1.tag == "unstick"
    o2 = g.apply(t=62.90, wheel=50.0, speed=0.0, state="LOST",
                 enh=_enh(0.96, 0.71, 0.78), cr=_cr("edges", -1.62, turn=-1))
    assert o2.changed and o2.wheel == 0.0 and o2.speed == 19.0 and o2.tag == "unstick"


def test_lost_deadlock_breaker_unstick_on_board_and_stays_stopped_off_board():
    g = Demo100SafetyLayer()

    # 1) Off-board LOST (board_frac=0.10): MUST stay hard-stopped (Speed = 0)!
    off = g.apply(t=5.00, wheel=50.0, speed=0.0, state="LOST", enh=_enh(0.10, 0.05, 0.12), cr=None)
    assert not off.changed and off.speed == 0.0 and off.state == "LOST"

    # 2) On-board LOST (Demo 50 f=253 scenario: bot=0.70, L=0.16, R=0.58): creeps RIGHT at Speed=19!
    on = g.apply(t=6.00, wheel=55.0, speed=0.0, state="LOST", enh=_enh(0.70, 0.16, 0.58), cr=_cr("one_edge", 1.80))
    assert on.changed and on.wheel == 100.0 and on.speed == 19.0 and on.state == "HOLD" and on.tag == "unstick"
    assert g.unstick_fires == 1

    # 3) Safety timeout (> 2.5 s without regaining TRACKING): hard stop!
    to = g.apply(t=8.60, wheel=50.0, speed=0.0, state="LOST", enh=_enh(0.70, 0.16, 0.58), cr=None)
    assert not to.changed and to.speed == 0.0 and to.state == "LOST"

    # 4) Once TRACKING resumes, resets cleanly for future recovery
    g.apply(t=9.00, wheel=50.0, speed=22.0, state="TRACKING", enh=_enh(0.95, 0.80, 0.80), cr=None)
    on2 = g.apply(t=10.00, wheel=50.0, speed=0.0, state="LOST", enh=_enh(0.98, 0.85, 0.88), cr=_cr("center", -1.20))
    assert on2.changed and on2.wheel == 0.0 and on2.speed == 19.0 and on2.tag == "unstick"


def test_enhancer_measures_left_right_board_geometry():
    enh = PinkBoardEnhancer()
    # Frame with pink board ONLY on right half (x >= 320), grey floor on left half
    full = np.full((360, 640, 3), (118, 82, 160), dtype=np.uint8)
    enh.process(full)
    right_only = np.full((360, 640, 3), (132, 134, 136), dtype=np.uint8)
    right_only[170:, 340:] = (118, 82, 160)
    res = enh.process(right_only)
    assert res.brd_left < 0.05
    assert res.brd_right > 0.85


def test_demo100_pipeline_end_to_end_and_telemetry(tmp_path, monkeypatch):
    monkeypatch.setattr(asg_engine.AsgPipeline, "hold_flip", asg_engine.AsgPipeline.hold_flip)
    monkeypatch.setattr(asg_engine.AsgPipeline, "step", asg_engine.AsgPipeline.step)
    monkeypatch.setattr(demo17, "_installed", None)
    mg = demo17.load_demo17(str(PROFILE))
    assert mg is not None
    demo17.install(mg)

    d100 = Demo100Pipeline(asg_engine.make_pipeline(load_config(PROFILE)), enable_map=False)

    # Synthetic pink board with solid edges & center dashes
    frame = np.full((360, 640, 3), (132, 134, 136), dtype=np.uint8)
    pts = np.array([[110, 200], [530, 200], [639, 360], [0, 360]], np.int32)
    cv2.fillPoly(frame, [pts], (115, 80, 155))
    cv2.line(frame, (170, 205), (90, 355), (26, 25, 28), 7)
    cv2.line(frame, (470, 205), (550, 355), (26, 25, 28), 7)
    for y0, y1 in ((215, 232), (248, 270), (290, 315), (332, 354)):
        cv2.line(frame, (320, y0), (320, y1), (26, 25, 28), 6)

    for k in range(6):
        res = d100.step(frame, 1.0 + 0.04 * k, render=(k == 5))
    assert res.command.state == "TRACKING"
    assert res.overlay.shape == frame.shape

    d100.close_and_save(tmp_path)
    csv_path = tmp_path / "demo100_telemetry.csv"
    assert csv_path.exists()
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 6
    assert "guard" in rows[0] and "brd_left" in rows[0] and "brd_right" in rows[0]
