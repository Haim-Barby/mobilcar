"""Unit & regression tests for Pink Board Demo 30 (tools/pink30/)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from mobilcar import asg_engine, demo17
from mobilcar.config import load_config
from tools.pink30.drive import Demo30Pipeline, PROFILE
from tools.pink30.enhancer import PinkBoardEnhancer


def _make_pink_board_frame(
    *,
    board_bgr=(115, 80, 155),
    ink_bgr=(28, 26, 30),
    floor_bgr=(132, 134, 136),
    shadow_left: float = 1.0,
    whiteboard_top: bool = False,
    brown_boot: bool = False,
) -> np.ndarray:
    """Synthetic 640x360 pink board scene with dashed center + solid edges + optional clutter."""
    frame = np.full((360, 640, 3), floor_bgr, dtype=np.uint8)
    # Pink board trapezoid covering y=200..360
    pts = np.array([[110, 200], [530, 200], [639, 360], [0, 360]], np.int32)
    cv2.fillPoly(frame, [pts], board_bgr)

    # Optional uneven illumination / shadow across the left half of the board
    if shadow_left < 1.0:
        grad = np.linspace(shadow_left, 1.0, 640, dtype=np.float32).reshape(1, 640, 1)
        frame[200:] = np.clip(frame[200:].astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # Draw solid left & right edges + dashed center line on the pink board
    cv2.line(frame, (170, 205), (90, 355), ink_bgr, 7)
    cv2.line(frame, (470, 205), (550, 355), ink_bgr, 7)
    for y0, y1 in ((215, 232), (248, 270), (290, 315), (332, 354)):
        cv2.line(frame, (320, y0), (320, y1), ink_bgr, 6)

    # Optional standing whiteboard with black dashes right above the pink board
    if whiteboard_top:
        frame[155:198, 80:560] = (210, 212, 210)
        for x0 in range(100, 540, 28):
            cv2.line(frame, (x0, 178), (x0 + 16, 178), (20, 20, 20), 4)

    # Optional brown leather boot standing beside the board
    if brown_boot:
        cv2.rectangle(frame, (480, 170), (620, 310), (45, 78, 128), -1)
    return frame


def test_enhancer_turns_dim_pink_board_into_uniform_white_paper_and_neutral_ink():
    enh = PinkBoardEnhancer()
    frame = _make_pink_board_frame(board_bgr=(105, 72, 140), shadow_left=0.65)
    res = enh.process(frame)

    assert res.det_frame.shape == frame.shape
    assert res.board_frac > 0.70
    assert res.ms < 40.0

    # Paper on BOTH shaded left and bright right should normalize near neutral white (~220-245, chroma=0)
    left_paper = res.det_frame[300, 200]
    right_paper = res.det_frame[300, 440]
    assert int(left_paper.max()) >= 210 and int(right_paper.max()) >= 210
    assert int(left_paper.max()) - int(left_paper.min()) == 0
    assert int(right_paper.max()) - int(right_paper.min()) == 0

    # Center black dash must stay dark and strictly neutral (zero green-gain chroma distortion)
    dash_px = res.det_frame[300, 320]
    assert int(dash_px.max()) < 65
    assert int(dash_px.max()) - int(dash_px.min()) == 0


def test_enhancer_preserves_light_blue_marker_ink_on_pink_board():
    enh = PinkBoardEnhancer()
    frame = _make_pink_board_frame(board_bgr=(140, 120, 205), ink_bgr=(200, 120, 80))
    res = enh.process(frame)
    dash_px = res.det_frame[300, 320]
    paper_px = res.det_frame[300, 400]
    assert int(paper_px.max()) >= 220
    assert int(dash_px.max()) < 80


def test_enhancer_rejects_floor_cracks_standing_whiteboard_and_brown_boots():
    enh = PinkBoardEnhancer()
    # Initialize on normal pink board
    enh.process(_make_pink_board_frame())

    # 1) Pure grey hallway floor with a black tile crack down the center
    floor_crack = np.full((360, 640, 3), (130, 134, 135), dtype=np.uint8)
    cv2.line(floor_crack, (320, 150), (320, 359), (25, 25, 25), 5)
    res_floor = enh.process(floor_crack)
    assert res_floor.board_frac == 0.0
    assert np.all(res_floor.det_frame[150:] == np.array(PinkBoardEnhancer.NON_PAPER_BGR, dtype=np.uint8))

    # 2) Standing whiteboard with black dashed lines directly above pink board + brown boot on right
    cluttered = _make_pink_board_frame(whiteboard_top=True, brown_boot=True)
    res_clut = enh.process(cluttered)
    # Whiteboard row (y=178) must be completely erased to NON_PAPER_BGR
    assert tuple(int(c) for c in res_clut.det_frame[178, 320]) == PinkBoardEnhancer.NON_PAPER_BGR
    # Brown boot interior (y=240, x=560) must be rejected as NON_PAPER_BGR
    assert tuple(int(c) for c in res_clut.det_frame[240, 560]) == PinkBoardEnhancer.NON_PAPER_BGR


def test_enhancer_safe_fallback_when_started_off_board():
    enh = PinkBoardEnhancer()
    grey = np.full((360, 640, 3), (120, 122, 120), dtype=np.uint8)
    r0 = enh.process(grey)
    assert enh.ref_h == PinkBoardEnhancer.DEFAULT_PINK_H
    assert r0.board_frac == 0.0
    # Once placed on pink board, immediately detects it
    r1 = enh.process(_make_pink_board_frame())
    assert r1.board_frac > 0.70


def test_demo30_pipeline_end_to_end_and_overlay(tmp_path, monkeypatch):
    monkeypatch.setattr(asg_engine.AsgPipeline, "hold_flip", asg_engine.AsgPipeline.hold_flip)
    monkeypatch.setattr(asg_engine.AsgPipeline, "step", asg_engine.AsgPipeline.step)
    monkeypatch.setattr(demo17, "_installed", None)
    mg = demo17.load_demo17(str(PROFILE))
    assert mg is not None
    demo17.install(mg)
    cfg = load_config(PROFILE)
    inner = asg_engine.make_pipeline(cfg)
    d30 = Demo30Pipeline(inner, board_cm=(70.0, 100.0), threaded_map=False, enable_map=False)

    # Confirm base balance is bypassed without modifying config on disk
    assert d30._base_pipe.cfg.asg.view == ""
    assert d30._base_pipe.balance is None

    frame = _make_pink_board_frame(shadow_left=0.70, whiteboard_top=True)
    for k in range(6):
        res = d30.step(frame, 1.0 + 0.04 * k, render=(k == 5))
    # Original pink frame restored for overlay/human view
    assert int(res.frame[300, 400, 2]) > int(res.frame[300, 400, 1]) + 20
    assert res.overlay.shape == frame.shape
    assert res.command.state == "TRACKING"

    # Off-board floor crack should NOT be tracked as a lane
    floor_crack = np.full((360, 640, 3), (130, 134, 135), dtype=np.uint8)
    cv2.line(floor_crack, (320, 150), (320, 359), (25, 25, 25), 5)
    for k in range(10):
        rf = d30.step(floor_crack, 2.0 + 0.04 * k, render=False)
    assert rf.command.state != "TRACKING"

    d30.close_and_save(tmp_path)
    csv_file = tmp_path / "demo30_detection.csv"
    assert csv_file.exists()
    rows = list(csv.DictReader(csv_file.open()))
    assert len(rows) == 16
    assert "board_frac" in rows[0] and "enh_ms" in rows[0]
