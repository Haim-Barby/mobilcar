"""Unit & integration tests for Demo 10 (src/mobilcar/demo10.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mobilcar.demo10 import (
    CENTER,
    EDGES,
    ONE_EDGE,
    Demo10Config,
    Demo10Controller,
    Demo10Detector,
    Demo10Pipeline,
    GroundMap,
    MetricBorder,
    TierDetection,
    _offset_left_m,
    load_demo10_config,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config" / "archive" / "demo10_real_car.json"


def _straight_m(y: float = 0.0, x0: float = 0.06, x1: float = 0.38, n: int = 33) -> np.ndarray:
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y)])


def _curved_m(radius: float = 0.14, side: float = 1.0, arc: float = 0.34, n: int = 35) -> np.ndarray:
    """Curve starting at (0.06, 0) curving left (side=+1) or right (side=-1)."""
    th = np.linspace(0.0, arc / radius, n)
    x = 0.06 + radius * np.sin(th)
    y = side * radius * (1.0 - np.cos(th))
    return np.column_stack([x, y])


def test_config_loads_cleanly():
    cfg, d10 = load_demo10_config(CFG_PATH)
    assert len(d10.ground_fwd) == 10
    assert len(d10.ground_left) == 10
    assert d10.center_weight > 0.0
    assert d10.heading_weight > 0.0
    assert d10.visual_odometry is True


def test_tier2_both_edges_midpoint_works_on_tight_curve():
    cfg, d10 = load_demo10_config(CFG_PATH)
    gmap = GroundMap(d10, 320, 720)
    det = Demo10Detector(cfg, d10, gmap)

    cen = _curved_m(radius=0.14, side=1.0, arc=0.32)
    hl = d10.half_lane_m
    left_m = _offset_left_m(cen, +hl)
    right_m = _offset_left_m(cen, -hl)
    lb = MetricBorder(gmap.car_to_bird(left_m), left_m, 0.30, 100, 680)
    rb = MetricBorder(gmap.car_to_bird(right_m), right_m, 0.30, 100, 680)

    pair = det._find_both_edges_m([lb, rb], mem_now=None)
    assert pair is not None
    got_l, got_r, mid_m, w_med = pair
    assert got_l is lb and got_r is rb
    assert abs(w_med - 2.0 * hl) < 0.012
    # Midpoint stays tightly on the true curved center line
    d_err = np.sqrt(((mid_m[:, None, :] - cen[None, :, :]) ** 2).sum(-1)).min(axis=1)
    assert float(np.median(d_err)) < 0.006


def test_tier3_certain_single_edge_accepts_known_and_rejects_ambiguous():
    cfg, d10 = load_demo10_config(CFG_PATH)
    gmap = GroundMap(d10, 320, 720)
    det = Demo10Detector(cfg, d10, gmap)
    hl = d10.half_lane_m

    cen = _straight_m(0.0)
    left_m = _straight_m(+hl)
    right_m = _straight_m(-hl)
    lb = MetricBorder(gmap.car_to_bird(left_m), left_m, 0.32, 100, 680)

    # Case A: Known left edge from odometry memory -> accepted with high certainty
    res = det._find_certain_single_edge_m([lb], cen, prev_left_now=left_m, prev_right_now=right_m, far_edge_hint=None)
    assert res is not None
    b, side, path_m, conf, needs_2f = res
    assert b is lb and side == "left" and conf >= 0.85 and not needs_2f
    assert abs(float(np.median(path_m[:, 1]))) < 0.005  # shifted back to exact center

    # Case B: Ambiguous edge right on top of the remembered centerline -> MUST NOT GUESS
    ambig = MetricBorder(gmap.car_to_bird(cen), cen, 0.32, 100, 680)
    res_ambig = det._find_certain_single_edge_m([ambig], cen, prev_left_now=left_m, prev_right_now=right_m, far_edge_hint=None)
    assert res_ambig is None

    # Case C: Fresh start single edge -> requires 2-frame confirmation
    res_fresh = det._find_certain_single_edge_m([lb], None, prev_left_now=None, prev_right_now=None, far_edge_hint=None)
    assert res_fresh is not None
    assert res_fresh[1] == "left" and res_fresh[4] is True


def test_dual_frame_jump_confirmation_blocks_one_frame_glitch():
    cfg, d10 = load_demo10_config(CFG_PATH)
    gmap = GroundMap(d10, 320, 720)
    ctl = Demo10Controller(cfg, d10, gmap)

    # Establish clean straight tracking at y = 0
    for i in range(4):
        td = TierDetection(source=CENTER, path_m=_straight_m(0.0))
        cmd, det = ctl.update(td, i * 0.04, d10.half_lane_m)
        assert det.source == CENTER

    # Single-frame jump glitch to y = +0.08 m (adjacent loop!) -> rejected, bridges with memory
    glitch = TierDetection(source=CENTER, path_m=_straight_m(0.08))
    cmd_g, det_g = ctl.update(glitch, 4 * 0.04, d10.half_lane_m)
    assert det_g.source == "memory"

    # Next frame back on true line -> resumes immediately without ever chasing the glitch
    back = TierDetection(source=CENTER, path_m=_straight_m(0.0))
    cmd_b, det_b = ctl.update(back, 5 * 0.04, d10.half_lane_m)
    assert det_b.source == CENTER
    assert abs(ctl.last_angle) < 3.0


def test_anti_drunk_flip_guard_and_straight_centering():
    cfg, d10 = load_demo10_config(CFG_PATH)
    gmap = GroundMap(d10, 320, 720)
    ctl = Demo10Controller(cfg, d10, gmap)

    # Straight centered path -> wheel stays dead straight (0 deg)
    for i in range(6):
        cmd, _ = ctl.update(TierDetection(source=CENTER, path_m=_straight_m(0.0)), i * 0.04, d10.half_lane_m)
    assert abs(ctl.last_angle) < 0.5

    # Flip guard: turning right at +10 deg, 1 frame asking -8 deg eases to 0 deg first
    ctl.last_angle = 10.0
    a1 = ctl._apply_flip_guard(-8.0)
    assert a1 == 0.0
    # 2nd consecutive frame asking -8 deg is allowed through
    a2 = ctl._apply_flip_guard(-8.0)
    assert a2 == -8.0


def test_turn_slowdown_reduces_speed_before_and_in_curves():
    cfg, d10 = load_demo10_config(CFG_PATH)
    gmap = GroundMap(d10, 320, 720)
    ctl = Demo10Controller(cfg, d10, gmap)

    spd_str, v_str = ctl._compute_speed(0.0, bend_abs_deg=4.0, dist_m=0.30, angle_deg=0.0)
    spd_mod, v_mod = ctl._compute_speed(0.0, bend_abs_deg=26.0, dist_m=0.12, angle_deg=5.0)
    # Sharp curve averages lower speed across a pulse period
    v_sharp_samples = [ctl._compute_speed(k * 0.02, bend_abs_deg=55.0, dist_m=0.10, angle_deg=14.0)[1] for k in range(10)]
    spd_sharp_samples = [ctl._compute_speed(k * 0.02, bend_abs_deg=55.0, dist_m=0.10, angle_deg=14.0)[0] for k in range(10)]

    assert spd_str == pytest.approx(d10.speed_straight)
    assert spd_mod < spd_str
    assert float(np.mean(v_sharp_samples)) < v_mod < v_str
    assert float(np.mean(spd_sharp_samples)) < spd_mod
