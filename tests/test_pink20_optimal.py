"""Unit and closed-loop kinematic tests for Pink Board Demo 20 (tools/pink20)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor/asg4")]

from mobilcar.lap_map import wrap
from tools.pink20.optimal_planner import OptimalController, OptimalPlan, _self_intersects


def _make_rounded_rectangle_track(n: int = 160) -> np.ndarray:
    """Closed ~3.0 m oval/rounded track with tight hairpins (~15 cm radius) and 50 cm straights."""
    r = 0.16
    straight = 0.50
    pts = []
    # Bottom straight (+x)
    for u in np.linspace(0, straight, 25, endpoint=False):
        pts.append((u, 0.0))
    # Right hairpin (CCW left turn, +y)
    for a in np.linspace(-math.pi / 2, math.pi / 2, 30, endpoint=False):
        pts.append((straight + r * math.cos(a), r + r * math.sin(a)))
    # Top straight (-x)
    for u in np.linspace(straight, 0, 25, endpoint=False):
        pts.append((u, 2 * r))
    # Left hairpin (CCW left turn, -y)
    for a in np.linspace(math.pi / 2, 3 * math.pi / 2, 30, endpoint=False):
        pts.append((r * math.cos(a), r + r * math.sin(a)))
    raw = np.asarray(pts, float)
    # Resample uniformly at ~2 cm spacing
    diffs = np.linalg.norm(np.diff(np.vstack([raw, raw[0]]), axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(diffs)]
    total = s[-1]
    u_new = np.linspace(0.0, total, n, endpoint=False)
    closed = np.vstack([raw, raw[0]])
    return np.column_stack([np.interp(u_new, s, closed[:, 0]), np.interp(u_new, s, closed[:, 1])])


def test_optimal_plan_reduces_curvature_stays_in_corridor_and_brakes_before_turns(tmp_path):
    cl = _make_rounded_rectangle_track(140)
    plan = OptimalPlan.build(cl, step_m=0.02, max_offset_m=0.022, v_straight=27.0, v_hairpin=18.0)
    assert len(plan.optimal_path) == len(cl)
    assert not _self_intersects(plan.optimal_path)
    # Every point stays strictly within the +/- 2.2 cm corridor
    assert float(np.max(np.abs(plan.lateral_offset_m))) <= 0.022 + 1e-6
    # Optimal racing line strictly lowers RMS curvature
    assert plan.curvature_reduction_pct > 5.0
    # Speed profile accelerates on straights and slows for tight hairpins
    assert float(plan.plan_speed.max()) >= 25.0
    assert float(plan.plan_speed.min()) <= 20.0
    # Left turn (positive curvature) maps to wheel < 50; right turn maps to wheel > 50
    assert plan.curvature_to_wheel(+4.0) < 30.0
    assert plan.curvature_to_wheel(-4.0) > 70.0
    assert plan.curvature_to_wheel(0.0) == pytest.approx(50.0)
    # Rendering & JSON export work cleanly
    img = plan.render_image(480, anchor_xy=cl[0], car_pose=np.array([0.1, 0.0, 0.0]))
    assert img.shape == (480, 480, 3) and img.any()
    plan.save_json(tmp_path / "optimal_plan.json")
    assert (tmp_path / "optimal_plan.json").exists()


def test_optimal_controller_safety_fallback_triggers_on_offboard_and_unlocalized():
    cl = _make_rounded_rectangle_track(140)
    plan = OptimalPlan.build(cl, step_m=0.02)
    ctrl = OptimalController(plan)
    pose = np.array([0.20, 0.0, 0.0])

    # Healthy on-board localized state -> Pure Map-Follow takes control
    w, s, using_map, reason = ctrl.compute(
        pose=pose, hint_idx=10, tracking=True, p_bot=0.85, v_est_mps=0.18,
        latency_s=0.18, t=1.0, camera_wheel=80.0, camera_speed=20.0,
    )
    assert using_map is True and reason == "optimal"
    assert abs(w - 50.0) < 15.0  # straight -> near 50, NOT camera_wheel=80!

    # Unlocalized -> immediate camera fallback
    w, s, using_map, reason = ctrl.compute(
        pose=pose, hint_idx=10, tracking=False, p_bot=0.85, v_est_mps=0.18,
        latency_s=0.18, t=1.04, camera_wheel=80.0, camera_speed=20.0,
    )
    assert using_map is False and reason == "unlocalized" and w == 80.0 and s == 20.0

    # Off-board -> immediate camera fallback
    w, s, using_map, reason = ctrl.compute(
        pose=pose, hint_idx=10, tracking=True, p_bot=0.12, v_est_mps=0.18,
        latency_s=0.18, t=1.08, camera_wheel=10.0, camera_speed=19.0,
    )
    assert using_map is False and reason == "off_board" and w == 10.0

    # Recovery requires REENGAGE_HOLD_S (0.20 s) of clean state before re-engaging
    _, _, using_map, reason = ctrl.compute(
        pose=pose, hint_idx=10, tracking=True, p_bot=0.85, v_est_mps=0.18,
        latency_s=0.18, t=1.12, camera_wheel=10.0, camera_speed=19.0,
    )
    assert using_map is False and reason == "reacquiring"
    _, _, using_map, reason = ctrl.compute(
        pose=pose, hint_idx=10, tracking=True, p_bot=0.85, v_est_mps=0.18,
        latency_s=0.18, t=1.35, camera_wheel=10.0, camera_speed=19.0,
    )
    assert using_map is True and reason == "optimal"


def test_optimal_controller_closed_loop_tracks_two_full_laps_with_latency():
    """Simulate a kinematic bicycle car with 180 ms command latency driven 100% by OptimalController."""
    cl = _make_rounded_rectangle_track(140)
    plan = OptimalPlan.build(cl, step_m=0.02, wheelbase_m=0.044, latency_s=0.18)
    ctrl = OptimalController(plan)

    dt = 0.04
    delay_steps = int(round(0.18 / dt))
    cmd_queue = [(50.0, 20.0)] * delay_steps
    pose = np.array([0.05, 0.0, 0.0])
    hint = 2
    max_err_m = 0.0
    total_yaw = 0.0

    for step in range(560):  # ~22.4 s (~1.7+ full laps)
        t = step * dt
        w_cmd, s_cmd, using_map, _ = ctrl.compute(
            pose=pose, hint_idx=hint, tracking=True, p_bot=0.90, v_est_mps=0.17,
            latency_s=0.18, t=t, camera_wheel=50.0, camera_speed=20.0,
        )
        assert using_map is True
        hint = ctrl.last_idx
        cmd_queue.append((w_cmd, s_cmd))
        w_act, s_act = cmd_queue.pop(0)

        # Bicycle model kinematics matching CarParams sign convention (wheel<50 = left = +yaw)
        v = 0.14 + 0.0055 * max(s_act - 16.0, 0.0)
        frac = (w_act - 50.0) / 50.0
        delta_rad = frac * (plan.max_right_rad if frac >= 0 else plan.max_left_rad)
        kappa = -math.tan(delta_rad) / plan.wheelbase_m
        dyaw = v * kappa * dt
        mid = pose[2] + 0.5 * dyaw
        pose[0] += v * math.cos(mid) * dt
        pose[1] += v * math.sin(mid) * dt
        pose[2] += dyaw
        total_yaw += dyaw
        err = float(np.linalg.norm(plan.optimal_path - pose[:2], axis=1).min())
        max_err_m = max(max_err_m, err)

    # Completed > 1.5 full laps staying tightly on the optimal racing line (< 5 cm max error!)
    assert total_yaw > 1.5 * 2 * math.pi
    assert max_err_m < 0.05
