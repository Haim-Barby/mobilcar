"""Obstacle detection (base projection, multi-frame confirmation, false-positive rejection)
and full-maneuver obstacle avoidance inside road boundaries."""

import numpy as np
import pytest

from mobilcar.config import load_config
from mobilcar.controller import (
    AVOID_LEFT,
    AVOID_NONE,
    AVOID_RETURN,
    AVOID_RIGHT,
    AVOID_STOP,
    STOPPED,
    TRACKING,
    Controller,
)
from mobilcar.lane_detector import EDGES, LOST as DET_LOST, Detection
from mobilcar.obstacle_detector import Obstacle
from mobilcar.pipeline import LanePipeline, apply_sim_settings
from synthetic import bird_road, camera_frame, draw_cone_on_frame, draw_shadow_on_frame, draw_start_line_bird


@pytest.fixture
def sim_cfg():
    cfg = load_config()
    apply_sim_settings(cfg)
    # Use a known 140-px half-lane geometry for synthetic clearance assertions
    cfg.detector.half_lane_px = 140
    cfg.controller.vehicle_width_px = 90.0
    cfg.controller.obstacle_safety_margin_px = 15.0
    return cfg


def _make_straight_det(cfg, center_x=160.0, half_lane=140.0, outer_left=None, outer_right=None):
    c = np.array([0.0, 0.0, center_x])
    l = np.array([0.0, 0.0, center_x - half_lane])
    r = np.array([0.0, 0.0, center_x + half_lane])
    ol = np.array([0.0, 0.0, outer_left]) if outer_left is not None else None
    or_ = np.array([0.0, 0.0, outer_right]) if outer_right is not None else None
    return Detection(
        EDGES, c, left_poly=l, right_poly=r, half_lane=half_lane,
        left_measured=True, right_measured=True,
        outer_left_poly=ol, outer_right_poly=or_,
    )


def _obs(x, y, width=40.0, in_path=True):
    return Obstacle(
        bird_x=x, bird_y=y, width_px=width,
        left_x=x - width / 2.0, right_x=x + width / 2.0,
        confidence=0.9, frames_seen=2, in_path=in_path,
    )


def test_cone_base_projection_and_multiframe_confirmation(sim_cfg):
    """A cone placed in the lane is confirmed after confirm_frames and its ground-contact
    base (not its elevated top) is accurately projected into bird's-eye coordinates."""
    pipe = LanePipeline(sim_cfg)
    bird = bird_road(sim_cfg, center=False, left=True, right=True, road=(90, 90, 90))
    base_frame = camera_frame(sim_cfg, bird)
    frame = draw_cone_on_frame(base_frame, pipe.roi, bird_x=160.0, bird_y=420.0,
                               width_bird_px=44.0, height_frame_px=55)

    res1 = pipe.step(frame, 0.0)
    assert len(res1.obstacles) == 0   # confirm_frames == 2: not yet confirmed on frame 1

    res2 = pipe.step(frame, 0.05)
    assert len(res2.obstacles) == 1
    obs = res2.obstacles[0]
    assert obs.in_path is True
    assert abs(obs.bird_x - 160.0) < 12.0
    assert abs(obs.bird_y - 420.0) < 15.0
    assert abs(obs.width_px - 44.0) < 15.0
    assert obs.confidence >= 0.6


def test_false_positives_offroad_cone_start_line_and_shadow(sim_cfg):
    """Cone outside the road edge, checkered start-line stripe, and road shadow
    must not trigger obstacle avoidance."""
    pipe = LanePipeline(sim_cfg)
    bird = bird_road(sim_cfg, center=False, left=True, right=True, road=(90, 90, 90))
    bird_start = draw_start_line_bird(bird, y_center=600, band_height=36)
    base_frame = camera_frame(sim_cfg, bird_start)
    # Add a shadow across the road and a cone well outside the right edge (x = 340 > right edge 300)
    frame = draw_shadow_on_frame(base_frame, 230, 290, 180, 460, factor=0.4)
    frame = draw_cone_on_frame(frame, pipe.roi, bird_x=345.0, bird_y=450.0, width_bird_px=38.0)

    for i in range(4):
        res = pipe.step(frame, i * 0.05)
    assert all(not o.in_path for o in res.obstacles)
    assert res.command.avoid_state == AVOID_NONE
    assert res.command.state == TRACKING


@pytest.mark.parametrize("free_side,obs_x,expected_state", [
    ("left", 215.0, AVOID_LEFT),    # obstacle right-of-center -> only left side free
    ("right", 105.0, AVOID_RIGHT),  # obstacle left-of-center -> only right side free
])
def test_avoidance_passes_on_only_free_side_and_returns(sim_cfg, free_side, obs_x, expected_state):
    """With an obstacle blocking the lane and only one side wide enough for the whole
    vehicle + safety margin, the car slows down, passes on the free side with verified
    clearance along the entire path, holds for rear clearance, and returns to center."""
    c = sim_cfg.controller
    ctl = Controller(c, sim_cfg.roi.bird_width, sim_cfg.roi.bird_height)
    det = _make_straight_det(sim_cfg, center_x=160.0, half_lane=140.0)
    half_env = 0.5 * c.vehicle_width_px + c.obstacle_safety_margin_px
    obstacle = _obs(obs_x, 380.0, width=50.0, in_path=True)

    # Warm up to cruising speed first
    for i in range(40):
        ctl.update(det, i * 0.05)
    cruise = ctl.last_speed
    assert cruise > c.avoid_speed_max

    # Obstacle appears: car slows down and shifts to the free side
    cmd = ctl.update(det, 2.05, obstacles=[obstacle])
    assert cmd.avoid_state == expected_state
    assert cmd.state == TRACKING
    assert cmd.target_poly is not None
    # Verify clearance along the entire maneuver path against lane borders & obstacle
    ys = np.linspace(250.0, sim_cfg.roi.bird_height - 1, 20)
    xs = np.polyval(cmd.target_poly, ys)
    assert np.all(xs - half_env >= 20.0 - 2.0)    # inside left lane border (20)
    assert np.all(xs + half_env <= 300.0 + 2.0)   # inside right lane border (300)
    x_at_obs = float(np.polyval(cmd.target_poly, obstacle.bird_y))
    if free_side == "left":
        assert x_at_obs + half_env <= obstacle.left_x + 1.0
        assert cmd.wheel < 48.0
    else:
        assert x_at_obs - half_env >= obstacle.right_x - 1.0
        assert cmd.wheel > 52.0

    # After several frames, speed is capped at avoid_speed_max
    for k in range(1, 15):
        cmd = ctl.update(det, 2.05 + k * 0.05, obstacles=[obstacle])
    assert cmd.speed <= c.avoid_speed_max + 1e-6

    # Obstacle passes below image bottom -> hold offset for rear clearance
    t_gone = 2.80
    cmd_hold = ctl.update(det, t_gone + 0.2, obstacles=[])
    assert cmd_hold.avoid_state == expected_state

    # After avoid_rear_clear_s -> gradual return
    cmd_ret = ctl.update(det, t_gone + c.avoid_rear_clear_s + 0.3, obstacles=[])
    assert cmd_ret.avoid_state == AVOID_RETURN

    # After avoid_rear_clear_s + avoid_return_s -> back to original lane center
    cmd_done = ctl.update(det, t_gone + c.avoid_rear_clear_s + c.avoid_return_s + 0.1, obstacles=[])
    assert cmd_done.avoid_state == AVOID_NONE
    assert abs(float(np.polyval(cmd_done.target_poly, 600.0)) - 160.0) < 1e-3


def test_both_sides_blocked_stops_and_overrides_creep_and_resume(sim_cfg):
    """When both sides are blocked, the car stops before the obstacle and stays stopped
    even if start_creep_speed > 0 or resume_frames is reached."""
    c = sim_cfg.controller
    c.start_creep_speed = 25.0
    c.start_creep_s = 3.0
    ctl = Controller(c, sim_cfg.roi.bird_width, sim_cfg.roi.bird_height)
    det = _make_straight_det(sim_cfg, center_x=160.0, half_lane=140.0)
    # Wide obstacle centered in the lane: neither left nor right fits vehicle_width + 2*margin
    blocker = _obs(160.0, 350.0, width=140.0, in_path=True)

    for i in range(c.resume_frames + 3):
        cmd = ctl.update(det, i * 0.05, obstacles=[blocker])
        assert cmd.avoid_state == AVOID_STOP
        assert cmd.state == STOPPED
        assert cmd.speed == 0.0

    # Also verify stop overrides start_creep when lane is lost but obstacle is ahead
    ctl2 = Controller(c, sim_cfg.roi.bird_width, sim_cfg.roi.bird_height)
    lost = Detection(DET_LOST, None)
    cmd_lost = ctl2.update(lost, 0.0, obstacles=[blocker])
    assert cmd_lost.avoid_state == AVOID_STOP
    assert cmd_lost.state == STOPPED
    assert cmd_lost.speed == 0.0


def test_adjacent_lane_used_only_when_outer_road_boundary_is_known(sim_cfg):
    """If current lane is too narrow on both sides, pass in the adjacent lane ONLY
    when its outer road boundary is detected."""
    c = sim_cfg.controller
    ctl = Controller(c, sim_cfg.roi.bird_width, sim_cfg.roi.bird_height)
    blocker = _obs(160.0, 320.0, width=130.0, in_path=True)

    # Without outer road boundary -> MUST STOP
    det_no_outer = _make_straight_det(sim_cfg, center_x=160.0, half_lane=140.0)
    cmd_stop = ctl.update(det_no_outer, 0.0, obstacles=[blocker])
    assert cmd_stop.avoid_state == AVOID_STOP and cmd_stop.speed == 0.0

    # With outer left road boundary detected (adjacent left lane spans [-260, 20]) -> PASS_LEFT
    det_with_outer = _make_straight_det(sim_cfg, center_x=160.0, half_lane=140.0, outer_left=-260.0)
    cmd_pass = ctl.update(det_with_outer, 0.05, obstacles=[blocker])
    assert cmd_pass.avoid_state == AVOID_LEFT and cmd_pass.state == TRACKING


def test_curve_inner_hug_does_not_push_back_into_obstacle(sim_cfg):
    """During avoidance in a curve, inner_hug_offset must not push target_poly back into the obstacle."""
    c = sim_cfg.controller
    c.inner_hug_offset = 0.6
    ctl = Controller(c, sim_cfg.roi.bird_width, sim_cfg.roi.bird_height)
    h = sim_cfg.roi.bird_height
    ys = np.linspace(0, h, 50)
    # Right curve with obstacle on the right (inner) side of the lane
    center = np.polyfit(ys, 160.0 + 250.0 * ((h - ys) / h) ** 2, 2)
    det = Detection(
        EDGES, center,
        left_poly=center - np.array([0, 0, 140.0]),
        right_poly=center + np.array([0, 0, 140.0]),
        half_lane=140.0, left_measured=True, right_measured=True,
    )
    y_obs = 400.0
    xc_obs = float(np.polyval(center, y_obs))
    obs = _obs(xc_obs + 50.0, y_obs, width=50.0, in_path=True)
    cmd = ctl.update(det, 0.0, obstacles=[obs])
    assert cmd.avoid_state == AVOID_LEFT
    half_env = 0.5 * c.vehicle_width_px + c.obstacle_safety_margin_px
    assert float(np.polyval(cmd.target_poly, y_obs)) + half_env <= obs.left_x + 1.0
