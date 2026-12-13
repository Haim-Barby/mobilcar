"""v0.14 from the real runs 2026-12-08 16:59 / 17:01 (demo15, v0.13). With a sharp curve close
ahead and the car on its INSIDE (the line to the curve's outside), Pure Pursuit first steered
back out to the line: at 16:59, 31.33 s, the U after the S was 100 px ahead and the wheel stayed
at 97 -> 65 % (right) until 31.90, because lane_keep (offset > 25 px) zeroed the turn-in and pulled
outward, and the look-ahead point lay on the line to the right. inside_commit stops that."""

import numpy as np
import pytest

from mobilcar.config import ControllerConfig, load_config
from mobilcar.controller import Controller
from mobilcar.lane_detector import CENTER, ONE_EDGE, Detection

V13 = "config/archive/real_car_slow_v13.json"
V14 = "config/archive/real_car_slow_v14.json"


def ctl_for(path, **kw):
    cfg = load_config(path).controller
    for k, v in kw.items():
        setattr(cfg, k, v)
    return Controller(cfg, 320, 720)


def curve_det(d, lat, source=CENTER, straight_px=80.0, turn_deg=150.0, radius=110.0):
    """A line `lat` px beside the car (+ = right), straight for straight_px, then an arc of
    turn_deg the way d (-1 left, +1 right)."""
    x0, y0 = 160.0 + lat, 715.0
    pts = [(x0, y0 - s) for s in np.arange(0.0, straight_px + 1.0, 10.0)]
    cx, cy = x0 + d * radius, y0 - straight_px
    for a in np.radians(np.arange(5.0, turn_deg + 1.0, 5.0)):
        pts.append((cx - d * radius * np.cos(a), cy - radius * np.sin(a)))
    pts = np.array(pts)
    pts = pts[(pts[:, 1] > 5.0) & (pts[:, 0] > 2.0) & (pts[:, 0] < 318.0)]
    poly = np.polyfit(pts[:12, 1], pts[:12, 0], 1)
    return Detection(source, np.concatenate([[0.0], poly]), path_pts=pts, half_lane=44.0, dash_count=4)


def run(ctl, det, n=4, speed=50.0):
    ctl.last_speed = speed
    out = None
    for i in range(n):
        out = ctl.update(det, 10.0 + 0.04 * i)
    return out


def test_off_by_default_on_in_v14():
    assert ControllerConfig().inside_commit_min_deg == 0.0
    assert load_config(V13).controller.inside_commit_min_deg == 0.0
    c14, c13 = load_config(V14).controller, load_config(V13).controller
    assert c14.inside_commit_min_deg == 40.0 and c14.inside_commit_dist == 0.40
    for k in ("steer_curve", "lane_keep_tol_px", "corner_hold_keep_sharp", "s_switch_need_heading_deg"):
        assert getattr(c14, k) == getattr(c13, k)


@pytest.mark.parametrize("d", [-1, 1])
def test_inside_of_a_close_sharp_curve_turns_in_not_out(d):
    """16:59 U: line 40 px to the curve's outside, a 150 deg curve close ahead."""
    det = curve_det(d, lat=-d * 40.0)
    w13 = run(ctl_for(V13), det).wheel
    ctl = ctl_for(V14)
    w14 = run(ctl, det).wheel
    assert (w13 - 50.0) * d < 0.0                      # v13 steers to the outside first
    assert ctl.inside_commit >= 0.9
    assert (w14 - 50.0) * d >= 40.0                    # v14: (near) full lock the curve's way


@pytest.mark.parametrize("d", [-1, 1])
def test_car_on_the_outside_is_unchanged(d):
    det = curve_det(d, lat=d * 30.0)
    a, b = ctl_for(V13), ctl_for(V14)
    assert run(a, det).wheel == pytest.approx(run(b, det).wheel)
    assert b.inside_commit == 0.0


def test_far_or_gentle_curve_or_one_edge_is_unchanged():
    for det in (curve_det(-1, 40.0, straight_px=400.0),                 # starts far ahead
                curve_det(-1, 40.0, turn_deg=30.0, radius=400.0),       # not sharp
                curve_det(-1, 40.0, source=ONE_EDGE)):                  # not a measured center line
        a, b = ctl_for(V13), ctl_for(V14)
        assert run(a, det).wheel == pytest.approx(run(b, det).wheel)
        assert b.inside_commit == 0.0


def test_lock_grows_with_closeness():
    fr = []
    for straight in (240.0, 160.0, 60.0):
        ctl = ctl_for(V14)
        run(ctl, curve_det(-1, 40.0, straight_px=straight), n=1)
        fr.append(ctl.inside_commit)
    assert 0.0 < fr[0] <= fr[1] <= fr[2]
    assert fr[0] < fr[2]
