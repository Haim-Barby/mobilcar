"""v4 curve lane on synthetic frames: lines drawn on the ground with the same flat-ground camera.
Cue order (as our v0.x detector): dashes -> center; no dashes, both edges -> edges (midpoint); one edge -> one_edge."""
import numpy as np
import cv2

from mobilcar.curve_lane import CurveLane, CurveLaneConfig

CAM = dict(vp_y=192.0, f_px=278.17, cam_h_m=0.032, cam_forward_m=0.036, lane_w_m=0.05)


def make_lane() -> CurveLane:
    return CurveLane(CurveLaneConfig(enabled=True), **CAM)


def draw_quad(img, cl, X0, X1, Z0, Z1, col=(30, 30, 30)):
    xs, ys = cl.to_image(np.array([X0, X1, X1, X0]), np.array([Z0, Z0, Z1, Z1]))
    cv2.fillPoly(img, [np.column_stack([xs, ys]).astype(np.int32)], col)


def frame(cl, dashes=True, left=True, right=True, x_off=0.0):
    img = np.full((360, 640, 3), (205, 205, 200), np.uint8)       # paper
    if dashes:
        for z in np.arange(0.095, 0.33, 0.03):
            draw_quad(img, cl, x_off - 0.0045, x_off + 0.0045, z, z + 0.012)
    for on, x in ((left, -0.05), (right, 0.05)):
        if on:
            for z in np.arange(0.088, 0.34, 0.004):                 # a solid line, 4 mm wide
                draw_quad(img, cl, x_off + x - 0.002, x_off + x + 0.002, z, z + 0.0045)
    return img


def step(cl, img, t=0.0):
    return cl.step(img, t, cl.z_of_row(335), cl.z_of_row(245))


def test_dashes_give_center_and_edge_sides():
    cl = make_lane()
    r = step(cl, frame(cl))
    assert r.source == "center"
    assert len(r.chain) >= 4
    assert abs(r.e_far) < 0.15                       # straight ahead
    sides = sorted(s.side for s in r.solids if s.side != 0)
    assert sides == [-1, 1]


def test_no_dashes_both_edges_give_midpoint():
    cl = make_lane()
    step(cl, frame(cl), 0.0)                         # sides confirmed by the chain
    r = step(cl, frame(cl, dashes=False), 0.05)
    assert r.source == "edges"
    assert np.all(np.abs(r.centre[:, 0]) < 0.01)     # the midpoint is the centre line


def test_one_sure_edge_is_hugged_one_lane_width_away():
    cl = make_lane()
    r = step(cl, frame(cl, dashes=False, right=False), 0.0)   # car rule: a line left of the car = left edge
    assert r.source == "one_edge"
    assert np.all(np.abs(r.centre[:, 0]) < 0.012)    # 0.05 m to the right of the left edge


def test_no_lines_no_cue():
    cl = make_lane()
    r = step(cl, frame(cl, dashes=False, left=False, right=False))
    assert r.source == "none" and r.e_far is None
