"""Board top view (src/mobilcar/board_topview.py): segments on the board and a partial (open) segment."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar import board_topview as bt  # noqa: E402


def test_segments_split_at_real_exits_only_and_drop_the_frames_around_them():
    fps = 25.0
    on = np.ones(300, bool)
    on[60:62] = False                     # 2-frame BoardCheck flicker: no split
    on[150:180] = False                   # real exit (1.2 s)
    on[290:] = False                      # picked up at the end
    segs = bt.board_segments(on, fps)
    assert segs == [(0, 150 - 1 - bt.TRIM_BEFORE_OFF), (180 + bt.SETTLE_AFTER_ON, 290 - 1 - bt.TRIM_BEFORE_OFF)]
    assert bt.board_segments(np.ones(40, bool), fps) == []          # under 2 s: nothing to draw


def _synthetic_straight(path: Path, frames=60, step=0.0067):
    """car camera video: pink board with a dashed centre line and two side lines, driving straight ahead."""
    cam, _ = bt.load_camera()
    rng = np.random.default_rng(3)
    room = cv2.resize(rng.integers(40, 220, (24, 40), dtype=np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST)
    vv, uu = np.mgrid[0:360, 0:640]
    ground_rows = vv > cam.vp + 6
    q = np.c_[uu[ground_rows], vv[ground_rows]].astype(np.float64)
    g = cam.ground(q)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    for k in range(frames):
        X, Y = g[:, 0] + k * step, g[:, 1]
        ink = ((np.abs(Y) < 0.006) & ((X % 0.05) < 0.025)) | (np.abs(np.abs(Y) - 0.12) < 0.005)
        cell = (np.floor(X / 0.012).astype(np.int64) * 7919 + np.floor(Y / 0.012).astype(np.int64) * 104729) % 97
        shade = (cell % 5) * 12                                   # speckles fixed to the board, so they move
        img = np.dstack([room] * 3).copy()
        pink = np.c_[200 - shade, 150 - shade, 245 - shade]
        col = np.where(ink[:, None], [25, 25, 25], pink).astype(np.uint8)
        img[ground_rows] = col
        w.write(img)
    w.release()
    return frames * step


def test_partial_segment_is_drawn_as_driven_without_a_loop_closure(tmp_path):
    driven = _synthetic_straight(tmp_path / "original.mp4")
    out = bt.build(tmp_path, log=lambda s: None)
    assert out["status"] == "ok" and out["closed"] is False
    assert out["loop_closure_cm_deg"] is None and out["board_size_reliable"] is False
    assert abs(out["path_m"] - driven) < 0.3 * driven              # forward distance from the ground ink
    assert (tmp_path / "board_topview.png").exists()
    saved = json.loads((tmp_path / "board_topview.json").read_text())
    assert saved["closed"] is False and saved["duration_s"] >= 2.0


def test_a_video_freeze_splits_a_segment_and_times_are_real_seconds(tmp_path):
    """run 15:23:17: no frames 28.76-38.74 s while on the board -> two stretches, never joined"""
    fps = 20.13                                            # nominal fps of original.mp4, not the frame rate
    times = np.arange(400) * 0.04
    times[200:] += 10.0                                    # 10 s freeze before frame 200
    on = np.ones(400, bool)
    segs = bt.board_segments(on, fps, times=times)
    assert sorted(segs) == [(0, 199), (200 + bt.SETTLE_AFTER_ON, 399)]
    assert bt.board_segments(on, fps) == [(0, 399)]        # without times: no freeze is known
    rows = ["time,frame,wheel,speed,processed"] + [f"{t:.3f},{i},50,20,1" for i, t in enumerate(times)]
    (tmp_path / "commands.csv").write_text("\n".join(rows) + "\n")
    got = bt.frame_times(tmp_path, 400)
    assert got is not None and np.allclose(got, times, atol=1e-3)
    assert bt.frame_times(tmp_path / "missing", 400) is None


def test_the_drawn_lap_is_a_typical_clean_lap_not_one_with_a_detour():
    laps = [{"path_m": 4.4}, {"path_m": 3.0}, {"path_m": 3.1}, {"path_m": 2.95}]
    assert bt.pick_lap(laps)["path_m"] == 3.0              # typical and nearest the median (3.05)
    assert bt.pick_lap([{"path_m": 4.6}])["path_m"] == 4.6  # the only closed lap is still better than none
    assert bt.pick_lap([{"path_m": 0.9}, {"path_m": 3.1}])["path_m"] == 3.1  # ignore tight spin in place
    assert bt.pick_lap([]) is None


def test_board_check_tolerates_outer_corner_glance_but_catches_real_exit():
    """Outer lane turns near the pink board edge drop visible pink to ~22-30%; real exits drop below 16%."""
    from mobilcar.room_map import BoardCheck

    bc = BoardCheck()
    pink = np.full((360, 640, 3), (180, 120, 230), np.uint8)       # BGR pink
    grey = np.full((360, 640, 3), (150, 150, 150), np.uint8)       # BGR floor
    assert bc.on_board(pink) is True

    corner = grey.copy()
    corner[300:352, 480:640] = pink[300:352, 480:640]              # 25% pink strip visible on inside of corner
    assert bc.on_board(corner) is True

    exited = grey.copy()
    exited[300:352, 580:640] = pink[300:352, 580:640]              # < 10% pink: car left the board
    assert bc.on_board(exited) is False


def test_find_closure_survives_mid_lap_u_turn_above_450_deg():
    """An inward U-turn can briefly push |cum_yaw| to ~470 deg before unwinding back to ~360 deg at the return."""
    class FakeView:
        def _detect(self, frame):
            return int(frame)

        def match_features(self, cur, ref):
            return (85, 0.0) if cur == ref else (0, 0.0)

    # Frame 0 matches frame 300; yaw peaks at -470 deg around frame 200 then unwinds to -355 deg at frame 300.
    n = 340
    cum = np.zeros(n)
    cum[:200] = np.linspace(0.0, -np.radians(470.0), 200)
    cum[200:300] = np.linspace(-np.radians(470.0), -np.radians(355.0), 100)
    cum[300:] = np.linspace(-np.radians(355.0), -np.radians(410.0), n - 300)
    yaw_seg = np.r_[0.0, np.diff(cum)]
    frames = [999 if k not in (0, 300) else 1 for k in range(n)]
    peak = bt.find_closure(frames, yaw_seg, 25.0, view=FakeView(), feats={}, offset=0)
    assert peak is not None and peak[0] == 300 and peak[1] == 85


def test_room_map_self_intersection_rejects_figure_8_and_accepts_clean_loop():
    from mobilcar.room_map import _self_intersects

    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = np.c_[np.cos(t), np.sin(t)]
    fig8 = np.c_[np.sin(t), np.sin(2 * t)]
    assert _self_intersects(circle) is False
    assert _self_intersects(fig8) is True
