"""Top-down picture of the board from what the car drove ON THE BOARD, car camera only (original.mp4), offline.

Ported 2026-12-13 from outputs/board_from_video_1323/code (recon.py / refine.py --mode local / final.py, with
tracks2.py's predicted ground tracks). No overhead video, no cache files: everything is computed from the video.

Pass 1 (whole video, streaming): room turn per frame (LK on the room above the board) and BoardCheck (is the car on
the pink?). The run is split into continuous on-board segments: off the board for >= OFF_GAP frames splits it,
TRIM_BEFORE_OFF frames before leaving and SETTLE_AFTER_ON after coming back are dropped, and the odometry is never
carried blind over a gap (the car may have been put back somewhere else). The longest segment is used.

Pass 2 (that segment):
  * closure check: does the segment return to its own first view (StartView, whole image) after 270-450 deg of
    room turn? If so only that first lap is used and closed; if not (partial lap, left the board before) the
    whole segment is drawn as driven, without a loop closure;
  * forward step per frame from ground LK with a motion prediction (tracks2), room turn removed;
  * local submap: every frame's ink aligned (x, y only: the room heading is better than the ink) to the ink of
    the previous SUB_N frames, mild pull toward the odometry so it cannot slide along a straight line;
  * closed lap only: weighted 2D pose graph (Gauss-Newton), odometry edges stiff on straights and soft in sharp
    turns (sigma x (1 + ALPHA |yaw rate|)), one strong loop edge from matching the ink at the lap end against
    the ink at the lap start (BEV to BEV, score normalised by the overlap);
  * ink + pink accumulated top-down at 2 mm; board size from the pink seen up to 22 cm ahead and observed often
    enough (edges = median outermost pixel per side); only reliable for a closed lap.
Closed single laps vs the overhead video (13:23 laps 1-2, 12:15): 74-78 % of the board lines within 2 cm, median
0.8 cm; board 68 x 97, 67 x 101, 73 x 89 cm (true 70 x 100).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .room_map import BoardCheck, StartView

ROOT = Path(__file__).resolve().parents[2]
CAMERA_JSON = ROOT / "config" / "topview" / "camera_selfcal.json"


def rot(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------------------------------------ camera ----
class Camera:
    """Fisheye-ish pinhole with k1, roll, horizon row vp and height h (self-calibrated from the car video)."""

    def __init__(self, fx, k1, vp, h, roll=0.0, cx=320.0, cf=0.036, cy=180.0, room_gain=None, fy=None):
        self.fx, self.k1, self.vp, self.h, self.roll, self.cx, self.cf, self.cy = fx, k1, vp, h, roll, cx, cf, cy
        self.room_gain = room_gain
        self.fy = fx if fy is None else fy

    def room_angle(self, q):
        if self.room_gain is None:
            return np.arctan(self.undist(q)[0])
        return self.room_gain * np.arctan((q[:, 0] - self.cx) / self.fx)

    def undist(self, q):
        x0, y0 = (q[:, 0] - self.cx) / self.fx, (q[:, 1] - self.cy) / self.fy
        nx, ny = x0.copy(), y0.copy()
        for _ in range(8):
            r2 = nx * nx + ny * ny
            nx, ny = x0 / (1 + self.k1 * r2), y0 / (1 + self.k1 * r2)
        c, sn = np.cos(self.roll), np.sin(self.roll)
        return c * nx - sn * ny, sn * nx + c * ny

    def ground(self, q):
        """pixel -> (x forward, y left) metres on the board"""
        nx, ny = self.undist(q)
        d = np.maximum(ny - (self.vp - self.cy) / self.fy, 1e-4)
        return np.c_[self.h / d + self.cf, -nx * self.h / d]

    def pixel(self, x, y):
        """board (x forward, y left) metres -> distorted pixel (u, v)"""
        d = self.h / np.maximum(x - self.cf, 1e-4)
        nx = -y * d / self.h
        ny = d + (self.vp - self.cy) / self.fy
        c, sn = np.cos(-self.roll), np.sin(-self.roll)
        nx, ny = c * nx - sn * ny, sn * nx + c * ny
        r2 = nx * nx + ny * ny
        f = 1 + self.k1 * r2
        return self.cx + nx * f * self.fx, self.cy + ny * f * self.fy


def load_camera(path: str | Path = CAMERA_JSON) -> tuple[Camera, float]:
    d = json.loads(Path(path).read_text())
    fwd_scale = float(d.pop("fwd_scale", 1.0))
    d.pop("turn_k", None)
    return Camera(**d), fwd_scale


# ------------------------------------------------------------------------------------- per-frame motion ----
def room_tracks(a, b):
    m = np.zeros_like(a)
    m[8:165] = 255
    p = cv2.goodFeaturesToTrack(a, 150, 0.01, 8, mask=m, blockSize=5)
    if p is None or len(p) < 10:
        return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=4)
    k = st.ravel() == 1
    return p[k, 0], q[k, 0]


def room_yaw(tracks, cam: Camera) -> float:
    """turn between two frames from the room (+ = left), nan if the room points disagree"""
    if tracks is None or len(tracks[0]) < 10:
        return float("nan")
    p, q = tracks
    t = cam.room_angle(q) - cam.room_angle(p)
    m = np.median(t)
    inl = np.abs(t - m) < max(0.0075, 0.3 * abs(m))
    return float(np.median(t[inl])) if inl.mean() >= 0.5 else float("nan")


def ground_tracks_plain(a, b):
    m = np.zeros_like(a)
    m[205:356] = 255
    p = cv2.goodFeaturesToTrack(a, 150, 0.02, 5, mask=m, blockSize=5)
    if p is None or len(p) < 4:
        return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(15, 15), maxLevel=3)
    pb, sb, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(15, 15), maxLevel=3)
    k = (st.ravel() == 1) & (sb.ravel() == 1) & (np.linalg.norm(pb - p, axis=2).ravel() < 0.8)
    return p[k, 0], q[k, 0]


def ground_tracks_predicted(a, b, cam: Camera, yaw: float, prev_f: float):
    """tracks2: forward from far-ish points first, then every point tracked from its predicted pixel."""
    m = np.zeros_like(a)
    m[205:356] = 255
    p = cv2.goodFeaturesToTrack(a, 200, 0.015, 5, mask=m, blockSize=5)
    if p is None or len(p) < 4:
        return None, prev_f
    p = p[:, 0]
    q1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p.reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=4)
    q1 = q1[:, 0]
    A, B = cam.ground(p), cam.ground(q1)
    ok = (st.ravel() == 1) & (A[:, 0] > 0.15) & (A[:, 0] < 0.32) & (np.abs(A[:, 1]) < 0.15)
    f1 = np.median((A[ok] - B[ok] @ rot(yaw).T)[:, 0]) if ok.sum() >= 3 else prev_f
    if not (-0.01 < f1 < 0.05):
        f1 = prev_f
    Bp = (A - np.r_[f1, 0]) @ rot(yaw)
    u, v = cam.pixel(Bp[:, 0], Bp[:, 1])
    guess = np.c_[u, v].astype(np.float32)
    good = (u > 0) & (u < 639) & (v > 0) & (v < 359)
    p32 = p.reshape(-1, 1, 2).astype(np.float32)
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p32, guess.reshape(-1, 1, 2), winSize=(15, 15), maxLevel=2,
                                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    pb, sb, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p32.copy(), winSize=(15, 15), maxLevel=2,
                                         flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    k = (st.ravel() == 1) & (sb.ravel() == 1) & (np.linalg.norm(pb[:, 0] - p, axis=1) < 0.8) & good
    return (p[k], q[k, 0]), f1


def ground_forward(tracks, cam: Camera, yaw: float) -> float:
    """forward step (m) from ground tracks with the room turn removed; nan if unreliable"""
    if tracks is None or len(tracks[0]) < 4 or not np.isfinite(yaw):
        return float("nan")
    p, q = tracks
    a, b = cam.ground(p), cam.ground(q)
    near = (a[:, 0] > 0.07) & (a[:, 0] < 0.30) & (np.abs(a[:, 1]) < 0.15)
    if near.sum() < 3:
        return float("nan")
    f = float(np.median((a[near] - b[near] @ rot(yaw).T)[:, 0]))
    return f if -0.01 < f < 0.05 else float("nan")


def fill(v):
    k = np.isfinite(v)
    if not k.any():
        return np.zeros_like(v)
    idx = np.arange(len(v))
    return np.interp(idx, idx[k], v[k])


# ------------------------------------------------------------------------------------- board segments ----
LAP_MIN_DEG, LAP_MAX_DEG = 290.0, 430.0
LAP_ABORT_DEG = 600.0      # don't abort at 450: an inward U-turn can briefly hit ~470 deg before unwinding to ~360
MIN_LAP_S = 6.0            # a tight 3-5 s spin in place is not a board lap
OFF_GAP = 3                # off-board for at least this many frames splits the run (shorter = BoardCheck flicker)
TRIM_BEFORE_OFF = 7        # frames dropped just before leaving the board (the car already sliding out)
SETTLE_AFTER_ON = 10       # frames dropped after coming back on (a hand putting the car down)
MIN_SEGMENT_S = 2.0
MAX_SEGMENT_S = 60.0       # frames kept for an open segment (memory); a closed lap stops reading earlier
# A video freeze (UDP stream silent, reconnect): run 15:23:17 had no frames 28.76-38.74 s and the car was somewhere
# else afterwards. Frames more than this far apart in real time (commands.csv) split a segment like an exit.
FREEZE_GAP_S = 0.5
# A clean lap of the pink board is 2.6-3.6 m of driving (raw odometry 2.9-3.0 m, final 3.2-3.3 m on 13:23-14:29);
# a lap where the car wandered and drove an extra loop is 4+ m. Closed laps in this window are preferred.
TYPICAL_LAP_M = (2.6, 3.6)


def frame_times(run_dir: str | Path, n: int) -> np.ndarray | None:
    """real time (s) of every original.mp4 frame from run_dir/commands.csv (one row per original frame), or None.
    original.mp4 has a nominal fps (20.13 on 15:23) that is not the real frame rate (~25), and it has no gap for
    a video freeze, so frame / fps is not a time."""
    path = Path(run_dir) / "commands.csv"
    if not path.exists() or n <= 0:
        return None
    import csv
    t = np.full(n, np.nan)
    try:
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                i = int(row["frame"])
                if 0 <= i < n:
                    t[i] = float(row["time"])
    except (KeyError, ValueError):
        return None
    good = np.isfinite(t)
    if good.sum() < 2:
        return None
    idx = np.arange(n)
    return np.interp(idx, idx[good], t[good])


@dataclass
class Scan:
    fps: float
    yaw: np.ndarray            # per frame, filled (room turn from frame i-1 to i, + = left)
    on_board: np.ndarray       # per frame, BoardCheck
    segments: list             # [(start, end)] inclusive, trimmed, longest first
    times: np.ndarray | None = None   # real time per frame (commands.csv), None = frame / fps


def board_segments(on_board, fps: float, *, video_start_on: bool = True, times=None) -> list[tuple[int, int]]:
    """continuous stretches on the board (off for >= OFF_GAP frames splits), TRIM_BEFORE_OFF frames dropped before
    each exit and SETTLE_AFTER_ON after each return; only stretches of at least MIN_SEGMENT_S; longest first.
    times (real s per frame): a jump of more than FREEZE_GAP_S (video freeze) also splits, and SETTLE_AFTER_ON
    frames after it are dropped: the odometry is never carried over a freeze. Durations are then real seconds."""
    on = np.asarray(on_board, bool)
    n = len(on)
    if times is not None:
        times = np.asarray(times, float)
        frozen = np.r_[False, np.diff(times) > FREEZE_GAP_S]   # frozen[i]: no frames between i-1 and i
    else:
        frozen = np.zeros(n, bool)

    def seconds(s, e):
        return (times[e] - times[s] + 1.0 / fps) if times is not None else (e - s + 1) / fps
    off_run = np.zeros(n, bool)                      # frames inside an off-board run of >= OFF_GAP frames
    i = 0
    while i < n:
        if not on[i]:
            j = i
            while j < n and not on[j]:
                j += 1
            if j - i >= OFF_GAP:
                off_run[i:j] = True
            i = j
        else:
            i += 1
    segs, i = [], 0
    while i < n:
        if off_run[i]:
            i += 1
            continue
        j = i
        while j < n and not off_run[j]:
            j += 1
        # [i, j) on the board; a freeze inside it splits it into pieces
        cuts = [i] + [k for k in range(i + 1, j) if frozen[k]] + [j]
        for a, b in zip(cuts[:-1], cuts[1:]):
            s, e = a, b - 1                          # [s, e] on the board, no freeze inside
            if frozen[a] or (a == i and (s > 0 or not video_start_on)):
                s += SETTLE_AFTER_ON                 # put back on the board, or first frames after a freeze
            if b == j and j < n:
                e -= TRIM_BEFORE_OFF                 # leaving the board (a freeze end keeps its last frames)
            if e >= s and seconds(s, e) >= MIN_SEGMENT_S:
                segs.append((s, e))
        i = j
    return sorted(segs, key=lambda se: -seconds(se[0], se[1]))


def scan_video(path: str | Path, cam: Camera) -> Scan:
    """Pass 1 (whole video, streaming): room turn and on-board flag per frame -> board segments."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    board = BoardCheck()
    yaw, on, prev = [0.0], [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            yaw.append(room_yaw(room_tracks(prev, gray), cam))
        prev = gray
        on.append(board.on_board(frame))
    cap.release()
    yaw = fill(np.asarray(yaw[:len(on)], float)) if on else np.zeros(0)
    times = frame_times(Path(path).parent, len(on))
    if times is not None:                            # no room turn is measured across a freeze
        yaw[1:][np.diff(times) > FREEZE_GAP_S] = 0.0
    return Scan(fps, yaw, np.asarray(on, bool), board_segments(on, fps, times=times), times)


def find_closure(frames, yaw_seg, fps: float, *, view: StartView | None = None, feats: dict | None = None, offset: int = 0):
    """a real return to the segment's first view: room turn 290-430 deg and the whole image matching the first
    frame (StartView, >= MIN_INLIERS). -> (index of the best match, inliers, turn deg) or None (open segment)."""
    view = view or StartView()
    if feats is not None:
        if offset not in feats:
            feats[offset] = view._detect(frames[0])
        ref = feats[offset]
        if ref is None:
            return None
    else:
        if not view.set_reference(frames[0]):
            return None
        ref = view.ref
    turn = np.degrees(np.abs(np.cumsum(yaw_seg)))
    min_k = max(2, int(round(MIN_LAP_S * fps))) if len(frames) > int(round((MIN_LAP_S + 2.0) * fps)) else 2
    peak = None
    for k in range(2, len(frames), 2):
        if turn[k] > LAP_ABORT_DEG:
            break
        if k < min_k or turn[k] < LAP_MIN_DEG or turn[k] > LAP_MAX_DEG:
            continue
        if feats is not None:
            idx = offset + k
            if idx not in feats:
                feats[idx] = view._detect(frames[k])
            m = view.match_features(feats[idx], ref)
        else:
            m = view.match_features(view._detect(frames[k]), ref)
        inl = m[0] if m else 0
        if inl >= StartView.MIN_INLIERS and (peak is None or inl > peak[1]):
            peak = (k, inl, float(turn[k]))
        elif peak is not None and (inl < 0.5 * peak[1] or k - peak[0] > 12):
            break
    return peak


def lap_candidates(frames, yaw_seg, fps: float) -> list[tuple[int, int, int, float]]:
    """every closed lap in one segment: [(start, end, inliers, turn deg)], indices in frames.
    First chains from frame 0; if the start view was obstructed (legs/people) or followed by an early spin so
    no lap closed from frame 0, scans sliding anchors every ~1.6 s inside the segment (reusing SIFT features)."""
    view = StartView()
    feats: dict[int, object] = {}
    out, a = [], 0
    while len(frames) - a > 2:
        c = find_closure(frames[a:], np.r_[0.0, yaw_seg[a + 1:]], fps, view=view, feats=feats, offset=a)
        if c is None:
            break
        out.append((a, a + c[0], c[1], c[2]))
        a += c[0]
    # Sliding anchor fallback: if frame 0 (or the remaining tail of the segment) did not close, scan every 20 frames
    # (~0.8 s) so a clean lap that starts after an early spin or an obstructed start frame is still found.
    min_tail = int(round((MIN_LAP_S + 2.0) * fps))
    if not out and len(frames) > min_tail:
        best_sliding = None
        step = 20
        for a0 in range(step, len(frames) - min_tail, step):
            c = find_closure(frames[a0:], np.r_[0.0, yaw_seg[a0 + 1:]], fps, view=view, feats=feats, offset=a0)
            if c is None:
                continue
            cand = (a0, a0 + c[0], c[1], c[2])
            if best_sliding is None or cand[2] > best_sliding[2]:
                best_sliding = cand
        if best_sliding is not None:
            out.append(best_sliding)
            # Also check if another sequential lap follows it
            a = best_sliding[1]
            while len(frames) - a > min_tail:
                c = find_closure(frames[a:], np.r_[0.0, yaw_seg[a + 1:]], fps, view=view, feats=feats, offset=a)
                if c is None:
                    break
                out.append((a, a + c[0], c[1], c[2]))
                a += c[0]
    return out


def odometry_path_m(frames, cam: Camera, yaw_seg, fwd_scale: float) -> float:
    P = lap_odometry(frames, cam, np.asarray(yaw_seg, float), fwd_scale)
    return float(np.sum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)))


def pick_lap(laps: list[dict]) -> dict | None:
    """the closed lap to draw: a typical length (TYPICAL_LAP_M) nearest the median of all closed laps; a lap with
    a detour (4+ m) only if no lap is typical. laps: dicts with 'path_m'. None if there is none."""
    if not laps:
        return None
    non_spin = [c for c in laps if c["path_m"] >= 1.8] or laps
    median = float(np.median([c["path_m"] for c in non_spin]))
    typical = [c for c in non_spin if TYPICAL_LAP_M[0] <= c["path_m"] <= TYPICAL_LAP_M[1]]
    return min(typical or non_spin, key=lambda c: abs(c["path_m"] - median))


def read_frames(path: str | Path, i0: int, i1: int) -> list:
    cap = cv2.VideoCapture(str(path))
    out, i = [], -1
    while i < i1:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i >= i0:
            out.append(f)
    cap.release()
    return out


# --------------------------------------------------------------------------------------------- poses ----
def lap_odometry(frames, cam: Camera, yaw_lap: np.ndarray, fwd_scale: float = 1.0) -> np.ndarray:
    """poses (x, y, heading) of every lap frame from the room turn and the predicted ground tracks.
    yaw_lap[k] = turn from frame k-1 to k (k >= 1)."""
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    n = len(g)
    plain = np.full(n, np.nan)
    for k in range(1, n):
        plain[k] = ground_forward(ground_tracks_plain(g[k - 1], g[k]), cam, yaw_lap[k])
    plain = fill(plain)
    fwd, prev_f = np.full(n, np.nan), 0.005
    for k in range(1, n):
        tr, prev_f = ground_tracks_predicted(g[k - 1], g[k], cam, yaw_lap[k], prev_f)
        fwd[k] = ground_forward(tr, cam, yaw_lap[k])
    fwd = fill(np.where(np.isfinite(fwd), fwd, plain)) * fwd_scale
    P = [np.zeros(3)]
    for k in range(1, n):
        p = P[-1].copy()
        p[2] += yaw_lap[k] / 2
        p[:2] += rot(p[2]) @ np.r_[fwd[k], 0.0]
        p[2] += yaw_lap[k] / 2
        P.append(p)
    return np.array(P)


def ink_bev(frame, cam: Camera, res=0.003, x0=0.07, x1=0.28, yw=0.22):
    """ground ink (dark marker on the board) seen top-down in the car frame: rows forward, cols left->right"""
    xs = np.arange(x0, x1, res)
    ys = np.arange(yw, -yw, -res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    u, v = cam.pixel(X, Y)
    u, v = u.astype(np.float32), v.astype(np.float32)
    valid = (u >= 0) & (u < 639) & (v >= 200) & (v < 357)
    m = frame.min(axis=2)
    bg = cv2.medianBlur(m, 31)
    ink = np.clip(bg.astype(np.int16) - m - 15, 0, 255).astype(np.float32)
    b = cv2.remap(ink, u, v, cv2.INTER_LINEAR)
    b[~valid] = 0
    return b, valid.astype(np.float32), (xs, ys)


SUB_N, RES_L = 20, 0.003
SPAN_XY = 0.015                                   # no heading search: 2 deg drifted 80 deg in one lap
PRIOR_XY, PRIOR_K = 0.005, 0.3
ALPHA = 5.0


def rel(a, b):
    """pose b in the frame of pose a"""
    return np.r_[rot(-a[2]) @ (b[:2] - a[:2]), wrap(b[2] - a[2])]


def compose(a, d):
    return np.r_[a[:2] + rot(a[2]) @ d[:2], a[2] + d[2]]


class Raster:
    """ink accumulated in a fixed world grid; frames can be added and removed (rolling submap)."""

    def __init__(self, lo, hi, res):
        self.lo, self.hi, self.res = lo, hi, res
        self.W, self.H = int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1
        self.acc = np.zeros((self.H, self.W), np.float32)
        self.ws = np.zeros((self.H, self.W), np.float32)

    def rc(self, w):
        return (self.hi[0] - w[:, 0]) / self.res, (self.hi[1] - w[:, 1]) / self.res

    def splat(self, bev, xs, ys, p, sign=1.0):
        b, wt = bev
        car = np.array([[xs[0], ys[0]], [xs[0], ys[-1]], [xs[-1], ys[0]]])
        r, c = self.rc(car @ rot(p[2]).T + p[:2])
        A = cv2.getAffineTransform(np.float32([[0, 0], [len(ys) - 1, 0], [0, len(xs) - 1]]), np.float32(np.c_[c, r]))
        corners = cv2.transform(np.float32([[[0, 0]], [[len(ys) - 1, 0]], [[0, len(xs) - 1]],
                                            [[len(ys) - 1, len(xs) - 1]]]), A)[:, 0]
        x0, y0 = np.floor(corners.min(0)).astype(int) - 2
        x1, y1 = np.ceil(corners.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
        if x1 <= x0 or y1 <= y0:
            return
        A2 = A.copy()
        A2[:, 2] -= (x0, y0)
        self.acc[y0:y1, x0:x1] += sign * cv2.warpAffine(b * wt, A2, (x1 - x0, y1 - y0))
        self.ws[y0:y1, x0:x1] += sign * cv2.warpAffine(wt.astype(np.float32), A2, (x1 - x0, y1 - y0))

    def image(self, blur=1.0):
        M = np.where(self.ws > 0.3, self.acc / np.maximum(self.ws, 1e-4), 0).astype(np.float32)
        return cv2.GaussianBlur(M, (0, 0), blur) if blur else M


def frame_points(bev, xs, ys, keep_max=1500):
    b, wt = bev
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    v = b * wt
    k = (wt > 0.05) & (b > 3)
    if k.sum() < 15:
        return None, None
    pts, val = np.c_[X[k], Y[k]], v[k]
    if len(val) > keep_max:
        idx = np.argsort(-val)[:keep_max]
        pts, val = pts[idx], val[idx]
    return pts, val


def _search_xy(pts, val, M, raster, p, span, nxy, prior):
    """best world (dx, dy) of pose p: sum of val * M at the moved points minus a pull toward prior."""
    offs = np.linspace(-span, span, nxy)
    DX, DY = [g.ravel() for g in np.meshgrid(offs, offs, indexing="ij")]
    r, c = raster.rc(pts @ rot(p[2]).T + p[:2])
    R = (r[None, :] - DX[:, None] / raster.res).astype(np.float32)
    C = (c[None, :] - DY[:, None] / raster.res).astype(np.float32)
    sc = (cv2.remap(M, C, R, cv2.INTER_LINEAR, borderValue=0) * val[None, :]).sum(1) / val.sum()
    top = sc.max()
    spread = max(top - np.median(sc), 1e-6)
    tot = sc - PRIOR_K * spread * ((DX - prior[0]) ** 2 + (DY - prior[1]) ** 2) / PRIOR_XY ** 2
    j = int(np.argmax(tot))
    return np.r_[DX[j], DY[j]], top, spread


def local_submap_refine(bevs, xs, ys, P0):
    """one pass: pose k = pose k-1 + odometry step, then (x, y) aligned to the ink of the last SUB_N frames."""
    n = len(P0)
    ras = Raster(P0[:, :2].min(0) - 0.8, P0[:, :2].max(0) + 0.8, RES_L)
    P = P0.copy()
    ras.splat(bevs[0], xs, ys, P[0])
    for k in range(1, n):
        pred = compose(P[k - 1], rel(P0[k - 1], P0[k]))
        pts, val = frame_points(bevs[k], xs, ys)
        corr = np.zeros(2)
        if pts is not None and k >= 3:
            M = ras.image()
            c1, top, spread = _search_xy(pts, val, M, ras, pred, SPAN_XY, 11, np.zeros(2))
            p1 = pred.copy()
            p1[:2] += c1
            c2, _, _ = _search_xy(pts, val, M, ras, p1, 0.003, 7, -c1)
            if spread > 0.02 * max(top, 1e-6):
                corr = c1 + c2
        P[k] = pred
        P[k, :2] += corr
        ras.splat(bevs[k], xs, ys, P[k])
        if k >= SUB_N:
            ras.splat(bevs[k - SUB_N], xs, ys, P[k - SUB_N], sign=-1.0)
    return P


def _submap_points(bevs, xs, ys, P, idx, ref):
    allp, allv = [], []
    for k in idx:
        pts, val = frame_points(bevs[k], xs, ys, keep_max=400)
        if pts is None:
            continue
        q = rel(ref, P[k])
        allp.append(pts @ rot(q[2]).T + q[:2])
        allv.append(val)
    return np.vstack(allp), np.concatenate(allv)


def loop_measure(bevs, xs, ys, P, a, b, n_start=40, n_end=15):
    """pose of node b in the frame of node a (both = the lap start on the board), BEV to BEV: the last n_end
    frames' ink against the first n_start frames' ink, normalised by the end ink inside the start coverage
    (otherwise sliding forward along the lines raises the overlap and wins). -> (T, quality)"""
    pa, va = _submap_points(bevs, xs, ys, P, range(a, min(a + n_start, b)), P[a])
    pb, vb = _submap_points(bevs, xs, ys, P, range(max(b - n_end, a), b + 1), P[b])
    ras = Raster(pa.min(0) - 0.15, pa.max(0) + 0.15, RES_L)
    r, c = ras.rc(pa)
    ri = np.clip(np.round(r).astype(int), 0, ras.H - 1)
    ci = np.clip(np.round(c).astype(int), 0, ras.W - 1)
    np.add.at(ras.acc, (ri, ci), va)
    np.add.at(ras.ws, (ri, ci), 1.0)
    M = cv2.GaussianBlur(np.where(ras.ws > 0, ras.acc / np.maximum(ras.ws, 1), 0).astype(np.float32), (0, 0), 1.5)
    cover = cv2.dilate((ras.ws > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
    cover = cv2.morphologyEx(cover, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(np.float32)
    T, q = np.zeros(3), 0.0
    for span_xy, span_th, nxy, nth in ((0.10, np.radians(12), 41, 25), (0.008, np.radians(1.0), 9, 9),
                                       (0.002, np.radians(0.25), 5, 5)):
        offs = np.linspace(-span_xy, span_xy, nxy)
        DX, DY = [g.ravel() for g in np.meshgrid(offs, offs, indexing="ij")]
        best, allsc = (-np.inf, None), []
        for dth in np.linspace(-span_th, span_th, nth):
            r, c = ras.rc(pb @ rot(T[2] + dth).T + T[:2])
            R = (r[None, :] - DX[:, None] / RES_L).astype(np.float32)
            C = (c[None, :] - DY[:, None] / RES_L).astype(np.float32)
            inside = cv2.remap(cover, C, R, cv2.INTER_NEAREST, borderValue=0)
            num = (cv2.remap(M, C, R, cv2.INTER_LINEAR, borderValue=0) * vb[None, :]).sum(1)
            den = (inside * vb[None, :]).sum(1)
            sc = np.where(den > 0.5 * vb.sum(), num / np.maximum(den, 1e-6), -np.inf)
            allsc.append(sc[np.isfinite(sc)])
            j = int(np.argmax(sc))
            if sc[j] > best[0]:
                best = (sc[j], np.r_[DX[j], DY[j], dth])
        if best[1] is None:
            break
        T = np.r_[T[:2] + best[1][:2], T[2] + best[1][2]]
        if q == 0.0:
            v = np.concatenate(allsc)
            q = float((best[0] - np.median(v)) / max(best[0], 1e-6))
    return T, q


def pose_graph(P, yaw_rate, loops, iters=8, s_xy=0.0015, s_th=np.radians(0.4), alpha=ALPHA,
               l_xy=0.003, l_th=np.radians(0.5)):
    """2D pose graph, Gauss-Newton (dense). Odometry edges i->i+1 with sigma x (1 + alpha |yaw rate|): the closure
    error goes into the sharp turns, not the straights. loops = [(a, b, z)] = strong edges."""
    n = len(P)
    f = 1 + alpha * np.abs(yaw_rate[1:])
    edges = [(i, i + 1, rel(P[i], P[i + 1]), np.array([1 / (s_xy * f[i]) ** 2] * 2 + [1 / (s_th * f[i]) ** 2]))
             for i in range(n - 1)]
    edges += [(a, b, z, np.array([1 / l_xy ** 2] * 2 + [1 / l_th ** 2])) for a, b, z in loops]
    X = P.copy()
    for _ in range(iters):
        H = np.zeros((3 * n, 3 * n))
        g = np.zeros(3 * n)
        for a, b, z, info in edges:
            pa, pb = X[a], X[b]
            c, s_ = np.cos(pa[2]), np.sin(pa[2])
            RT = np.array([[c, s_], [-s_, c]])
            d = pb[:2] - pa[:2]
            e = np.r_[RT @ d - z[:2], wrap(pb[2] - pa[2] - z[2])]
            Ja, Jb = np.zeros((3, 3)), np.zeros((3, 3))
            Ja[:2, :2] = -RT
            Ja[:2, 2] = np.array([[-s_, c], [-c, -s_]]) @ d
            Ja[2, 2] = -1
            Jb[:2, :2] = RT
            Jb[2, 2] = 1
            Om = np.diag(info)
            ia, ib = slice(3 * a, 3 * a + 3), slice(3 * b, 3 * b + 3)
            H[ia, ia] += Ja.T @ Om @ Ja
            H[ia, ib] += Ja.T @ Om @ Jb
            H[ib, ia] += Jb.T @ Om @ Ja
            H[ib, ib] += Jb.T @ Om @ Jb
            g[ia] += Ja.T @ Om @ e
            g[ib] += Jb.T @ Om @ e
        H[:3, :3] += np.eye(3) * 1e9
        dx = np.linalg.solve(H, -g).reshape(n, 3)
        X = X + dx
        if np.abs(dx).max() < 1e-6:
            break
    return X


# ----------------------------------------------------------------------------------------- picture ----
BOARD_NEAR_M = 0.22        # pink counted only up to 22 cm ahead: far pink (a board on the wall) leaked in


def _bev_both(frame, cam, res, x0=0.07, x1=0.30, yw=0.24):
    xs = np.arange(x0, x1, res)
    ys = np.arange(yw, -yw, -res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    u, v = cam.pixel(X, Y)
    u, v = u.astype(np.float32), v.astype(np.float32)
    valid = (u >= 0) & (u < 639) & (v >= 200) & (v < 357)
    m = frame.min(axis=2)
    bg = cv2.medianBlur(m, 31)
    ink = np.clip(bg.astype(np.int16) - m - 15, 0, 255).astype(np.float32)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pink = (((hsv[..., 0] > 140) | (hsv[..., 0] < 10)) & (hsv[..., 1] > 45)).astype(np.float32)
    board = np.maximum(pink, (hsv[..., 2] < 110).astype(np.float32))       # ink counts as board too
    bi, bp = cv2.remap(ink, u, v, cv2.INTER_LINEAR), cv2.remap(board, u, v, cv2.INTER_LINEAR)
    bi[~valid] = 0
    bp[~valid] = 0
    return bi, bp, valid.astype(np.float32), xs, ys


def board_edges(contour, mask):
    """board size from its 4 straight edges, robust to pink spikes: the mask is turned to the min-area
    rectangle's axes; in the middle 60 % of each side the outermost board pixel per row (column) is that edge's
    position, each edge = their median. -> (angle deg, corners px, (width, height) px)"""
    (cx, cy), (w0, h0), ang = cv2.minAreaRect(cv2.convexHull(contour))
    S = int(2 * max(mask.shape))
    A = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    A[:, 2] += (S / 2 - cx, S / 2 - cy)
    m = cv2.warpAffine(mask, A, (S, S), flags=cv2.INTER_NEAREST) > 0
    c0, c1 = int(S / 2 - 0.3 * w0), int(S / 2 + 0.3 * w0)
    r0, r1 = int(S / 2 - 0.3 * h0), int(S / 2 + 0.3 * h0)

    def edges(block, axis):
        any_ = block.any(axis=axis)
        first = np.argmax(block, axis=axis)
        last = block.shape[axis] - 1 - np.argmax(np.flip(block, axis), axis=axis)
        return np.median(first[any_]), np.median(last[any_])

    left, right = edges(m[r0:r1], 1)
    top, bottom = edges(m[:, c0:c1], 0)
    quad = cv2.transform(np.float32([[[left, top]], [[right, top]], [[right, bottom]], [[left, bottom]]]),
                         cv2.invertAffineTransform(A))[:, 0]
    return ang, quad, (right - left, bottom - top)


def render_board(frames, P, cam, res=0.002, save_npz=None):
    """-> (picture BGR upright with the board edges and size, board width cm, length cm).
    save_npz: also save the top-down layers (M ink, ws, B pink, pw) for checking against the overhead video."""
    lo, hi = P[:, :2].min(0) - 0.32, P[:, :2].max(0) + 0.32
    Wd, Hd = int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1
    acc, ws, pk, pw = [np.zeros((Hd, Wd), np.float32) for _ in range(4)]
    for k in range(len(P)):
        bi, bp, val, xs, ys = _bev_both(frames[k], cam, res)
        wt = val * np.exp(-(xs[:, None] - 0.07) / 0.06)                       # sharp: near rows dominate
        wb = val * np.exp(-(xs[:, None] - 0.07) / 0.15) * (xs[:, None] <= BOARD_NEAR_M)
        p = P[k]
        car = np.array([[xs[0], ys[0]], [xs[0], ys[-1]], [xs[-1], ys[0]]])
        wld = car @ rot(p[2]).T + p[:2]
        A = cv2.getAffineTransform(np.float32([[0, 0], [len(ys) - 1, 0], [0, len(xs) - 1]]),
                                   np.float32(np.c_[(hi[1] - wld[:, 1]) / res, (hi[0] - wld[:, 0]) / res]))
        acc += cv2.warpAffine(bi * wt, A, (Wd, Hd))
        ws += cv2.warpAffine(wt.astype(np.float32), A, (Wd, Hd))
        pk += cv2.warpAffine(bp * wb, A, (Wd, Hd))
        pw += cv2.warpAffine(wb.astype(np.float32), A, (Wd, Hd))
    M, B, seen = acc / np.maximum(ws, 1e-4), pk / np.maximum(pw, 1e-4), pw > 0.05
    if save_npz:
        np.savez_compressed(save_npz, M=M, ws=ws, B=B, pw=pw, lo=lo, hi=hi, res=res)
    well = pw > max(0.05, np.percentile(pw[seen], 35)) if seen.any() else seen    # one-off rays made pink spikes
    board = cv2.morphologyEx(((B > 0.5) & well).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cs, _ = cv2.findContours(board, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img = np.full((Hd, Wd, 3), 45, np.uint8)
    img[seen] = (150, 150, 150)
    img[(B > 0.5) & seen] = (200, 180, 240)
    img = (img * (1 - 0.92 * np.clip(M / 40.0, 0, 1)[..., None])).astype(np.uint8)
    big = max(cs, key=cv2.contourArea) if cs else None
    if big is None or cv2.contourArea(big) < 2000:           # (almost) no board seen: picture without a size
        return img, float("nan"), float("nan")
    try:
        ang, quad, (w, h) = board_edges(big, board)
    except (ValueError, IndexError):                        # one side of the board never seen
        return img, float("nan"), float("nan")
    cv2.polylines(img, [quad.astype(np.int32)], True, (0, 200, 255), 2)
    width, length = sorted((w * res * 100, h * res * 100))
    # upright: long side vertical, cropped to the board + margin
    c = quad.mean(0)
    turn = ang + (90.0 if w > h else 0.0)
    S = int(1.5 * max(Hd, Wd))
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), turn, 1.0)
    R[:, 2] += (S / 2 - c[0], S / 2 - c[1])
    up = cv2.warpAffine(img, R, (S, S), borderValue=(45, 45, 45))
    q = cv2.transform(quad[None].astype(np.float32), R)[0]
    x0, y0 = np.maximum(q.min(0) - 60, 0).astype(int)
    x1, y1 = np.minimum(q.max(0) + 60, S).astype(int)
    up = up[y0:y1, x0:x1].copy()
    return up, round(width, 1), round(length, 1)


def label(img, lines):
    need = 20 + max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] for t in lines)
    if img.shape[1] < need:                                       # narrow (partial) picture: widen so the text fits
        pad = need - img.shape[1]
        img = cv2.copyMakeBorder(img, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    bar = np.full((34 * len(lines) + 10, img.shape[1], 3), 255, np.uint8)
    for j, t in enumerate(lines):
        cv2.putText(bar, t, (10, 30 + 34 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([img, bar])


# --------------------------------------------------------------------------------------------- build ----
def build(run_dir: str | Path, camera: str | Path = CAMERA_JSON, log=print, lap: tuple[int, int] | None = None,
          save_npz=None) -> dict:
    """Top view from everything the car drove on the board: the longest continuous on-board segment of
    run_dir/original.mp4 (frames off the board, just before leaving it and just after being put back are not used;
    no blind odometry over a gap). If that segment really returns to its first view after ~360 deg, the first lap
    is closed (loop_measure + pose_graph); otherwise the local-submap poses of the whole segment are drawn as they
    are. Writes board_topview.png / .json. lap = (start, end) frames skips the board scan (debugging)."""
    t0 = time.time()
    run_dir = Path(run_dir)
    video = run_dir / "original.mp4"
    cam, fwd_scale = load_camera(camera)
    laps: list[dict] = []
    if lap is None:
        scan = scan_video(video, cam)
        fps, segs, times = scan.fps, scan.segments, scan.times
    else:
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        times = frame_times(run_dir, n_video)

    def at(i: int) -> float:                                   # real time of frame i (frame / fps without a log)
        return float(times[min(i, len(times) - 1)]) if times is not None else i / fps

    def last_frame(s: int, e: int) -> int:                    # at most MAX_SEGMENT_S of real time from s
        if times is None:
            return min(e, s + int(MAX_SEGMENT_S * fps))
        return int(min(e, np.searchsorted(times, times[s] + MAX_SEGMENT_S, side="right") - 1))

    if lap is None:
        all_segs = [[round(at(a_), 2), round(at(b_), 2)] for a_, b_ in sorted(segs)]
        n_frozen = 0 if times is None else int((np.diff(times) > FREEZE_GAP_S).sum())
        log(f"on the board: {len(segs)} segment(s) of >= {MIN_SEGMENT_S:.0f} s: "
            + ", ".join(f"{x:.2f}-{y:.2f} s" for x, y in all_segs) + f" ({(~scan.on_board).sum()} frames off the board"
            + (f", {n_frozen} video freeze(s) > {FREEZE_GAP_S} s" if n_frozen else "")
            + (")" if times is not None else "; no commands.csv: times = frame / fps)"))
        if not segs:
            return {"status": "no segment", "seconds": round(time.time() - t0, 1),
                    "message": f"no stretch of at least {MIN_SEGMENT_S:.0f} s on the board"}
        # every closed lap in every segment; the drawn one is a typical lap, not a lap with a detour
        for s, e in segs:
            seg_frames = read_frames(video, s, last_frame(s, e))
            seg_yaw = np.r_[0.0, scan.yaw[s + 1:s + len(seg_frames)]]
            for a, b, inliers, deg in lap_candidates(seg_frames, seg_yaw, fps):
                path = odometry_path_m(seg_frames[a:b + 1], cam, np.r_[0.0, seg_yaw[a + 1:b + 1]], fwd_scale)
                laps.append({"start": s + a, "end": s + b, "inliers": inliers, "turn_deg": deg, "path_m": path,
                             "segment": (s, e)})
            del seg_frames
        chosen = pick_lap(laps)
        for c in sorted(laps, key=lambda c: c["start"]):
            log(f"closed lap {at(c['start']):.2f}-{at(c['end']):.2f} s: {c['turn_deg']:.0f} deg, "
                f"{c['inliers']} points, odometry {c['path_m']:.2f} m" + ("  <- drawn" if c is chosen else ""))
        if chosen is not None:
            seg_start, e0 = chosen["segment"]
            s0 = chosen["start"]
            frames = read_frames(video, s0, chosen["end"])
            closure = (len(frames) - 1, chosen["inliers"], chosen["turn_deg"])
            yaw_seg = np.r_[0.0, scan.yaw[s0 + 1:s0 + len(frames)]]
            log(f"segment {at(seg_start):.2f}-{at(e0):.2f} s: closed lap {at(s0):.2f}-"
                f"{at(chosen['end']):.2f} s ({closure[2]:.0f} deg, {closure[1]} points)")
        else:
            s0, e0 = segs[0]
            frames = read_frames(video, s0, last_frame(s0, e0))
            yaw_seg = np.r_[0.0, scan.yaw[s0 + 1:s0 + len(frames)]]
            closure = None
            log(f"segment {at(s0):.2f}-{at(e0):.2f} s: no return to its first view (partial lap): drawn as driven")
    else:
        s0, e0 = lap
        all_segs = [[round(at(s0), 2), round(at(e0), 2)]]
        frames = read_frames(video, s0, last_frame(s0, e0))
        g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
        yaw_seg = fill(np.asarray([0.0] + [room_yaw(room_tracks(g[k - 1], g[k]), cam) for k in range(1, len(g))]))
        closure = find_closure(frames, yaw_seg, fps)
        if closure is not None:                               # a real lap: use exactly that lap
            frames, yaw_seg = frames[:closure[0] + 1], yaw_seg[:closure[0] + 1]
            log(f"frames {at(s0):.2f}-{at(e0):.2f} s return to their first view at {at(s0 + closure[0]):.2f} s "
                f"({closure[2]:.0f} deg, {closure[1]} points): closed lap")
        else:
            log(f"frames {at(s0):.2f}-{at(e0):.2f} s: no return to the first view (partial lap): drawn as driven")
    i1 = s0 + len(frames) - 1
    P0 = lap_odometry(frames, cam, yaw_seg, fwd_scale)
    bevs = []
    for f in frames:
        b, val, (xs, ys) = ink_bev(f, cam, RES_L)
        bevs.append((b, val * np.exp(-(xs[:, None] - 0.07) / 0.10)))
    P = local_submap_refine(bevs, xs, ys, P0)
    T, quality = None, None
    if closure is not None:
        T, quality = loop_measure(bevs, xs, ys, P, 0, len(P) - 1)
        rate = np.convolve(yaw_seg * fps, np.ones(11) / 11, "same")
        P = pose_graph(P, rate, [(0, len(P) - 1, T)])
    img, width, length = render_board(frames, P, cam, save_npz=save_npz)
    seconds = round(time.time() - t0, 1)
    path_m = float(np.sum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)))
    closed = closure is not None
    size = (f"board {width:.1f} x {length:.1f} cm" + ("" if closed else " (partial view: size not reliable)")
            if np.isfinite(width) else "board size: not enough of the board seen")
    kind = "closed lap" if closed else "partial, not closed"
    cv2.imwrite(str(run_dir / "board_topview.png"),
                label(img, [f"{at(s0):.2f}-{at(i1):.2f} s on the board ({kind}), path {path_m:.2f} m", size,
                            f"run {run_dir.name}, car camera only, 2 mm per pixel"]))
    out = {
        "status": "ok",
        "closed": closed,
        "start_s": round(at(s0), 2), "end_s": round(at(i1), 2), "duration_s": round(at(i1) - at(s0), 2),
        "times": "real (commands.csv)" if times is not None else "frame / video fps",
        "frames": [int(s0), int(i1)],
        "segment_s": [round(at(s0), 2), round(at(e0), 2)],
        "segments_on_board_s": all_segs,
        "path_m": round(path_m, 3),
        "turn_deg": round(float(np.degrees(abs(np.sum(yaw_seg)))), 1),
        "board_width_cm": None if not np.isfinite(width) else width,
        "board_length_cm": None if not np.isfinite(length) else length,
        "board_size_reliable": bool(closed and np.isfinite(width)),
        "loop_closure_cm_deg": None if T is None else [round(float(T[0]) * 100, 1), round(float(T[1]) * 100, 1),
                                                       round(float(np.degrees(T[2])), 1)],
        "loop_match_quality": None if quality is None else round(quality, 2),
        "start_view_inliers": None if closure is None else int(closure[1]),
        "closed_laps": [{"s": [round(at(c["start"]), 2), round(at(c["end"]), 2)], "odometry_path_m": round(c["path_m"], 2),
                         "turn_deg": round(c["turn_deg"], 1), "drawn": c["start"] == s0} for c in sorted(laps, key=lambda c: c["start"])],
        "seconds": seconds,
        "camera": str(Path(camera).relative_to(ROOT)) if Path(camera).is_relative_to(ROOT) else str(camera),
    }
    (run_dir / "board_topview.json").write_text(json.dumps(out, indent=2))
    return out
