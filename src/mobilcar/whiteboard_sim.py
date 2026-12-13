"""Realistic closed-loop simulator for the real whiteboard/paper track.

Renders a top-down poster-board circuit (blue solid outer borders + blue dashed
center line, uneven warm/cool lighting, carpet & tile floor outside the board)
and projects the road ahead into the EXACT 640x360 camera perspective of the
real RC car using the inverse of the default Roi homography.

It feeds standard 640x360 BGR camera frames directly into the unmodified
LanePipeline + real_car_*.json configs, without simulator-only controller settings.
These are closed-loop regression checks, not a calibrated prediction of physical
lap times, traction, camera motion or motor response.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .car_link import speed_to_byte
from .config import Config, RoiConfig
from .pipeline import LanePipeline
from .recorder import Recorder, make_run_dir
from .roi import Roi


# ------------------------------------------------------------------ spline helper
def _catmull_rom_closed(ctrl_pts: list[tuple[float, float]], samples_per_seg: int = 40) -> np.ndarray:
    """Evaluate a smooth closed Catmull-Rom spline through ctrl_pts -> (N, 2) float64."""
    pts = np.asarray(ctrl_pts, dtype=np.float64)
    n = len(pts)
    out = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            p = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(p)
    return np.asarray(out, dtype=np.float64)


def _resample_uniform(pts: np.ndarray, step_px: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Resample a closed polyline uniformly by arc length. Returns (pts, cum_dist)."""
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    n_out = max(16, int(round(total / step_px)))
    s_vals = np.linspace(0.0, total, n_out, endpoint=False)
    xs = np.interp(s_vals, cum, closed[:, 0])
    ys = np.interp(s_vals, cum, closed[:, 1])
    return np.column_stack([xs, ys]), s_vals


def _normals(pts: np.ndarray) -> np.ndarray:
    """Unit right-hand normal vectors along a closed curve (N, 2)."""
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    tang = next_p - prev_p
    mag = np.hypot(tang[:, 0], tang[:, 1])
    mag = np.where(mag < 1e-6, 1.0, mag)
    tx, ty = tang[:, 0] / mag, tang[:, 1] / mag
    # Right-hand normal in screen coordinates (x right, y down): (-ty, tx)
    return np.column_stack([-ty, tx])


# ------------------------------------------------------------------ track presets
def _real_whiteboard_ctrl_pts() -> tuple[tuple[int, int], tuple[int, int, int, int], float, list[tuple[float, float]]]:
    """Close twin of the user's real whiteboard circuit photo:
    long outer straights, top-right hairpin, upper-middle hairpin closely parallel
    to the left straight, lower S-chicanes, and bottom-left 180-deg hairpin.
    Scale: 1 world px = 1 k=1.0 BEV pixel (road width = 114 px, half_road = 57 px).
    """
    world_wh = (1320, 2320)
    # Poster board rectangle inside the room floor (carpet on left, tiles on right)
    board_rect = (170, 120, 1130, 2180)
    half_road = 57.0
    # Traced clockwise starting on the left-side straight going UP
    # Keep hairpin radii >= ~85 px so inner offset borders (half_road=57) stay clean and smooth
    pts = [
        (280, 780),    # left straight going up
        (275, 450),
        (295, 225),    # top-left corner
        (520, 210),    # top straight going right
        (820, 260),
        (1025, 365),   # top-right bend
        (1045, 580),   # upper-right straight going down
        (1000, 815),
        (910, 920),    # upper-right 180 hairpin apex
        (800, 855),    # heading up-left
        (725, 650),
        (650, 465),
        (535, 365),    # upper-middle 180 hairpin apex
        (425, 455),    # parallel to left straight (closely adjacent loop!)
        (420, 645),
        (495, 825),    # middle diagonal going down-right
        (670, 975),
        (860, 1120),   # lower-right straight going down
        (925, 1360),
        (925, 1680),
        (890, 1960),   # bottom-right corner
        (740, 2065),   # bottom straight going left
        (460, 2070),
        (275, 2030),   # bottom-left 180 hairpin entry
        (240, 1900),   # bottom-left 180 hairpin apex
        (360, 1795),   # heading right into lower chicane
        (615, 1775),
        (745, 1675),   # lower-middle 180 hairpin apex
        (675, 1545),   # heading left
        (465, 1500),
        (295, 1425),   # middle-left chicane apex
        (335, 1280),   # heading right
        (545, 1225),
        (625, 1125),   # upper chicane bend
        (495, 1010),   # heading up-left back to left straight
        (325, 935),
    ]
    return world_wh, board_rect, half_road, pts


def _unseen_whiteboard_ctrl_pts() -> tuple[tuple[int, int], tuple[int, int, int, int], float, list[tuple[float, float]]]:
    """A completely different unseen whiteboard circuit (for generalization testing):
    angled straights, sweeping curves, S-chicane, and a tight 180-deg hairpin."""
    world_wh = (1400, 1800)
    board_rect = (150, 120, 1250, 1680)
    half_road = 58.0
    pts = [
        (300, 1320),
        (300, 860),
        (330, 420),
        (480, 260),
        (760, 260),
        (1060, 320),
        (1120, 560),
        (1040, 770),
        (840, 820),
        (690, 940),
        (790, 1120),
        (1060, 1200),
        (1110, 1410),
        (930, 1540),
        (560, 1530),
        (340, 1480),
    ]
    return world_wh, board_rect, half_road, pts


@dataclass
class WhiteboardTrack:
    name: str
    world_bgr: np.ndarray        # (H, W, 3) top-down BGR image of room + poster board + blue track
    centerline: np.ndarray       # (N, 2) uniformly sampled closed centerline (x, y)
    s_vals: np.ndarray           # (N,) cumulative arc length along centerline
    total_len: float
    half_road: float
    board_rect: tuple[int, int, int, int]

    def project(self, x: float, y: float) -> tuple[int, float, float]:
        """Find nearest centerline index, signed lateral offset (+ = right of heading), and arc s."""
        dx = self.centerline[:, 0] - x
        dy = self.centerline[:, 1] - y
        d2 = dx * dx + dy * dy
        idx = int(np.argmin(d2))
        dist = float(math.sqrt(d2[idx]))
        # Compute signed offset using tangent
        n = len(self.centerline)
        p_prev = self.centerline[(idx - 1) % n]
        p_next = self.centerline[(idx + 1) % n]
        tx, ty = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        # Cross product of tangent and vector from centerline to car
        vx, vy = x - self.centerline[idx, 0], y - self.centerline[idx, 1]
        sign = 1.0 if (tx * vy - ty * vx) >= 0 else -1.0
        return idx, sign * dist, float(self.s_vals[idx])

    def start_pose(self, idx: int = 0) -> tuple[float, float, float]:
        """(x, y, heading_rad) at centerline index `idx`.
        heading_rad = 0 means pointing UP (-y); +pi/2 means pointing RIGHT (+x)."""
        n = len(self.centerline)
        p = self.centerline[idx % n]
        p_next = self.centerline[(idx + 4) % n]
        dx, dy = float(p_next[0] - p[0]), float(p_next[1] - p[1])
        heading = math.atan2(dx, -dy)
        return float(p[0]), float(p[1]), heading


def build_whiteboard_track(
    preset: str = "real_whiteboard",
    seed: int = 42,
) -> WhiteboardTrack:
    """Render a realistic top-down whiteboard/poster-board track map.
    A preset name may end in "@<scale>" (e.g. "real_whiteboard@2.5"): the layout is
    enlarged by that factor (wider curves), road width and dashes stay the same."""
    scale = 1.0
    if "@" in preset:
        preset, sc = preset.split("@", 1)
        scale = float(sc)
    if preset == "real_whiteboard":
        (w, h), board_rect, half_road, ctrl = _real_whiteboard_ctrl_pts()
    elif preset == "unseen_chicanes":
        (w, h), board_rect, half_road, ctrl = _unseen_whiteboard_ctrl_pts()
    else:
        raise ValueError(f"Unknown whiteboard track preset: {preset}")
    if scale != 1.0:
        w, h = int(w * scale), int(h * scale)
        board_rect = tuple(int(v * scale) for v in board_rect)
        ctrl = [(x * scale, y * scale) for x, y in ctrl]

    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # 1. Room floor background: textured carpet on left half, warm beige floor tiles on right half
    x0, y0, x1, y1 = board_rect
    # Right side: warm tiles
    img[:, :] = (115, 138, 158)
    for ty in range(0, h, 260):
        cv2.line(img, (0, ty), (w - 1, ty), (90, 110, 128), 3)
    for tx in range(0, w, 260):
        cv2.line(img, (tx, 0), (tx, h - 1), (90, 110, 128), 3)
    # Left side: dotted grey-brown carpet (just like the real photo!)
    carpet = rng.integers(85, 155, size=(h, x0 + 60, 1), dtype=np.uint8)
    carpet_bgr = np.concatenate([
        np.clip(carpet.astype(np.int16) - 10, 0, 255).astype(np.uint8),
        carpet,
        np.clip(carpet.astype(np.int16) + 12, 0, 255).astype(np.uint8),
    ], axis=2)
    img[:, :x0 + 60] = carpet_bgr

    # 2. White poster board with realistic uneven cool-to-warm lighting gradient
    bw, bh = x1 - x0, y1 - y0
    gx = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :]
    gy = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]
    board = np.empty((bh, bw, 3), dtype=np.uint8)
    # Cool bright paper on left/top, slightly warmer/darker shadow on right/bottom
    board[:, :, 0] = np.clip(208 - 32 * gx - 16 * gy, 145, 225).astype(np.uint8)
    board[:, :, 1] = np.clip(208 - 18 * gx - 14 * gy, 155, 225).astype(np.uint8)
    board[:, :, 2] = np.clip(202 - 4 * gx - 12 * gy, 165, 225).astype(np.uint8)
    # Subtle paper texture noise
    noise = rng.integers(-3, 4, size=(bh, bw, 3), dtype=np.int16)
    board = np.clip(board.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[y0:y1, x0:x1] = board

    # 3. Compute smooth closed centerline & left/right outer solid borders
    dense = _catmull_rom_closed(ctrl, samples_per_seg=48)
    centerline, s_vals = _resample_uniform(dense, step_px=3.0)
    total_len = float(s_vals[-1] + np.hypot(*(centerline[0] - centerline[-1])))
    nrm = _normals(centerline)
    left_edge = centerline - nrm * half_road
    right_edge = centerline + nrm * half_road

    # Hand-drawn blue marker color in BGR (matches real blue marker on poster board!)
    blue_outer = (165, 65, 28)
    blue_dash = (155, 58, 24)

    cv2.polylines(img, [np.round(left_edge).astype(np.int32)], isClosed=True,
                  color=blue_outer, thickness=8, lineType=cv2.LINE_AA)
    cv2.polylines(img, [np.round(right_edge).astype(np.int32)], isClosed=True,
                  color=blue_outer, thickness=8, lineType=cv2.LINE_AA)

    # 4. Dashed blue center line (dash ~30 px, gap ~38 px — matches real track!)
    dash_period = 68.0
    dash_len = 30.0
    in_dash = (s_vals % dash_period) < dash_len
    n_pts = len(centerline)
    i = 0
    while i < n_pts:
        if not in_dash[i]:
            i += 1
            continue
        j = i
        while j < n_pts and in_dash[j]:
            j += 1
        seg = np.round(centerline[i:j]).astype(np.int32)
        if len(seg) >= 2:
            cv2.polylines(img, [seg], isClosed=False, color=blue_dash, thickness=6, lineType=cv2.LINE_AA)
        i = j

    return WhiteboardTrack(
        name=preset,
        world_bgr=img,
        centerline=centerline,
        s_vals=s_vals,
        total_len=total_len,
        half_road=half_road,
        board_rect=board_rect,
    )


# ------------------------------------------------------------------ camera renderer
class WhiteboardCamera:
    """Projects the 2D top-down track map into the EXACT 640x360 FPV camera view
    of the real RC car, using the inverse of the default (k=1.0) Roi homography."""

    def __init__(self, work_width: int = 640, work_height: int = 360, far_degrade: float = 0.0):
        self.w = work_width
        self.h = work_height
        # far_degrade > 0: like the real FPV camera, far rows are blurred and washed out
        # (small, faint far dashes); 1.0 roughly matches the 2026-12-07 recordings
        self.far_degrade = float(far_degrade)
        # Use the exact reference k=1.0 camera-ground homography (1 world px = 1 k=1.0 BEV px)
        ref_roi = Roi(RoiConfig(crop_enabled=False), work_width, work_height)
        self.bird_to_cam = ref_roi.to_frame.astype(np.float64)
        self.bw, self.bh = ref_roi.bird_size  # (320, 720)
        self.horizon_y = int(round(ref_roi.cfg.top_y * work_height)) - 10

    def render(self, track: WhiteboardTrack, x: float, y: float, heading: float) -> np.ndarray:
        """Render a 640x360 BGR camera frame from car pose (x, y, heading).
        heading = 0 points UP (-y in world); +pi/2 points RIGHT (+x in world)."""
        # World -> bird's-eye affine: car (x, y) maps to (bw/2, bh), forward maps to -y_bird.
        c = math.cos(heading)
        s = math.sin(heading)
        # Forward vector in world: (sin h, -cos h); Right vector in world: (cos h, sin h)
        # x_bird = bw/2 + (wx - x)*cos(h) + (wy - y)*sin(h)
        # y_bird = bh   - (wx - x)*sin(h) + (wy - y)*cos(h)
        tx = self.bw / 2.0 - (x * c + y * s)
        ty = float(self.bh) - (-x * s + y * c)
        world_to_bird = np.array([
            [c, s, tx],
            [-s, c, ty],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        world_to_cam = self.bird_to_cam @ world_to_bird
        frame = cv2.warpPerspective(
            track.world_bgr,
            world_to_cam,
            (self.w, self.h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(110, 125, 140),
        )
        # Realistic room/wall background above the road horizon
        if self.horizon_y > 0:
            frame[:self.horizon_y, :] = (105, 118, 130)
            cv2.line(frame, (0, self.horizon_y), (self.w - 1, self.horizon_y), (85, 95, 105), 2)
        # Subtle camera optics blur (matches real 640x360 RTSP lens)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.5)
        if self.far_degrade > 0.0:
            frame = self._degrade_far(frame)
        return frame

    def _degrade_far(self, frame: np.ndarray) -> np.ndarray:
        """Blur and wash out the far road, more the closer a row is to the horizon."""
        k = self.far_degrade
        top = max(self.horizon_y, 0)
        span = max(int(0.45 * self.h), 1)                  # rows below the horizon that are affected
        blurred = cv2.GaussianBlur(frame, (0, 0), 2.2 * k)
        washed = cv2.addWeighted(blurred, 0.55, np.full_like(frame, frame[self.h - 1].mean(axis=0).astype(np.uint8)), 0.45, 0)
        rows = np.arange(self.h, dtype=np.float32)
        a = np.clip(1.0 - (rows - top) / span, 0.0, 1.0)[:, None, None] * min(k, 1.0)
        a[:top] = 0.0
        out = frame.astype(np.float32) * (1.0 - a) + washed.astype(np.float32) * a
        return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ closed-loop simulator
@dataclass
class SimResult:
    track_name: str
    lap_completed: bool
    progress_pct: float
    elapsed_s: float
    frames: int
    off_track_frames: int
    off_track_pct: float
    mean_abs_err_px: float
    max_abs_err_px: float
    mean_dwheel: float
    wheel_sat_pct: float
    jumps_ge_15: int
    stopped_frames: int
    trajectory: list[tuple[float, float, bool]]  # (x, y, on_track)


def _draw_minimap(
    track: WhiteboardTrack,
    traj: list[tuple[float, float, bool]],
    x: float,
    y: float,
    heading: float,
    target_h: int = 520,
) -> np.ndarray:
    """Render top-down minimap showing track, driven trail (green=on track, red=off), and car."""
    th, tw = track.world_bgr.shape[:2]
    scale = target_h / float(th)
    mw = int(round(tw * scale))
    m = cv2.resize(track.world_bgr, (mw, target_h), interpolation=cv2.INTER_AREA)

    if len(traj) >= 2:
        step = max(1, len(traj) // 600)
        pts = traj[::step]
        for i in range(1, len(pts)):
            p0 = (int(round(pts[i - 1][0] * scale)), int(round(pts[i - 1][1] * scale)))
            p1 = (int(round(pts[i][0] * scale)), int(round(pts[i][1] * scale)))
            col = (0, 210, 0) if pts[i][2] else (0, 0, 255)
            cv2.line(m, p0, p1, col, 2)

    cx, cy = int(round(x * scale)), int(round(y * scale))
    fx = int(round((x + 48.0 * math.sin(heading)) * scale))
    fy = int(round((y - 48.0 * math.cos(heading)) * scale))
    cv2.circle(m, (cx, cy), 6, (0, 165, 255), -1)
    cv2.arrowedLine(m, (cx, cy), (fx, fy), (0, 0, 255), 2, tipLength=0.35)
    return m


# The real car as measured from its recordings (2026-12-07 runs, tools/calibrate_motion.py):
# camera -> wheels ~0.55 s, ~1.7 bird px/s per Speed % above ~14 % (throttle_max_byte 170),
# full right lock ~18 deg, full left lock only ~13.5 deg (Controller model: wheelbase 72 px).
# In this simulator (wheelbase 75 px, servo lag ~1.25 frames) that is:
# v0.7b (2026-12-08): the real steering, measured on four runs: the car's turning radius
# while it follows the line steadily at full lock (left ~900-1360 bird px, right
# ~365-480), and the rotation of the ground between frames vs the Wheel % in force
# 0.6 s before. The servo is linear in the byte with straight at ~0x66 (Wheel ~30 %):
# left reaches only ~4.6 deg at Wheel 0 % (byte 0x40), right ~11 deg (wheelbase 75 px).
REAL_STEER_CURVE = [(0.0, -4.6), (30.0, 0.0), (100.0, 11.0)]
REAL_CAR_TWIN_V2 = dict(latency_frames=15, max_speed_px_s=146.0, far_degrade=1.0,
                        steer_curve=REAL_STEER_CURVE)
# v0.7c (2026-12-08): the real car from physical measurements - wheelbase 4.4 cm, 13 cm
# turning radius at full lock (turn_circle_test, same as the other team's report), road
# ~10 cm = ~107 bird px, so ~47 px wheelbase and ~19 deg lock both sides; at Wheel 50 %
# the wheels point ~1 deg left (calibrate_motion), ~106 bird px/s at Speed 50 %
# (throttle_max_byte 166), camera -> wheels ~0.55 s.
REAL_STEER_CURVE_V3 = [(0.0, -19.0), (50.0, -1.0), (100.0, 19.0)]
REAL_CAR_TWIN_V3 = dict(latency_frames=14, max_speed_px_s=293.0, far_degrade=1.0,
                        wheelbase_px=47.0, steer_curve=REAL_STEER_CURVE_V3)
REAL_CAR_TWIN = dict(latency_frames=13, max_steer_deg=18.7, max_steer_left_deg=14.0, max_speed_px_s=146.0,
                     far_degrade=1.0)


def run_whiteboard_sim(
    cfg: Config,
    preset: str = "real_whiteboard",
    max_seconds: float = 45.0,
    fps: float = 25.0,
    show: bool = True,
    record: bool = False,
    out_base: str = "outputs",
    latency_frames: int = 2,
    wheelbase_px: float = 75.0,
    max_steer_deg: float = 34.0,
    max_speed_px_s: float = 260.0,
    steering_bias_deg: float = 0.0,
    start_idx: int = 0,
    stop_on_lap: bool = True,
    max_steer_left_deg: float | None = None,
    far_degrade: float = 0.0,
    steer_curve: list[tuple[float, float]] | None = None,
) -> tuple[SimResult, Path | None]:
    """Run a closed-loop simulation using the EXACT LanePipeline and real-car config."""
    track = build_whiteboard_track(preset)
    cam = WhiteboardCamera(cfg.video.work_width, cfg.video.work_height, far_degrade=far_degrade)
    pipe = LanePipeline(cfg)

    x, y, heading = track.start_pose(start_idx)
    _, _, s0 = track.project(x, y)
    prev_s = s0
    unwrapped_s = 0.0

    dt = 1.0 / fps
    max_frames = int(round(max_seconds * fps))
    # Command latency queue (models real RTSP + WiFi + servo latency)
    cmd_queue: deque[tuple[float, float]] = deque([(50.0, 0.0)] * max(0, latency_frames))
    act_steer_deg = 0.0

    run_dir: Path | None = None
    rec: Recorder | None = None
    if record:
        run_dir = make_run_dir(out_base)
        rec = Recorder(run_dir, fps, save_original=True, save_overlay=True)

    traj: list[tuple[float, float, bool]] = []
    wheels: list[float] = []
    abs_errs: list[float] = []
    off_track_frames = 0
    stopped_frames = 0
    lap_completed = False
    frames_run = 0

    try:
        for idx in range(max_frames):
            t = idx * dt
            frame = cam.render(track, x, y, heading)
            c_frame = pipe.crop(frame)
            if rec is not None:
                rec.write_original(c_frame.frame)

            res = pipe.step(c_frame, t)
            cmd = res.command
            wheels.append(cmd.wheel)
            if rec is not None:
                rec.log(t, idx, cmd.wheel, cmd.speed, True)
                rec.write_overlay(res.overlay)

            # Delayed actuation (mimics real car RTSP + UDP + servo lag)
            cmd_queue.append((cmd.wheel, cmd.speed))
            eff_wheel, eff_speed = cmd_queue.popleft()

            # Map Speed % through real CarConfig throttle bytes (including realistic motor deadzone)
            t_byte = speed_to_byte(cfg.car, eff_speed)
            byte_above_stop = max(0, t_byte - cfg.car.throttle_stop_byte)
            # Deadzone: motor barely moves below byte_above_stop <= 7 (~byte 135)
            if eff_speed <= 0.0 or byte_above_stop <= 6:
                v_px_s = 0.0
                stopped_frames += 1
            else:
                # Reference byte_above_stop = 42 (byte 170) -> ~max_speed_px_s
                v_px_s = max_speed_px_s * ((byte_above_stop - 6.0) / 36.0)
                v_px_s = max(0.0, min(v_px_s, max_speed_px_s * 1.4))

            # Servo dynamics (smooth mechanical wheel response)
            # max_steer_left_deg: a car that turns less to the left than to the right
            if steer_curve is not None:
                # measured real steering: Wheel % -> wheel angle, not a straight line
                # (the real car: weak left, straight around Wheel ~30 %)
                cw, ca = zip(*steer_curve)
                target_steer_deg = float(np.interp(eff_wheel, cw, ca)) + steering_bias_deg
            else:
                lock = max_steer_deg if (eff_wheel >= 50.0 or max_steer_left_deg is None) else max_steer_left_deg
                target_steer_deg = ((eff_wheel - 50.0) / 50.0) * lock + steering_bias_deg
            act_steer_deg += 0.55 * (target_steer_deg - act_steer_deg)

            # Bicycle model update
            if v_px_s > 0.0:
                steer_rad = math.radians(act_steer_deg)
                omega = (v_px_s / wheelbase_px) * math.tan(steer_rad)
                heading += omega * dt
                x += v_px_s * math.sin(heading) * dt
                y -= v_px_s * math.cos(heading) * dt

            # Track progress & off-track check
            _, lat_err, cur_s = track.project(x, y)
            ds = cur_s - prev_s
            if ds < -0.5 * track.total_len:
                ds += track.total_len
            elif ds > 0.5 * track.total_len:
                ds -= track.total_len
            unwrapped_s += ds
            prev_s = cur_s

            on_track = abs(lat_err) <= track.half_road + 6.0
            if not on_track:
                off_track_frames += 1
            abs_errs.append(abs(lat_err))
            traj.append((x, y, on_track))
            frames_run = idx + 1

            # Abort if car wandered completely off the map
            th, tw = track.world_bgr.shape[:2]
            if not (20 <= x <= tw - 20 and 20 <= y <= th - 20):
                break

            if unwrapped_s >= track.total_len:
                lap_completed = True
                if stop_on_lap:
                    break

            if show:
                mm = _draw_minimap(track, traj, x, y, heading, target_h=480)
                ov_big = cv2.resize(res.overlay, (640, int(round(res.overlay.shape[0] * 1.6))), interpolation=cv2.INTER_NEAREST)
                # Pad overlay vertically to match minimap height
                canvas = np.zeros((mm.shape[0], mm.shape[1] + ov_big.shape[1], 3), dtype=np.uint8)
                canvas[:, :mm.shape[1]] = mm
                y_off = (mm.shape[0] - ov_big.shape[0]) // 2
                canvas[y_off:y_off + ov_big.shape[0], mm.shape[1]:] = ov_big
                pct = 100.0 * max(0.0, unwrapped_s) / track.total_len
                cv2.putText(canvas, f"Track: {preset} | Lap: {pct:.1f}% | Err: {lat_err:+.0f}px | Off: {off_track_frames}",
                            (mm.shape[1] + 12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.imshow("mobilcar Whiteboard Sim (q = quit)", canvas)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        if rec is not None:
            rec.close()
        if show:
            cv2.destroyAllWindows()

    ws = np.asarray(wheels, dtype=float)
    dw = np.abs(np.diff(ws)) if len(ws) > 1 else np.array([0.0])
    sim_res = SimResult(
        track_name=preset,
        lap_completed=lap_completed,
        progress_pct=min(100.0, 100.0 * max(0.0, unwrapped_s) / track.total_len),
        elapsed_s=frames_run * dt,
        frames=frames_run,
        off_track_frames=off_track_frames,
        off_track_pct=100.0 * off_track_frames / max(frames_run, 1),
        mean_abs_err_px=float(np.mean(abs_errs)) if abs_errs else 0.0,
        max_abs_err_px=float(np.max(abs_errs)) if abs_errs else 0.0,
        mean_dwheel=float(np.mean(dw)),
        wheel_sat_pct=float(100.0 * np.mean((ws <= 5.0) | (ws >= 95.0))) if len(ws) else 0.0,
        jumps_ge_15=int(np.sum(dw >= 15.0)),
        stopped_frames=stopped_frames,
        trajectory=traj,
    )
    return sim_res, run_dir
