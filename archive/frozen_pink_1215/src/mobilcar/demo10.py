"""Demo 10 — Standalone Metric 3-Tier Center-Keeping & Anti-Drunk Lane Algorithm.

Built purely as a new, self-contained module on top of the measured car & camera
calibration without modifying any existing modules or demos.

Core design:
  1. Strict 3-Tier Metric Perception (calibrated ground metres via fisheye map):
       Tier 1 (CENTER):   Dashed center line (primary guide; keeps car centered).
       Tier 2 (EDGES):    Both solid lane shoulders -> exact metric midpoint.
       Tier 3 (ONE_EDGE): Single solid shoulder ONLY when side identity is known
                          with high certainty (odometry edge continuity, unambiguous
                          centerline continuity, or 2-frame fresh confirmation) ->
                          sticks at a fixed metric half-lane offset from that edge.
       Fallback:          Odometry-propagated memory -> safe stop & resume (REQ-10/11/22/26).
  2. Dual-Frame ("דו-פריימים") Stability & Visual Odometry:
       - Two-frame ground feature tracking (GroundMotionMeter) estimates real-time
         vehicle motion (dx, dy, yaw) and adapts the speed scale automatically to
         battery/surface variations (0.05..0.16 m/s).
       - Two-frame consistency confirmation blocks 1-frame detector jumps, cue
         flickers, and sudden direction reversals.
  3. Anti-Drunk Center-Keeping Trajectory Controller + Turn Slowdown ("האטה בפניות"):
       - Latency-compensated bicycle-model pose prediction (0.53 s real delay).
       - Multi-stage metric trajectory optimization minimizing:
           center-line distance^2 + heading misalignment^2 (kills weaving!)
           + wheel-over-edge safety barrier + steering change penalty,
         followed by continuous sub-grid steering refinement.
       - Proactive & in-turn slowdown: cruises cleanly on straights, slows down
         before and during bends (using real-car-safe duty modulation in tight turns
         so the motor never stalls below its deadzone).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

from .config import Config, DEFAULT_CONFIG_PATH, _apply, derive_steer_curve
from .controller import (
    AVOID_NONE,
    CURVE_LEFT,
    CURVE_RIGHT,
    LOST,
    STOPPED,
    STRAIGHT,
    TRACKING,
    Command,
    Plan,
)
from .lane_detector import (
    CENTER,
    EDGES,
    LOST as DET_LOST,
    MEMORY as DET_MEMORY,
    ONE_EDGE,
    Blob,
    Detection,
    LaneDetector,
    build_dash_polyline,
    chain_border_fragments,
    closest_on_polyline,
    fit_path,
    polyline_arc_lengths,
    trace_blob_polyline,
)
from .obstacle_detector import ObstacleDetector
from .odometry import GroundMotionMeter
from .overlay import draw_overlay
from .pipeline import Cropped, StepResult
from .roi import Roi, crop_row

DT = 0.04  # rollout time step (s)


# ------------------------------------------------------------------ config
@dataclass
class Demo10Config:
    """All tunable parameters of the Demo 10 algorithm."""

    # --- calibrated ground geometry (metres, rear-axle origin: x fwd, y left) ---
    latency_s: float = 0.53
    wheelbase_m: float = 0.044
    track_m: float = 0.027
    half_lane_m: float = 0.048
    px_per_m_side: float = 1100.0
    px_per_m_fwd: float = 1590.0
    bottom_ahead_m: float = 0.044
    ground_fwd: list = field(default_factory=list)
    ground_left: list = field(default_factory=list)
    bird_x: list = field(default_factory=list)
    bird_y: list = field(default_factory=list)

    # --- speed & turn slowdown ("האטה בפניות") ---
    speed_straight: float = 53.0       # Speed % on a straight
    speed_curve: float = 50.0          # Speed % in moderate curves (above motor deadzone)
    speed_sharp_duty: float = 0.72     # duty cycle at speed_curve in tight turns (<1 pulses on/off)
    pulse_period_s: float = 0.20       # short PWM period for smooth real-car slowdown
    dead_pct: float = 40.0             # motor stall threshold (Speed %)
    mps_at_50: float = 0.125           # nominal m/s at Speed 50%
    bend_slow_start_deg: float = 14.0  # upcoming bend (deg) that begins slowing
    bend_sharp_deg: float = 38.0       # upcoming bend (deg) that triggers sharp-turn slowdown
    steer_sharp_deg: float = 11.0      # active steering angle (deg) that keeps turn slow
    turn_lookahead_m: float = 0.34     # how far ahead along the path to measure upcoming bend

    # --- 3-tier metric perception ---
    min_border_bird_px: float = 80.0   # accept shorter curved borders (vs 130) for robust Tier 2/3
    min_border_len_m: float = 0.06     # minimum metric border arc length
    dash_trust_m: float = 0.14         # keep raw dashes intact up to here; blend/extend past with edges
    edge_join_m: float = 0.024         # max gap to extend center along matched edge
    pair_width_min_frac: float = 0.65  # min pair width / (2 * half_lane_m)
    pair_width_max_frac: float = 1.42  # max pair width / (2 * half_lane_m)
    pair_spread_max_m: float = 0.036   # max width variation along paired borders
    certain_edge_gate_m: float = 0.022 # max distance to odometry edge memory for certain Tier 3
    certain_edge_margin_m: float = 0.022  # min advantage over opposite side to be "certain"
    certain_center_gate_m: float = 0.020  # max distance to centerline memory for Tier 3
    edge_memory_s: float = 1.0         # how long left/right edge identity is trusted in odo frame
    jump_gate_m: float = 0.030         # near mismatch above this needs 2-frame confirmation
    jump_check_m: float = 0.11         # near arc length used for mismatch check
    confirm_match_m: float = 0.018     # 2nd frame must match 1st candidate within this

    # --- dual-frame ("דו-פריימים") odometry & temporal fusion ---
    visual_odometry: bool = True       # enable 2-frame GroundMotionMeter
    adapt_speed: bool = True           # adapt speed scale from 2-frame visual odometry
    speed_ratio_min: float = 0.38
    speed_ratio_max: float = 1.45
    fusion_window_s: float = 0.36      # short window of agreeing lines fused in odo frame
    fusion_gate_m: float = 0.016       # near agreement gate for fusion

    # --- anti-drunk center-keeping trajectory controller ---
    plan_lock_scale: float = 0.92      # planner counts on this share of full lock (maps to full lock)
    angle_steps: int = 15              # stage-0 grid resolution
    stage_s: list = field(default_factory=lambda: [0.20, 0.56, 1.28])
    stage_steps: list = field(default_factory=lambda: [9, 7, 5])
    horizon_s: float = 3.2
    extend_m: float = 0.10             # arc extension past seen line
    extend_k_max: float = 11.0
    extend_weight: float = 0.08        # gentle guidance from arc extension
    eval_point_frac: float = 0.55      # point on car evaluated for center tracking
    center_weight: float = 3.0         # STRONG center-keeping cost on straights/normal curves (m^-2)
    center_weight_sharp: float = 0.55  # relaxed center weight in physically tight hairpins (>40 deg)
    heading_weight: float = 0.0022     # heading-alignment damping (kills drunk weaving!)
    edge_weight: float = 75.0          # wheel-past-edge penalty
    peak_weight: float = 90.0          # deepest wheel penetration penalty
    wheel_margin_m: float = 0.007      # safety buffer inside each lane edge
    change_weight: float = 2.6         # penalize steering jumps from last command
    stage_change_weight: float = 0.8   # penalize kinks between rollout stages
    refine_half_span_deg: float = 2.4  # continuous sub-grid refinement window around best angle
    refine_steps: int = 9
    wheel_rate_deg_s: float = 155.0    # smooth steering slew limit (deg/s)
    straight_deadband_deg: float = 0.8 # kills straight micro-jitter
    flip_guard_deg: float = 3.5        # require 2 frames before flipping across 0 when turning >= this

    # --- line-lost safety (REQ-10/11/22/26) ---
    memory_s: float = 1.5
    resume_frames: int = 3


def load_demo10_config(path: str | Path) -> tuple[Config, Demo10Config]:
    """Load a Demo 10 JSON config without modifying src/mobilcar/config.py."""
    base = Config()
    if DEFAULT_CONFIG_PATH.exists():
        with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
            base_data = json.load(f)
        for name, vals in base_data.items():
            if hasattr(base, name):
                _apply(getattr(base, name), vals, name)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    d10_data = data.get("demo10", {})
    for name, vals in data.items():
        if name == "demo10":
            continue
        if not hasattr(base, name):
            raise KeyError(f"Unknown config section '{name}'")
        _apply(getattr(base, name), vals, name)

    d10 = Demo10Config()
    known = {f.name for f in fields(Demo10Config)}
    for k, v in d10_data.items():
        if k not in known:
            raise KeyError(f"Unknown config key 'demo10.{k}'")
        setattr(d10, k, v)
    return base, d10


# ------------------------------------------------------------------ metric geometry
def _cubic(a: np.ndarray, b: np.ndarray, coef) -> np.ndarray:
    terms = [a ** i * b ** j for i in range(4) for j in range(4) if i + j <= 3]
    return np.asarray(coef, float) @ np.vstack(terms)


class GroundMap:
    """Calibrated mapping between bird's-eye pixels and car ground metres (x fwd, y left)."""

    def __init__(self, cfg: Demo10Config, bird_w: int, bird_h: int):
        self.cfg = cfg
        self.w = bird_w
        self.h = bird_h

    def bird_to_car(self, pts: np.ndarray) -> np.ndarray:
        c = self.cfg
        p = np.asarray(pts, float).reshape(-1, 2)
        if len(p) == 0:
            return np.zeros((0, 2), float)
        if c.ground_fwd and c.ground_left:
            a, b = p[:, 0] / self.w - 0.5, 1.0 - p[:, 1] / self.h
            return np.column_stack([_cubic(a, b, c.ground_fwd), _cubic(a, b, c.ground_left)])
        fwd = (self.h - p[:, 1]) / c.px_per_m_fwd + c.bottom_ahead_m
        left = -(p[:, 0] - self.w / 2.0) / c.px_per_m_side
        return np.column_stack([fwd, left])

    def car_to_bird(self, pts: np.ndarray) -> np.ndarray:
        c = self.cfg
        p = np.asarray(pts, float).reshape(-1, 2)
        if len(p) == 0:
            return np.zeros((0, 2), float)
        if c.bird_x and c.bird_y:
            a, b = p[:, 0] / 0.5, p[:, 1] / 0.2
            return np.column_stack([_cubic(a, b, c.bird_x), _cubic(a, b, c.bird_y)])
        x = self.w / 2.0 - p[:, 1] * c.px_per_m_side
        y = self.h - (p[:, 0] - c.bottom_ahead_m) * c.px_per_m_fwd
        return np.column_stack([x, y])


def _arc_lengths(pts: np.ndarray) -> np.ndarray:
    if len(pts) <= 1:
        return np.zeros(len(pts), float)
    d = np.diff(pts, axis=0)
    return np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])


def _densify_m(pts: np.ndarray, step: float = 0.01) -> np.ndarray:
    p = np.asarray(pts, float).reshape(-1, 2)
    if len(p) < 2:
        return p
    d = np.diff(p, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    keep = np.concatenate([[True], L > 1e-4])
    p = p[keep]
    if len(p) < 2:
        return p
    s = _arc_lengths(p)
    total = float(s[-1])
    if total < 1e-4:
        return p
    ss = np.arange(0.0, total + 1e-9, step)
    if total - ss[-1] > 0.2 * step:
        ss = np.append(ss, total)
    return np.column_stack([np.interp(ss, s, p[:, 0]), np.interp(ss, s, p[:, 1])])


def _extend_arc_m(pts: np.ndarray, length: float, k_max: float, tail: float = 0.06) -> np.ndarray:
    if len(pts) < 2 or length <= 0.0:
        return pts
    d = np.diff(pts, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    s = np.concatenate([[0.0], np.cumsum(L)])
    if s[-1] < 0.01:
        return pts
    i0 = min(int(np.searchsorted(s, max(0.0, s[-1] - tail))), len(pts) - 2)
    hd = np.unwrap(np.arctan2(d[i0:, 1], d[i0:, 0]))
    span = float(s[-1] - s[i0])
    k = float((hd[-1] - hd[0]) / span) if (len(hd) >= 2 and span > 0.02) else 0.0
    k = float(np.clip(k, -k_max, k_max)) if k_max > 0.0 else 0.0
    th = float(hd[-1])
    step = 0.01
    x, y = float(pts[-1, 0]), float(pts[-1, 1])
    out = []
    for _ in range(max(1, int(length / step))):
        th += k * step
        x += step * math.cos(th)
        y += step * math.sin(th)
        out.append((x, y))
    return np.vstack([pts, np.asarray(out, float)])


def _offset_left_m(pts: np.ndarray, d_left: float) -> np.ndarray:
    """Shift a metric polyline (x fwd, y left) perpendicularly to its left (+d_left) or right (-d_left).
    Filters self-intersection loops on the inside of tight hairpins."""
    q = _densify_m(pts, step=0.008)
    if len(q) < 2:
        return q
    if len(q) >= 5:
        k = np.ones(5) / 5.0
        sm = q.copy()
        sm[2:-2, 0] = np.convolve(q[:, 0], k, mode="valid")
        sm[2:-2, 1] = np.convolve(q[:, 1], k, mode="valid")
        q = sm
    tng = np.gradient(q, axis=0)
    n = np.hypot(tng[:, 0], tng[:, 1])
    n[n < 1e-9] = 1.0
    nrm = np.column_stack([-tng[:, 1], tng[:, 0]]) / n[:, None]
    off = q + d_left * nrm
    if abs(d_left) > 1e-4 and len(off) >= 4:
        dm = np.sqrt(((off[:, None, :] - q[None, :, :]) ** 2).sum(-1)).min(axis=1)
        ok = dm >= 0.78 * abs(d_left)
        if ok.sum() >= 2:
            off = off[ok]
    return _densify_m(off, step=0.01)


def _signed_offset_m(query: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed perpendicular distance from query (M,2) to ref (N,2) in car frame (+ = left of ref)."""
    q = np.asarray(query, float)
    r = np.asarray(ref, float)
    if len(r) < 2 or len(q) == 0:
        z = np.zeros(len(q), float)
        return z, q.copy(), z
    d2 = ((q[:, None, :] - r[None, :, :]) ** 2).sum(-1)
    j = d2.argmin(axis=1)
    closest = r[j]
    tng = np.gradient(r, axis=0)
    n = np.hypot(tng[:, 0], tng[:, 1])
    n[n < 1e-9] = 1.0
    tx, ty = tng[j, 0] / n[j], tng[j, 1] / n[j]
    diff = q - closest
    # left normal of (tx, ty) in (x_fwd, y_left) is (-ty, tx)
    signed = diff[:, 0] * (-ty) + diff[:, 1] * tx
    s_ref = _arc_lengths(r)[j]
    return signed, closest, s_ref


def _near_mismatch_m(a: np.ndarray, b: np.ndarray, near_m: float = 0.11) -> float:
    qa = _densify_m(a, step=0.01)
    qb = _densify_m(b, step=0.01)
    if len(qa) == 0 or len(qb) == 0:
        return 1.0
    s = _arc_lengths(qa)
    sub = qa[s <= near_m]
    if len(sub) == 0:
        sub = qa[:2]
    d = np.sqrt(((sub[:, None, :] - qb[None, :, :]) ** 2).sum(-1)).min(axis=1)
    return float(np.median(d))


def _midpoint_metric(left_m: np.ndarray, right_m: np.ndarray, half_lane_m: float) -> np.ndarray:
    """Exact metric midpoint polyline halfway between left_m and right_m, continuing
    smoothly along whichever border extends nearer or farther."""
    lp = _densify_m(left_m, step=0.01)
    rp = _densify_m(right_m, step=0.01)
    if len(lp) < 2 and len(rp) < 2:
        return np.zeros((0, 2), float)
    if len(lp) < 2:
        return _offset_left_m(rp, +half_lane_m)
    if len(rp) < 2:
        return _offset_left_m(lp, -half_lane_m)

    sl = float(_arc_lengths(lp)[-1])
    sr = float(_arc_lengths(rp)[-1])
    if sl >= sr:
        base, other, shift = lp, rp, -half_lane_m
    else:
        base, other, shift = rp, lp, +half_lane_m

    dd = np.sqrt(((base[:, None, :] - other[None, :, :]) ** 2).sum(-1))
    jj = dd.argmin(axis=1)
    dists = dd[np.arange(len(base)), jj]
    min_w, max_w = 0.55 * 2.0 * half_lane_m, 1.50 * 2.0 * half_lane_m
    valid = (jj > 0) & (jj < len(other) - 1) & (dists >= min_w) & (dists <= max_w)
    if int(valid.sum()) < 2:
        valid = (dists >= min_w) & (dists <= max_w)
    if int(valid.sum()) < 2:
        return _offset_left_m(base, shift)

    idx = np.flatnonzero(valid)
    i0, i1 = int(idx[0]), int(idx[-1])
    mids = 0.5 * (base[idx] + other[jj[idx]])
    base_sh = _offset_left_m(base, shift)
    if len(base_sh) != len(base):
        base_sh = np.column_stack([
            np.interp(np.linspace(0, 1, len(base)), np.linspace(0, 1, len(base_sh)), base_sh[:, 0]),
            np.interp(np.linspace(0, 1, len(base)), np.linspace(0, 1, len(base_sh)), base_sh[:, 1]),
        ])
    prefix = [base_sh[k] + (mids[0] - base_sh[i0]) for k in range(i0)] if i0 > 0 else []
    suffix = [base_sh[k] + (mids[-1] - base_sh[i1]) for k in range(i1 + 1, len(base))] if i1 < len(base) - 1 else []
    out = np.asarray(prefix + list(mids) + suffix, float)
    return _densify_m(out, step=0.01)


def _to_frame(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    d = np.asarray(pts, float).reshape(-1, 2) - np.array([x, y])
    ct, st = math.cos(th), math.sin(th)
    return np.column_stack([d[:, 0] * ct + d[:, 1] * st, -d[:, 0] * st + d[:, 1] * ct])


def _from_frame(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    p = np.asarray(pts, float).reshape(-1, 2)
    ct, st = math.cos(th), math.sin(th)
    return np.column_stack([x + p[:, 0] * ct - p[:, 1] * st, y + p[:, 0] * st + p[:, 1] * ct])


def _orient_near_to_far(pts_m: np.ndarray) -> np.ndarray:
    """Ensure a metric polyline starts at the end closest to the car (0, 0)."""
    if len(pts_m) < 2:
        return pts_m
    d0 = float(np.hypot(pts_m[0, 0], pts_m[0, 1]))
    d1 = float(np.hypot(pts_m[-1, 0], pts_m[-1, 1]))
    return pts_m[::-1] if d1 < d0 else pts_m


# ------------------------------------------------------------------ Stage 1: Metric 3-Tier Detector
@dataclass
class MetricBorder:
    bird_pts: np.ndarray
    pts_m: np.ndarray
    arc_m: float
    y_top: int
    y_bot: int


@dataclass
class TierDetection:
    source: str                      # CENTER, EDGES, ONE_EDGE, LOST
    path_m: np.ndarray | None        # centerline in car frame (metres)
    left_m: np.ndarray | None = None
    right_m: np.ndarray | None = None
    dash_count: int = 0
    confidence: float = 1.0
    needs_2frame: bool = False
    white_mask: np.ndarray | None = None
    edge_mask: np.ndarray | None = None
    visible_top: int = 0


class Demo10Detector:
    """Metric 3-Tier lane detector:
       1. CENTER   (dashed center line, extended past far faint dashes with matched edges)
       2. EDGES    (both solid shoulders paired in METRES -> exact metric midpoint)
       3. ONE_EDGE (single solid shoulder ONLY when side is known with certainty)
    """

    def __init__(self, cfg: Config, d10: Demo10Config, gmap: GroundMap):
        self.cfg = cfg.detector
        self.d10 = d10
        self.gmap = gmap
        self.w = gmap.w
        self.h = gmap.h
        # Reuse existing mask/blob extractor cleanly without modifying it
        self._base = LaneDetector(cfg.detector, self.w, self.h)
        self.half_lane_m = float(d10.half_lane_m)
        self._prev_bird_center: np.ndarray | None = None
        self._prev_source: str | None = None
        self._missed: int = 0

    def reset(self) -> None:
        self._base.reset()
        self.half_lane_m = float(self.d10.half_lane_m)
        self._prev_bird_center = None
        self._prev_source = None
        self._missed = 0

    def _extract_borders_and_dashes(
        self, bird_bgr: np.ndarray, visible_top: int
    ) -> tuple[list[MetricBorder], list[Blob], np.ndarray, np.ndarray]:
        c = self.cfg
        d10 = self.d10
        self._base.visible_top = int(visible_top)
        white, edge = self._base.masks(bird_bgr)
        if visible_top > 0:
            white[:visible_top] = 0
            edge[:visible_top] = 0

        if not c.dark_lines and c.road_check and not self._base.is_dark_road(bird_bgr):
            return [], [], white, edge

        if c.dark_lines and c.max_mask_blobs > 0:
            n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
            n_blobs = int(np.sum(cc_stats[1:, cv2.CC_STAT_AREA] >= 6)) if n_cc > 1 else 0
            if n_blobs > c.max_mask_blobs:
                return [], [], white, edge

        cross_rows = (edge > 0).mean(axis=1) > 0.35
        edge_clean = edge.copy() if np.any(cross_rows) else edge
        if np.any(cross_rows):
            edge_clean[cross_rows] = 0

        edge_blobs, edge_labels = self._base._blobs(edge_clean)
        min_border_px = min(float(c.solid_min_length_px), float(d10.min_border_bird_px))
        # Never treat short center dashes as borders
        min_border_px = max(min_border_px, float(c.dash_max_length_px) + 8.0)

        solid_ids: set[int] = set()
        raw_borders: list[tuple[np.ndarray, int, int, int]] = []  # (pts, y_top, y_bot, blob_id)
        for i, b in enumerate(edge_blobs, start=1):
            if b is None or b.thickness > c.line_max_thickness_px or b.angle > c.solid_max_angle_deg:
                continue
            if b.length >= min_border_px:
                b_pts = trace_blob_polyline(b.xs, b.ys, step_px=16.0)
                if len(b_pts) >= 2:
                    solid_ids.add(i)
                    raw_borders.append((b_pts, int(b.ys.min()), int(b.ys.max()), i))

        # Chain broken border pieces around tight curves
        if raw_borders and c.extend_along_borders:
            frags, frag_ids = [], []
            border_of_frag: dict[int, int] = {}
            for i, b in enumerate(edge_blobs, start=1):
                if b is None or b.length < 15.0 or b.thickness > c.line_max_thickness_px:
                    continue
                frags.append((b.xs.astype(float), b.ys.astype(float)))
                frag_ids.append(i)
            for bi, (_, _, _, bid) in enumerate(raw_borders):
                if bid in frag_ids:
                    border_of_frag[frag_ids.index(bid)] = bi
            if frags:
                absorbed: set[int] = set()
                order = sorted(range(len(raw_borders)), key=lambda j: -raw_borders[j][2])
                chained = list(raw_borders)
                for j in order:
                    if j in absorbed:
                        continue
                    pts, yt, yb, bid = chained[j]
                    own = {k for k, bi in border_of_frag.items() if bi == j}
                    used = set(own)
                    ext = chain_border_fragments(pts, frags, used)
                    if len(ext) > len(pts):
                        yt = int(min(yt, float(np.min(ext[:, 1]))))
                        chained[j] = (ext, yt, yb, bid)
                    for k in used - own:
                        solid_ids.add(frag_ids[k])
                        if k in border_of_frag:
                            absorbed.add(border_of_frag[k])
                        border_of_frag[k] = j
                raw_borders = [b for j, b in enumerate(chained) if j not in absorbed]

        border_mask = None
        if raw_borders:
            border_mask = np.zeros_like(edge_clean)
            for i in solid_ids:
                b = edge_blobs[i - 1]
                if b is not None:
                    border_mask[b.ys, b.xs] = 1

        borders: list[MetricBorder] = []
        for b_pts, yt, yb, _ in raw_borders:
            m_pts = _densify_m(_orient_near_to_far(self.gmap.bird_to_car(b_pts)), step=0.01)
            arc = float(_arc_lengths(m_pts)[-1]) if len(m_pts) >= 2 else 0.0
            if len(m_pts) >= 2 and arc >= d10.min_border_len_m:
                borders.append(MetricBorder(b_pts, m_pts, arc, yt, yb))

        # Extract candidate dashes (excluding solid borders)
        tracking = self._prev_bird_center is not None and self._missed <= 3
        center_prior = tracking and self._prev_source == CENTER
        seed_gate = float(c.center_gate_px) if center_prior else max(self.w / 3.0, 2.4 * c.half_lane_px)
        near_row = 0.66 * self.h if c.dark_lines else 0.45 * self.h

        white_blobs, _ = self._base._blobs(white)
        cand_dashes: list[Blob] = []
        seed_flags: list[bool] = []
        for b in white_blobs:
            if b is None:
                continue
            if (
                b.length > c.dash_max_length_px
                or b.width > c.dash_max_width_frac * self.w
                or b.thickness > c.line_max_thickness_px
                or b.length < 1.45 * max(b.width, 1.0)
            ):
                continue
            if edge_labels[int(b.cy), int(b.cx)] in solid_ids:
                continue
            if center_prior and self._prev_bird_center is not None:
                _, d_pt, _ = closest_on_polyline(np.array([[b.cx, b.cy]]), self._prev_bird_center)
                in_gate = float(d_pt[0]) <= seed_gate
            else:
                in_gate = abs(b.cx - self.w / 2.0) <= seed_gate
            in_seed = in_gate and b.angle <= c.dash_max_angle_deg and b.cy >= near_row
            cand_dashes.append(b)
            seed_flags.append(in_seed)

        max_gap = 135.0 if c.dark_lines else 165.0
        exp_fn = (
            (lambda y: float(np.interp(y, self._prev_bird_center[::-1, 1], self._prev_bird_center[::-1, 0])))
            if (center_prior and self._prev_bird_center is not None and len(self._prev_bird_center) >= 2)
            else (lambda _y: self.w / 2.0)
        )
        dashes = LaneDetector.best_chain(
            cand_dashes,
            max_gap=max_gap,
            expected_fn=exp_fn,
            seed_mask=seed_flags,
            border_mask=border_mask,
        )
        if len(dashes) == 1 and (c.dark_lines or not tracking or dashes[0].cx < 14.0 or dashes[0].cx > self.w - 14.0):
            dashes = []

        return borders, dashes, white, edge

    def _match_borders_to_center_m(
        self, borders: list[MetricBorder], cen_m: np.ndarray
    ) -> tuple[MetricBorder | None, MetricBorder | None]:
        hl = self.half_lane_m
        min_d, max_d = 0.52 * hl, 1.55 * hl
        left_b = right_b = None
        left_err = right_err = float("inf")
        s_max = float(_arc_lengths(cen_m)[-1])
        for b in borders:
            sd, _, s_ref = _signed_offset_m(b.pts_m, cen_m)
            ov = (s_ref > 0.005) & (s_ref < max(s_max - 0.005, 0.01))
            if int(ov.sum()) < 2:
                ov = np.abs(sd) <= 1.75 * hl
            if int(ov.sum()) < 2:
                continue
            sd_ov = sd[ov]
            # in car (x_fwd, y_left): left border has POSITIVE signed offset, right has NEGATIVE
            d_med = float(np.median(sd_ov[: max(2, len(sd_ov) // 2 + 1)]))
            if min_d <= d_med <= max_d and float(np.mean(sd_ov > 0.004)) >= 0.80:
                err = abs(d_med - hl)
                if err < left_err:
                    left_err, left_b = err, b
            elif -max_d <= d_med <= -min_d and float(np.mean(sd_ov < -0.004)) >= 0.80:
                err = abs(d_med + hl)
                if err < right_err:
                    right_err, right_b = err, b
        return left_b, right_b

    def _short_dash_is_broken_edge(
        self, cen_m: np.ndarray, borders: list[MetricBorder]
    ) -> tuple[MetricBorder, str] | None:
        hl = self.half_lane_m
        near_any = False
        far_hint = None
        for b in borders:
            sd, _, _ = _signed_offset_m(cen_m, b.pts_m)
            d_med = float(np.median(np.abs(sd)))
            if d_med <= 1.42 * hl:
                near_any = True
            elif 1.55 * hl <= d_med <= 2.9 * hl and far_hint is None:
                # if cen_m lies to the right of border b (negative sd), b is the LEFT border
                side = "left" if float(np.median(sd)) < 0.0 else "right"
                far_hint = (b, side)
        return None if near_any else far_hint

    def _extend_center_with_edges_m(
        self, cen_m: np.ndarray, left_b: MetricBorder | None, right_b: MetricBorder | None
    ) -> np.ndarray:
        """Keep measured dashes intact up to dash_trust_m; extend farther with metric edges."""
        d10 = self.d10
        cen = _densify_m(cen_m, step=0.01)
        if len(cen) < 2:
            return cen

        edge_cands: list[np.ndarray] = []
        if left_b is not None and right_b is not None:
            mid = _midpoint_metric(left_b.pts_m, right_b.pts_m, self.half_lane_m)
            if len(mid) >= 2:
                edge_cands.append(mid)
        if left_b is not None:
            q = _offset_left_m(left_b.pts_m, -self.half_lane_m)
            if len(q) >= 2:
                edge_cands.append(q)
        if right_b is not None:
            q = _offset_left_m(right_b.pts_m, +self.half_lane_m)
            if len(q) >= 2:
                edge_cands.append(q)
        if not edge_cands:
            return cen

        L = _arc_lengths(cen)
        # Keep near dashes up to dash_trust_m if edges continue further cleanly
        near = cen[L <= d10.dash_trust_m] if (d10.dash_trust_m > 0.0 and L[-1] > d10.dash_trust_m) else cen
        if len(near) < 2:
            near = cen[:2]

        best_ext = cen
        best_len = float(L[-1])
        for q in edge_cands:
            # First try joining from end of `near` (replaces unreliable far dashes with crisp edges)
            for anchor in (near, cen):
                d = np.hypot(q[:, 0] - anchor[-1, 0], q[:, 1] - anchor[-1, 1])
                j = int(np.argmin(d))
                if d[j] > d10.edge_join_m or j >= len(q) - 2:
                    continue
                tail = q[j + 1 :]
                # Smoothly stitch tail onto anchor[-1]
                shift = anchor[-1] - q[j]
                st = _arc_lengths(np.vstack([q[j : j + 1], tail]))[1:]
                w = np.clip(1.0 - st / 0.06, 0.0, 1.0)[:, None]
                cand = np.vstack([anchor, tail + w * shift])
                cand_len = float(_arc_lengths(cand)[-1])
                if anchor is near and cand_len >= float(L[-1]) - 0.015:
                    if cand_len > best_len or anchor is near:
                        best_ext, best_len = cand, max(best_len, cand_len)
                        break
                elif cand_len > best_len + 0.015:
                    best_ext, best_len = cand, cand_len
        return _densify_m(best_ext, step=0.01)

    def _find_both_edges_m(
        self, borders: list[MetricBorder], mem_now: np.ndarray | None
    ) -> tuple[MetricBorder, MetricBorder, np.ndarray, float] | None:
        """TIER 2: Find the best (left, right) border pair in CALIBRATED METRES."""
        d10 = self.d10
        hl = self.half_lane_m
        nom_w = 2.0 * hl
        min_w = d10.pair_width_min_frac * nom_w
        max_w = d10.pair_width_max_frac * nom_w
        best = None  # (score, left_b, right_b, mid_m, w_med)

        for i, bi in enumerate(borders):
            for j, bj in enumerate(borders):
                if i == j:
                    continue
                # bi = left edge, bj = right edge -> bj lies to the RIGHT of bi (negative signed offset)
                sd, _, s_ref = _signed_offset_m(bj.pts_m, bi.pts_m)
                s_max = float(_arc_lengths(bi.pts_m)[-1])
                ov = (s_ref > 0.005) & (s_ref < max(s_max - 0.005, 0.01))
                if int(ov.sum()) < 3:
                    ov = np.ones(len(sd), dtype=bool)
                sd_ov = sd[ov]
                if len(sd_ov) < 3 or float(np.mean(sd_ov < -0.008)) < 0.85:
                    continue
                widths = -sd_ov
                w_med = float(np.median(widths))
                if not (min_w <= w_med <= max_w):
                    continue
                spread = float(np.percentile(widths, 90) - np.percentile(widths, 10))
                if spread > d10.pair_spread_max_m:
                    continue
                mid_m = _midpoint_metric(bi.pts_m, bj.pts_m, hl)
                if len(mid_m) < 2:
                    continue

                if mem_now is not None:
                    mm = _near_mismatch_m(mid_m, mem_now, d10.jump_check_m)
                    # Reject false pairs formed across an inter-lane gap or adjacent track loop
                    if mm > d10.jump_gate_m:
                        continue
                    score = mm + 0.35 * abs(w_med - nom_w) - 0.04 * min(float(_arc_lengths(mid_m)[-1]), 0.40)
                else:
                    # Fresh start: require at least one border near the car and prefer bracketing it
                    if min(float(bi.pts_m[0, 0]), float(bj.pts_m[0, 0])) > 0.16:
                        continue
                    yl = float(bi.pts_m[0, 1])
                    yr = float(bj.pts_m[0, 1])
                    brackets = -0.04 if (yl >= -0.01 and yr <= 0.01) else 0.0
                    score = abs(float(mid_m[0, 1])) + 0.35 * abs(w_med - nom_w) + brackets
                if best is None or score < best[0]:
                    best = (score, bi, bj, mid_m, w_med)
        return None if best is None else (best[1], best[2], best[3], best[4])

    def _find_certain_single_edge_m(
        self,
        borders: list[MetricBorder],
        mem_now: np.ndarray | None,
        prev_left_now: np.ndarray | None,
        prev_right_now: np.ndarray | None,
        far_edge_hint: tuple[MetricBorder, str] | None,
    ) -> tuple[MetricBorder, str, np.ndarray, float, bool] | None:
        """TIER 3: Stick to a single shoulder ONLY when its side is known with certainty."""
        d10 = self.d10
        hl = self.half_lane_m
        usable = [b for b in borders if b.arc_m >= max(d10.min_border_len_m, 0.075)]
        if not usable:
            return None

        # --- Certainty A: Direct match to odometry-propagated left/right edge memory ---
        if prev_left_now is not None or prev_right_now is not None:
            best_a = None  # (err, border, side)
            for b in usable:
                dl = _near_mismatch_m(b.pts_m, prev_left_now, d10.jump_check_m) if prev_left_now is not None else 1.0
                dr = _near_mismatch_m(b.pts_m, prev_right_now, d10.jump_check_m) if prev_right_now is not None else 1.0
                if dl <= d10.certain_edge_gate_m and (prev_right_now is None or dr - dl >= d10.certain_edge_margin_m):
                    if best_a is None or dl < best_a[0]:
                        best_a = (dl, b, "left")
                elif dr <= d10.certain_edge_gate_m and (prev_left_now is None or dl - dr >= d10.certain_edge_margin_m):
                    if best_a is None or dr < best_a[0]:
                        best_a = (dr, b, "right")
            if best_a is not None:
                _, b, side = best_a
                path_m = _offset_left_m(b.pts_m, -hl if side == "left" else +hl)
                if len(path_m) >= 2:
                    return b, side, path_m, 0.92, False

        # --- Certainty B: Unambiguous match to remembered centerline ---
        if mem_now is not None:
            best_b = None  # (err, border, side, path_m)
            for b in usable:
                as_left = _offset_left_m(b.pts_m, -hl)
                as_right = _offset_left_m(b.pts_m, +hl)
                ml = _near_mismatch_m(as_left, mem_now, d10.jump_check_m)
                mr = _near_mismatch_m(as_right, mem_now, d10.jump_check_m)
                mc = _near_mismatch_m(b.pts_m, mem_now, d10.jump_check_m)
                if ml <= d10.certain_center_gate_m and min(mr, mc) - ml >= d10.certain_edge_margin_m:
                    if best_b is None or ml < best_b[0]:
                        best_b = (ml, b, "left", as_left)
                elif mr <= d10.certain_center_gate_m and min(ml, mc) - mr >= d10.certain_edge_margin_m:
                    if best_b is None or mr < best_b[0]:
                        best_b = (mr, b, "right", as_right)
            if best_b is not None:
                _, b, side, path_m = best_b
                if len(path_m) >= 2:
                    return b, side, path_m, 0.88, False

        # --- Certainty B2: Hint from rejected broken far edge ---
        if far_edge_hint is not None:
            b, side = far_edge_hint
            path_m = _offset_left_m(b.pts_m, -hl if side == "left" else +hl)
            if len(path_m) >= 2:
                return b, side, path_m, 0.85, False

        # --- Certainty C: Fresh start (no memory) -> only accept clear near border + 2-frame confirm ---
        if mem_now is None:
            cands = [b for b in usable if b.arc_m >= 0.11 and 0.015 <= abs(float(b.pts_m[0, 1])) <= 0.088]
            if cands:
                b = min(cands, key=lambda q: abs(abs(float(q.pts_m[0, 1])) - hl))
                side = "left" if float(b.pts_m[0, 1]) > 0.0 else "right"
                path_m = _offset_left_m(b.pts_m, -hl if side == "left" else +hl)
                if len(path_m) >= 2:
                    return b, side, path_m, 0.78, True

        return None

    def detect(
        self,
        bird_bgr: np.ndarray,
        visible_top: int,
        mem_now: np.ndarray | None,
        prev_left_now: np.ndarray | None,
        prev_right_now: np.ndarray | None,
    ) -> TierDetection:
        borders, dashes, white, edge = self._extract_borders_and_dashes(bird_bgr, visible_top)
        far_edge_hint = None

        # ---------------- TIER 1: CENTER LINE ----------------
        if dashes:
            dash_bird = build_dash_polyline(dashes, self.h, step_px=16.0)
            if len(dash_bird) >= 2:
                cen_m = _densify_m(_orient_near_to_far(self.gmap.bird_to_car(dash_bird)), step=0.01)
                reject = len(cen_m) < 2
                if not reject and len(dashes) <= 2 and borders:
                    far_edge_hint = self._short_dash_is_broken_edge(cen_m, borders)
                    reject = far_edge_hint is not None
                if not reject:
                    lb, rb = self._match_borders_to_center_m(borders, cen_m)
                    if lb is not None and rb is not None:
                        sd_lr, _, _ = _signed_offset_m(rb.pts_m, lb.pts_m)
                        w_ok = -sd_lr[(-sd_lr >= 0.06) & (-sd_lr <= 0.14)]
                        if len(w_ok) >= 2:
                            hw = 0.5 * float(np.median(w_ok))
                            if 0.036 <= hw <= 0.064:
                                self.half_lane_m += 0.08 * (hw - self.half_lane_m)
                    full_m = self._extend_center_with_edges_m(cen_m, lb, rb)
                    # If Tier 1 disagrees sharply with memory, let Tier 2/3 try first before jumping
                    if mem_now is None or _near_mismatch_m(full_m, mem_now, self.d10.jump_check_m) <= self.d10.jump_gate_m:
                        self._prev_bird_center = self.gmap.car_to_bird(full_m)
                        self._prev_source = CENTER
                        self._missed = 0
                        return TierDetection(
                            source=CENTER,
                            path_m=full_m,
                            left_m=None if lb is None else lb.pts_m,
                            right_m=None if rb is None else rb.pts_m,
                            dash_count=len(dashes),
                            confidence=1.0,
                            white_mask=white,
                            edge_mask=edge,
                            visible_top=visible_top,
                        )

        # ---------------- TIER 2: BOTH EDGES (MIDPOINT) ----------------
        if len(borders) >= 2:
            pair = self._find_both_edges_m(borders, mem_now)
            if pair is not None:
                lb, rb, mid_m, w_med = pair
                hw = 0.5 * w_med
                if 0.036 <= hw <= 0.064:
                    self.half_lane_m += 0.08 * (hw - self.half_lane_m)
                self._prev_bird_center = self.gmap.car_to_bird(mid_m)
                self._prev_source = EDGES
                self._missed = 0
                return TierDetection(
                    source=EDGES,
                    path_m=mid_m,
                    left_m=lb.pts_m,
                    right_m=rb.pts_m,
                    dash_count=0,
                    confidence=0.98,
                    white_mask=white,
                    edge_mask=edge,
                    visible_top=visible_top,
                )

        # ---------------- TIER 3: SINGLE CERTAIN EDGE ----------------
        if borders:
            single = self._find_certain_single_edge_m(
                borders, mem_now, prev_left_now, prev_right_now, far_edge_hint
            )
            if single is not None:
                b, side, path_m, conf, needs_2f = single
                self._prev_bird_center = self.gmap.car_to_bird(path_m)
                self._prev_source = ONE_EDGE
                self._missed = 0
                return TierDetection(
                    source=ONE_EDGE,
                    path_m=path_m,
                    left_m=b.pts_m if side == "left" else None,
                    right_m=b.pts_m if side == "right" else None,
                    dash_count=0,
                    confidence=conf,
                    needs_2frame=needs_2f,
                    white_mask=white,
                    edge_mask=edge,
                    visible_top=visible_top,
                )

        # ---------------- NO CERTAIN CUE ----------------
        self._missed += 1
        return TierDetection(
            source=DET_LOST,
            path_m=None,
            white_mask=white,
            edge_mask=edge,
            visible_top=visible_top,
            confidence=0.0,
        )


# ------------------------------------------------------------------ Stage 2 & 3: Controller
@dataclass
class _MemPath:
    pts_odo: np.ndarray
    t: float


class Demo10Controller:
    """Anti-drunk, center-keeping metric trajectory controller with dual-frame
    visual odometry, 2-frame glitch/flip confirmation, and proactive turn slowdown."""

    GRID_RES = 0.0025
    GRID_X0, GRID_Y0 = -0.10, -0.40
    GRID_NX, GRID_NY = 320, 320

    def __init__(self, cfg: Config, d10: Demo10Config, gmap: GroundMap):
        self.full = cfg
        self.d10 = d10
        self.gmap = gmap
        self.w = gmap.w
        self.h = gmap.h

        curve = cfg.controller.steer_curve or [[0.0, -16.3], [50.0, 0.0], [100.0, 20.1]]
        self._cw = np.array([float(p[0]) for p in curve])
        self._ca = np.array([float(p[1]) for p in curve])
        self.cmd_left_lock = float(-self._ca[0])
        self.cmd_right_lock = float(self._ca[-1])
        k = float(d10.plan_lock_scale)
        self.left_lock = self.cmd_left_lock * k
        self.right_lock = self.cmd_right_lock * k

        self._stage_grids = self._build_stage_grids()
        self.reset()

    def _build_stage_grids(self) -> list[np.ndarray]:
        out = []
        for n in [self.d10.angle_steps] + [int(v) for v in self.d10.stage_steps]:
            n = max(3, int(n))
            out.append(
                np.unique(
                    np.concatenate([
                        np.linspace(-self.left_lock, 0.0, n // 2 + 1),
                        np.linspace(0.0, self.right_lock, n // 2 + 1),
                    ])
                )
            )
        return out

    def reset(self) -> None:
        self.last_wheel: float = 50.0
        self.last_speed: float = 0.0
        self.last_angle: float = 0.0
        self.last_t: float | None = None
        self.t_start: float | None = None
        self.odo = np.zeros(3, float)
        self.odo_t: float | None = None
        self.cmd_hist: list[tuple[float, float, float]] = []  # (t, angle_deg, v_mps)

        # Odometry-frame memories (center + left/right edges)
        self.mem_center: _MemPath | None = None
        self.mem_left: _MemPath | None = None
        self.mem_right: _MemPath | None = None
        self.hist_lines: list[tuple[float, np.ndarray]] = []
        self.pending_jump: tuple[float, np.ndarray] | None = None  # 2-frame jump confirmation

        # Dual-frame visual odometry & speed adaptation
        self.motion_sample: tuple[float, float, float, float] | None = None
        self.speed_ratios: list[tuple[float, float]] = []
        self.speed_ratio: float = 1.0

        # Anti-drunk flip guard (2-frame sign change confirmation)
        self._flip_pending_dir: int = 0
        self._flip_pending_count: int = 0

        # Safety stop / resume
        self.lost_since: float | None = None
        self.stopped: bool = False
        self.good_frames: int = 0
        self.half_lane_m: float = float(self.d10.half_lane_m)

        # Telemetry
        self.last_bend_deg: float = 0.0
        self.last_turn_sev: float = 0.0
        self.last_path_m: np.ndarray | None = None

    # ------------------------------------------------------------------ conversions
    def angle_to_wheel(self, deg: float) -> float:
        deg = float(np.clip(deg, -self.left_lock, self.right_lock))
        if deg < 0.0:
            cmd_deg = deg * (self.cmd_left_lock / max(self.left_lock, 1e-6))
        else:
            cmd_deg = deg * (self.cmd_right_lock / max(self.right_lock, 1e-6))
        return float(np.clip(np.interp(cmd_deg, self._ca, self._cw), 0.0, 100.0))

    def nominal_speed_mps(self, speed_pct: float) -> float:
        d = self.d10
        if speed_pct <= d.dead_pct:
            return 0.0
        return d.mps_at_50 * min(1.8, (speed_pct - d.dead_pct) / max(50.0 - d.dead_pct, 1e-6))

    def speed_mps(self, speed_pct: float) -> float:
        return self.speed_ratio * self.nominal_speed_mps(speed_pct)

    # ------------------------------------------------------------------ dual-frame odometry
    def observe_ground_motion(self, motion, t: float) -> None:
        d = self.d10
        self.motion_sample = None
        self.speed_ratios = [(ti, r) for ti, r in self.speed_ratios if t - ti <= 1.6]
        if motion is None or self.odo_t is None:
            return
        dx, dy, yaw, dt = motion
        if abs((t - self.odo_t) - dt) > 0.03:
            return
        self.motion_sample = (t, dx, dy, yaw)
        if not d.adapt_speed:
            return
        # Compare measured speed against the command that ACTED at time t (issued latency_s ago)
        t_issued = t - d.latency_s
        v_nom_acted = None
        for ti, _, v_cmd in reversed(self.cmd_hist):
            if ti <= t_issued:
                v_nom_acted = v_cmd / max(self.speed_ratio, 1e-6)
                break
        if v_nom_acted is not None and v_nom_acted >= 0.045:
            # Only learn motor speed ratio during steady, non-pulsing, near-straight cruising
            near_cmds = [(a, v) for ti, a, v in self.cmd_hist if t_issued - 0.35 <= ti <= t_issued + 0.12]
            if near_cmds:
                vs_win = [v for _, v in near_cmds]
                as_win = [abs(a) for a, _ in near_cmds]
                if min(vs_win) >= 0.04 and (max(vs_win) - min(vs_win)) <= 0.015 and max(as_win) <= 7.0:
                    v_meas = dx / max(dt, 1e-3)
                    if 0.025 <= v_meas <= 0.30:
                        ratio = float(np.clip(v_meas / v_nom_acted, d.speed_ratio_min, d.speed_ratio_max))
                        self.speed_ratios.append((t, ratio))
                        if len(self.speed_ratios) >= 5:
                            med = float(np.median([r for _, r in self.speed_ratios]))
                            self.speed_ratio += 0.15 * (med - self.speed_ratio)

    @staticmethod
    def _step(pose: np.ndarray, deg: float, v: float, dt: float, wb: float) -> np.ndarray:
        x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
        dth = -v * math.tan(math.radians(deg)) / wb * dt  # +deg = right = clockwise
        thm = th + 0.5 * dth
        return np.array([x + v * dt * math.cos(thm), y + v * dt * math.sin(thm), th + dth], float)

    def _advance_odo(self, t: float) -> None:
        d = self.d10
        if self.odo_t is None:
            self.odo_t = t
            return
        t0, t1 = self.odo_t, t
        if t1 <= t0:
            return
        if self.motion_sample is not None and abs(self.motion_sample[0] - t) < 1e-4:
            _, dx, dy, yaw = self.motion_sample
            self.odo[:2] = _from_frame(np.array([[dx, dy]]), self.odo)[0]
            self.odo[2] += yaw
            self.odo_t = t
            return
        acts = [(ti + d.latency_s, a, v) for ti, a, v in self.cmd_hist]
        cur_a, cur_v = 0.0, 0.0
        for ta, a, v in acts:
            if ta <= t0:
                cur_a, cur_v = a, v
        bounds = [t0] + [ta for ta, _, _ in acts if t0 < ta < t1] + [t1]
        for a0, b0 in zip(bounds[:-1], bounds[1:]):
            for ta, a, v in acts:
                if ta <= a0:
                    cur_a, cur_v = a, v
            n = max(1, int(math.ceil((b0 - a0) / 0.02)))
            for _ in range(n):
                self.odo = self._step(self.odo, cur_a, cur_v, (b0 - a0) / n, d.wheelbase_m)
        self.odo_t = t1

    def _predict_pose(self, t: float) -> np.ndarray:
        """Car pose in current car frame when a command issued at `t` reaches the wheels."""
        d = self.d10
        pose = np.zeros(3, float)
        t_end = t + d.latency_s
        acts = [(ti + d.latency_s, a, v) for ti, a, v in self.cmd_hist]
        cur_a, cur_v = 0.0, 0.0
        for ta, a, v in acts:
            if ta <= t:
                cur_a, cur_v = a, v
        bounds = [t] + [ta for ta, _, _ in acts if t < ta < t_end] + [t_end]
        for a0, b0 in zip(bounds[:-1], bounds[1:]):
            for ta, a, v in acts:
                if ta <= a0:
                    cur_a, cur_v = a, v
            n = max(1, int(math.ceil((b0 - a0) / 0.02)))
            for _ in range(n):
                pose = self._step(pose, cur_a, cur_v, (b0 - a0) / n, d.wheelbase_m)
        return pose

    # ------------------------------------------------------------------ memories for detector
    def current_memories(self, t: float) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return (mem_center_now, mem_left_now, mem_right_now) in current car frame."""
        self._advance_odo(t)
        pose_now = self.odo
        d = self.d10
        mc = _to_frame(self.mem_center.pts_odo, pose_now) if (
            self.mem_center is not None and t - self.mem_center.t <= d.memory_s
        ) else None
        ml = _to_frame(self.mem_left.pts_odo, pose_now) if (
            self.mem_left is not None and t - self.mem_left.t <= d.edge_memory_s
        ) else None
        mr = _to_frame(self.mem_right.pts_odo, pose_now) if (
            self.mem_right is not None and t - self.mem_right.t <= d.edge_memory_s
        ) else None
        return mc, ml, mr

    # ------------------------------------------------------------------ 2-frame jump + fusion
    def _fuse_recent(self, seen_m: np.ndarray, pose_now: np.ndarray, t: float) -> np.ndarray:
        d = self.d10
        cur = _densify_m(seen_m, step=0.01)
        if len(cur) < 2:
            return seen_m
        cur_o = _from_frame(cur, pose_now)
        self.hist_lines = [(ti, q) for ti, q in self.hist_lines if t - ti <= d.fusion_window_s]
        self.hist_lines.append((t, cur_o))
        lines = [q for _, q in self.hist_lines if len(q) >= 2 and _near_mismatch_m(cur_o, q, 0.10) <= d.fusion_gate_m]
        if len(lines) <= 1:
            return seen_m
        tol = 2.0 * d.fusion_gate_m + 0.008
        confirmed = []
        for q in lines:
            ok = np.zeros(len(q), bool)
            for o in lines:
                if o is not q:
                    ok |= np.sqrt(((q[:, None, :] - o[None, :, :]) ** 2).sum(-1)).min(axis=1) <= tol
            if ok.mean() >= 0.5:
                confirmed.append(q)
        base = max(confirmed or lines, key=len)
        out = base.copy()
        stacks = [[p] for p in base]
        for q in lines:
            if q is base:
                continue
            dm = np.sqrt(((base[:, None, :] - q[None, :, :]) ** 2).sum(-1))
            j = dm.argmin(axis=1)
            dmin = dm[np.arange(len(base)), j]
            inside = (j > 0) & (j < len(q) - 1) & (dmin <= tol)
            for i in np.flatnonzero(inside):
                stacks[i].append(q[j[i]])
        for i, st in enumerate(stacks):
            if len(st) >= 2:
                out[i] = np.median(np.asarray(st, float), axis=0)
        return _to_frame(out, pose_now)

    # ------------------------------------------------------------------ turn severity & slowdown
    def _measure_bend_ahead(self, path_m: np.ndarray) -> tuple[float, float, float]:
        """Measure (signed_bend_deg, abs_bend_deg, dist_m) along the upcoming path."""
        p = _densify_m(path_m, step=0.01)
        if len(p) < 4:
            return 0.0, 0.0, 0.5
        s = _arc_lengths(p)
        sub = p[s <= self.d10.turn_lookahead_m]
        if len(sub) < 4:
            sub = p
        d = np.diff(sub, axis=0)
        # Heading in car frame (+y left -> atan2(dy, dx), flip sign so + = right)
        hd = -np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
        h0 = float(hd[0])
        excursions = hd - h0
        # Stop at the first pronounced bend before an S-curve reverses it
        peak_i = 0
        for i, exc in enumerate(excursions):
            pk = float(excursions[peak_i])
            if abs(pk) >= 12.0 and (pk - float(exc)) * math.copysign(1.0, pk) >= 16.0:
                break
            if abs(float(exc)) > abs(pk):
                peak_i = i
        signed_bend = float(excursions[peak_i])
        # Also account for absolute heading away from straight ahead
        far_h = float(hd[peak_i])
        if abs(far_h) >= 22.0 and abs(far_h) > abs(signed_bend):
            signed_bend = far_h
        # Distance where bend begins (>10 deg change)
        dist_m = float(self.d10.turn_lookahead_m)
        s_sub = _arc_lengths(sub)
        for i, exc in enumerate(excursions):
            if abs(float(exc)) >= 10.0:
                dist_m = float(s_sub[i])
                break
        return signed_bend, abs(signed_bend), dist_m

    def _compute_speed(self, t: float, bend_abs_deg: float, dist_m: float, angle_deg: float) -> tuple[float, float]:
        """Return (speed_pct_to_send, effective_plan_v_mps) implementing proactive & in-turn slowdown."""
        d = self.d10
        raw_bend = float(np.clip(
            (bend_abs_deg - d.bend_slow_start_deg) / max(d.bend_sharp_deg - d.bend_slow_start_deg, 1e-6),
            0.0, 1.0,
        ))
        # Closeness factor: bends far ahead gently pre-brake; bends within 0.18 m get full slowdown
        closeness = float(np.clip(1.0 - max(0.0, dist_m - 0.14) / max(d.turn_lookahead_m - 0.14, 0.05), 0.25, 1.0))
        sev_bend = raw_bend * closeness
        sev_steer = float(np.clip((abs(angle_deg) - 4.5) / max(d.steer_sharp_deg - 4.5, 1e-6), 0.0, 1.0))
        sev = max(sev_bend, sev_steer)
        self.last_turn_sev = sev

        if sev < 0.22:
            spd = float(d.speed_straight)
            return spd, self.speed_mps(spd)
        if sev < 0.72 or d.speed_sharp_duty >= 0.99:
            frac = (sev - 0.22) / max(0.72 - 0.22, 1e-6)
            spd = float(d.speed_straight - frac * (d.speed_straight - d.speed_curve))
            return spd, self.speed_mps(spd)

        # Sharp turn slowdown: pulse speed_curve / 0 with short period so motor never stalls
        duty = float(np.clip(d.speed_sharp_duty, 0.35, 1.0))
        period = max(d.pulse_period_s, 0.08)
        on = (t % period) < duty * period
        v_eff = self.speed_mps(d.speed_curve) * (0.15 + 0.85 * duty)
        return (float(d.speed_curve) if on else 0.0), v_eff

    # ------------------------------------------------------------------ anti-drunk trajectory planner
    @staticmethod
    def _clip_from_car(path: np.ndarray) -> np.ndarray:
        if len(path) < 2:
            return path
        d = np.hypot(path[:, 0], path[:, 1])
        near = np.flatnonzero(d < 0.12)
        i0 = int(near[np.argmin(d[near])]) if len(near) else int(np.argmin(d))
        return path[i0:]

    def _build_fields(self, dense: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build distance map + path tangent (cos, sin) lookup fields in <0.5 ms."""
        r = self.GRID_RES
        img = np.full((self.GRID_NY, self.GRID_NX), 255, np.uint8)
        seg_id = np.zeros((self.GRID_NY, self.GRID_NX), np.int32)
        px = np.clip(np.round((dense[:, 0] - self.GRID_X0) / r).astype(np.int32), 0, self.GRID_NX - 1)
        py = np.clip(np.round((dense[:, 1] - self.GRID_Y0) / r).astype(np.int32), 0, self.GRID_NY - 1)
        cv2.polylines(img, [np.column_stack([px, py]).reshape(-1, 1, 2)], False, 0, 1)
        for k in range(len(px) - 1):
            cv2.line(seg_id, (int(px[k]), int(py[k])), (int(px[k + 1]), int(py[k + 1])), k + 1, 1)

        dmap, labels = cv2.distanceTransformWithLabels(img, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        dmap = dmap * r

        tng = np.diff(dense, axis=0)
        tn = np.hypot(tng[:, 0], tng[:, 1])
        tn[tn < 1e-9] = 1.0
        t_cos = (tng[:, 0] / tn).astype(np.float32)
        t_sin = (tng[:, 1] / tn).astype(np.float32)

        zeros_y, zeros_x = np.nonzero(img == 0)
        max_lbl = int(labels.max())
        lut_c = np.ones(max_lbl + 1, np.float32)
        lut_s = np.zeros(max_lbl + 1, np.float32)
        if len(zeros_x) > 0:
            s_idx = np.clip(seg_id[zeros_y, zeros_x] - 1, 0, len(t_cos) - 1)
            z_lbls = labels[zeros_y, zeros_x]
            lut_c[z_lbls] = t_cos[s_idx]
            lut_s[z_lbls] = t_sin[s_idx]
        return dmap.astype(np.float32), lut_c[labels], lut_s[labels]

    def _lookup_map(self, field: np.ndarray, x: np.ndarray, y: np.ndarray, border_val: float) -> np.ndarray:
        r = self.GRID_RES
        shp = np.shape(x)
        mx = ((np.asarray(x, np.float32) - self.GRID_X0) / r).reshape(-1, shp[-1] if len(shp) else 1)
        my = ((np.asarray(y, np.float32) - self.GRID_Y0) / r).reshape(mx.shape)
        out = cv2.remap(
            field, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val
        )
        return out.reshape(shp).astype(float)

    def _eval_rollouts(
        self,
        angs: list[np.ndarray],
        bounds: list[int],
        n: int,
        v: float,
        known: float,
        dmap: np.ndarray,
        tcos: np.ndarray,
        tsin: np.ndarray,
        cw_eff: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self.d10
        m = len(angs[0])
        ks = [-np.tan(np.radians(a)) / d.wheelbase_m for a in angs]
        wb, ht = d.wheelbase_m, 0.5 * d.track_m
        lim = max(self.half_lane_m - d.wheel_margin_m, 0.004)

        kstep = np.empty((n, m), float)
        st_idx = 0
        for i in range(n):
            while i >= bounds[st_idx]:
                st_idx += 1
            kstep[i] = ks[st_idx]

        dth = kstep * v * DT
        th = np.cumsum(dth, axis=0)
        thm = th - 0.5 * dth
        x = np.cumsum(v * DT * np.cos(thm), axis=0)
        y = np.cumsum(v * DT * np.sin(thm), axis=0)
        ct, st = np.cos(th), np.sin(th)
        mid = wb * d.eval_point_frac
        xs, ys = x + mid * ct, y + mid * st

        s_step = v * DT * (np.arange(n) + 1)
        w = np.where(s_step <= known, 1.0, np.where(s_step <= known + 0.8 * d.extend_m, d.extend_weight, 0.0))
        use = np.flatnonzero(w > 0.0)
        cost = np.zeros(m, float)
        peak = np.zeros(m, float)
        wsum = float(w[use].sum())
        if len(use):
            xu, yu, cu, su, wu = x[use], y[use], ct[use], st[use], w[use][:, None]
            px = [xs[use]]
            py = [ys[use]]
            for fa in (0.0, wb):
                for sd in (-ht, ht):
                    px.append(xu + fa * cu - sd * su)
                    py.append(yu + fa * su + sd * cu)
            dists = self._lookup_map(dmap, np.stack(px), np.stack(py), 0.25)  # (5, steps, rollouts)
            pen = np.maximum(dists[1:] - lim, 0.0)

            # Heading misalignment term: sin(theta_car - theta_path) = st * tcos - ct * tsin
            if d.heading_weight > 0.0:
                pc = self._lookup_map(tcos, xs[use], ys[use], 1.0)
                ps = self._lookup_map(tsin, xs[use], ys[use], 0.0)
                sin_err = su * pc - cu * ps
                # Also penalize pointing backward (dot < 0)
                dot_align = cu * pc + su * ps
                hd_cost = d.heading_weight * (sin_err ** 2 + np.maximum(0.0, -dot_align))
            else:
                hd_cost = 0.0

            step = cw_eff * (dists[0] ** 2) + hd_cost + d.edge_weight * (pen ** 2).sum(axis=0)
            cost = (wu * step).sum(axis=0)
            peak = pen.max(axis=(0, 1))

        cost /= max(wsum, 1e-9)
        cost += d.peak_weight * (peak ** 2)
        cost += d.change_weight * ((angs[0] - self.last_angle) / 15.0) ** 2 * 1e-4
        for a0, a1 in zip(angs[:-1], angs[1:]):
            cost += d.stage_change_weight * ((a1 - a0) / 15.0) ** 2 * 1e-4
        return cost, xs, ys

    def plan_trajectory(self, path_pred: np.ndarray, v_plan: float, abs_bend_deg: float = 0.0) -> tuple[float, np.ndarray]:
        d = self.d10
        known = float(_arc_lengths(path_pred)[-1]) if len(path_pred) >= 2 else 0.0
        dense = _densify_m(_extend_arc_m(path_pred, d.extend_m, d.extend_k_max), step=0.005)
        if len(dense) < 2:
            return self.last_angle, np.zeros((0, 2), float)
        dmap, tcos, tsin = self._build_fields(dense)
        # Keep strong center-keeping on straights/normal bends; relax gently in physically tight hairpins
        # so the car can safely use the inside margin when turn radius < R_min.
        sharp_blend = float(np.clip((abs_bend_deg - 25.0) / 35.0, 0.0, 1.0))
        cw_eff = d.center_weight * (1.0 - sharp_blend) + d.center_weight_sharp * sharp_blend

        v = max(v_plan, 0.035)
        n = int(round(d.horizon_s / DT))
        bounds = [int(round(b / DT)) for b in d.stage_s if 0.0 < b < d.horizon_s] + [n]
        grids = self._stage_grids[: len(bounds)]
        mesh = np.meshgrid(*grids, indexing="ij")
        angs = [g.ravel() for g in mesh]

        cost, xs, ys = self._eval_rollouts(angs, bounds, n, v, known, dmap, tcos, tsin, cw_eff)
        j = int(np.argmin(cost))
        best_a0 = float(angs[0][j])
        best_tail = [float(a[j]) for a in angs[1:]]

        # Continuous sub-grid refinement around best_a0 (eliminates discrete grid chatter!)
        if d.refine_steps >= 3 and d.refine_half_span_deg > 0.0:
            lo = max(-self.left_lock, best_a0 - d.refine_half_span_deg)
            hi = min(self.right_lock, best_a0 + d.refine_half_span_deg)
            fine0 = np.linspace(lo, hi, int(d.refine_steps))
            fine_angs = [fine0] + [np.full_like(fine0, val) for val in best_tail]
            fcost, fxs, fys = self._eval_rollouts(fine_angs, bounds, n, v, known, dmap, tcos, tsin, cw_eff)
            fj = int(np.argmin(fcost))
            if fcost[fj] <= cost[j]:
                best_a0 = float(fine0[fj])
                best_roll = np.column_stack([fxs[:, fj], fys[:, fj]])
            else:
                best_roll = np.column_stack([xs[:, j], ys[:, j]])
        else:
            best_roll = np.column_stack([xs[:, j], ys[:, j]])

        return best_a0, best_roll

    # ------------------------------------------------------------------ main update
    def update(self, tdet: TierDetection, t: float, half_lane_m: float) -> tuple[Command, Detection]:
        d = self.d10
        self.half_lane_m = float(half_lane_m)
        if self.t_start is None:
            self.t_start = t
        self._advance_odo(t)
        pose_now = self.odo.copy()

        mem_now = _to_frame(self.mem_center.pts_odo, pose_now) if (
            self.mem_center is not None and t - self.mem_center.t <= d.memory_s
        ) else None

        # --- Dual-frame confirmation for jumps or fresh single-edge ---
        seen = tdet.path_m
        confirmed_source = tdet.source
        if seen is not None:
            mm_mem = _near_mismatch_m(seen, mem_now, d.jump_check_m) if mem_now is not None else 0.0
            # Never jump to a completely different lane / adjacent loop while memory is fresh
            if mem_now is not None and mm_mem > d.jump_gate_m and (t - self.mem_center.t) < 0.85:
                seen = None
                self.pending_jump = None
            elif (mem_now is not None and mm_mem > d.jump_gate_m) or tdet.needs_2frame:
                seen_odo = _from_frame(seen, pose_now)
                if self.pending_jump is not None and (t - self.pending_jump[0]) <= 0.16:
                    prev_cand_now = _to_frame(self.pending_jump[1], pose_now)
                    if _near_mismatch_m(seen, prev_cand_now, d.jump_check_m) <= d.confirm_match_m:
                        self.pending_jump = None
                    else:
                        self.pending_jump = (t, seen_odo)
                        seen = None
                else:
                    self.pending_jump = (t, seen_odo)
                    seen = None
            else:
                self.pending_jump = None

        path_now = None
        state = TRACKING
        if seen is not None:
            fused = self._fuse_recent(seen, pose_now, t)
            path_now = fused
            self.mem_center = _MemPath(_from_frame(fused, pose_now), t)
            if tdet.left_m is not None and len(tdet.left_m) >= 2:
                self.mem_left = _MemPath(_from_frame(tdet.left_m, pose_now), t)
            if tdet.right_m is not None and len(tdet.right_m) >= 2:
                self.mem_right = _MemPath(_from_frame(tdet.right_m, pose_now), t)
            self.lost_since = None
        else:
            if self.lost_since is None:
                self.lost_since = t
            if mem_now is not None:
                path_now = mem_now
                state = LOST
                confirmed_source = DET_MEMORY
            else:
                self.stopped = True
                confirmed_source = DET_LOST

        self.last_path_m = path_now

        # Build Detection object for overlay compatibility
        det_ov = self._make_overlay_detection(tdet, confirmed_source, path_now)

        # Safety stop / REQ-26 resume
        if self.stopped:
            if seen is not None and confirmed_source in (CENTER, EDGES):
                self.good_frames += 1
                if self.good_frames >= d.resume_frames:
                    self.stopped = False
                    self.good_frames = 0
            else:
                self.good_frames = 0
            if self.stopped:
                cmd = self._emit(t, self.last_angle, 0.0, 0.0, STOPPED, None, None, None)
                return cmd, det_ov

        # Measure upcoming bend for proactive turn slowdown
        signed_bend, abs_bend, dist_m = self._measure_bend_ahead(path_now)
        self.last_bend_deg = signed_bend
        speed_cmd, v_plan = self._compute_speed(t, abs_bend, dist_m, self.last_angle)

        # Predict pose at t + latency_s and plan smooth center-keeping trajectory
        pose_pred = self._predict_pose(t)
        path_pred = self._clip_from_car(_to_frame(path_now, pose_pred))
        raw_angle, roll = self.plan_trajectory(path_pred, v_plan, abs_bend_deg=abs_bend)

        # Re-check speed with the new planned steering angle too
        speed_cmd, v_plan = self._compute_speed(t, abs_bend, dist_m, raw_angle)

        # Anti-drunk 2-frame direction-flip guard
        angle = self._apply_flip_guard(raw_angle)

        # Straight micro-deadband
        if abs(angle) < d.straight_deadband_deg and abs_bend < d.bend_slow_start_deg:
            angle = 0.0

        # Smooth physical steering rate limit
        dt = (t - self.last_t) if self.last_t is not None else DT
        if d.wheel_rate_deg_s > 0.0 and dt > 0.0:
            max_step = d.wheel_rate_deg_s * dt
            angle = float(np.clip(angle, self.last_angle - max_step, self.last_angle + max_step))

        look_bird = None
        roll_bird = None
        if len(roll):
            roll_now = _from_frame(roll, pose_pred)
            roll_bird = self.gmap.car_to_bird(roll_now)
            look_bird = tuple(roll_bird[min(len(roll_bird) - 1, len(roll_bird) // 2)])

        ahead = (
            STRAIGHT
            if abs_bend < d.bend_slow_start_deg
            else (CURVE_RIGHT if signed_bend > 0 else CURVE_LEFT)
        )
        plan_info = Plan(
            curve_deg=signed_bend,
            ahead=ahead,
            severity=self.last_turn_sev,
            curve_dist_frac=float(np.clip(dist_m / 0.5, 0.0, 1.0)),
            visible_frac=1.0,
            far_y=0.0,
            speed_plan=speed_cmd,
        )
        cmd = self._emit(t, angle, speed_cmd, v_plan, state, plan_info, look_bird, roll_bird)
        return cmd, det_ov

    def _apply_flip_guard(self, raw_angle: float) -> float:
        """Require 2 consecutive frames before flipping steering across 0 when turning."""
        d = self.d10
        if abs(self.last_angle) >= d.flip_guard_deg and raw_angle * self.last_angle < 0.0:
            req_dir = 1 if raw_angle > 0.0 else -1
            if self._flip_pending_dir == req_dir:
                self._flip_pending_count += 1
            else:
                self._flip_pending_dir = req_dir
                self._flip_pending_count = 1
            if self._flip_pending_count < 2:
                return 0.0  # ease to straight on frame 1; flip only if frame 2 agrees
            self._flip_pending_dir = 0
            self._flip_pending_count = 0
            return raw_angle
        self._flip_pending_dir = 0
        self._flip_pending_count = 0
        return raw_angle

    def _emit(
        self,
        t: float,
        angle: float,
        speed_cmd: float,
        v_plan: float,
        state: str,
        plan: Plan | None,
        look_bird,
        roll_bird,
    ) -> Command:
        wheel = self.angle_to_wheel(angle)
        self.last_angle = float(angle)
        self.last_wheel = float(wheel)
        self.last_speed = float(speed_cmd)
        self.last_t = t
        v_actual = self.speed_mps(speed_cmd) if speed_cmd > self.d10.dead_pct else 0.0
        self.cmd_hist.append((t, float(angle), float(v_actual)))
        keep = t - (self.d10.latency_s + 2.0)
        while len(self.cmd_hist) > 2 and self.cmd_hist[1][0] < keep:
            self.cmd_hist.pop(0)
        return Command(
            wheel=wheel,
            speed=speed_cmd,
            state=state,
            lookahead=look_bird,
            plan=plan,
            target_poly=None,
            avoid_state=AVOID_NONE,
            target_pts=roll_bird,
        )

    def _make_overlay_detection(
        self, tdet: TierDetection, source: str, path_now: np.ndarray | None
    ) -> Detection:
        path_bird = self.gmap.car_to_bird(path_now) if (path_now is not None and len(path_now) >= 2) else None
        left_bird = self.gmap.car_to_bird(tdet.left_m) if (tdet.left_m is not None and len(tdet.left_m) >= 2) else None
        right_bird = self.gmap.car_to_bird(tdet.right_m) if (tdet.right_m is not None and len(tdet.right_m) >= 2) else None

        poly = fit_path(path_bird[:, 0], path_bird[:, 1], self.h) if path_bird is not None else None
        l_poly = fit_path(left_bird[:, 0], left_bird[:, 1], self.h) if left_bird is not None else None
        r_poly = fit_path(right_bird[:, 0], right_bird[:, 1], self.h) if right_bird is not None else None
        support = int(np.clip(np.min(path_bird[:, 1]), 0, self.h - 1)) if path_bird is not None else self.h - 1
        hl_px = self.half_lane_m * self.d10.px_per_m_side

        return Detection(
            source=source,
            poly=poly,
            left_poly=l_poly,
            right_poly=r_poly,
            dash_count=tdet.dash_count,
            visible_top=tdet.visible_top,
            support_top=support,
            half_lane=hl_px,
            left_top=int(np.min(left_bird[:, 1])) if left_bird is not None else self.h - 1,
            right_top=int(np.min(right_bird[:, 1])) if right_bird is not None else self.h - 1,
            white_mask=tdet.white_mask,
            edge_mask=tdet.edge_mask,
            confidence=tdet.confidence,
            left_measured=left_bird is not None,
            right_measured=right_bird is not None,
            path_pts=path_bird,
            left_pts=left_bird,
            right_pts=right_bird,
        )


# ------------------------------------------------------------------ Pipeline wrapper
class Demo10Pipeline:
    """Drop-in pipeline interface (crop / step / render_result / redraw) using ONLY Demo 10."""

    def __init__(self, cfg: Config, d10: Demo10Config):
        self.cfg = cfg
        self.d10 = d10
        v, r = cfg.video, cfg.roi
        self.size = (v.work_width, v.work_height)
        self.y0 = crop_row(r, v.work_height)
        self.roi = Roi.cropped(r, *self.size)
        cfg.controller.steer_curve = derive_steer_curve(cfg)

        self.gmap = GroundMap(d10, r.bird_width, r.bird_height)
        self.detector = Demo10Detector(cfg, d10, self.gmap)
        self.controller = Demo10Controller(cfg, d10, self.gmap)
        self.ground_meter = GroundMotionMeter() if d10.visual_odometry else None
        half_corr = 0.5 * cfg.controller.vehicle_width_px + cfg.controller.obstacle_safety_margin_px
        self.obstacle_detector = ObstacleDetector(cfg.obstacle, vehicle_half_corridor_px=half_corr)
        self.last: StepResult | None = None

    def reset(self) -> None:
        self.detector.reset()
        self.controller.reset()
        if self.d10.visual_odometry:
            self.ground_meter = GroundMotionMeter()
        self.last = None

    def resize(self, frame: np.ndarray) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame

    def crop(self, frame: np.ndarray) -> Cropped:
        frame = self.resize(frame)
        return Cropped(frame[self.y0 :], self.y0)

    def _draw(self, c: Cropped, roi: Roi, det: Detection, cmd: Command, horizon: int, obstacles=None) -> np.ndarray:
        ov = draw_overlay(
            c.frame, roi, det, cmd, self.cfg.overlay.show_birdseye, horizon,
            ref_height=self.size[1], obstacles=obstacles,
        )
        # Subtle Demo 10 badge (cue tier + adapted speed ratio)
        tag = f"DEMO10 | cue:{det.source} v_k:{self.controller.speed_ratio:.2f} bend:{self.controller.last_bend_deg:+.0f}d"
        cv2.putText(ov, tag, (8, ov.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)
        return ov

    def step(self, frame: np.ndarray | Cropped, t: float, *, render: bool = True) -> StepResult:
        c = frame if isinstance(frame, Cropped) else self.crop(frame)
        roi = self.roi
        horizon = roi.find_horizon(c.frame)
        bird = roi.warp(c.frame, horizon)

        # Dual-frame visual odometry
        if self.ground_meter is not None:
            motion = self.ground_meter.update(c.frame, t, horizon, roi, self.gmap.bird_to_car)
            self.controller.observe_ground_motion(motion, t)

        # Get current odometry-frame memories for 3-tier metric perception
        mem_c, mem_l, mem_r = self.controller.current_memories(t)
        tdet = self.detector.detect(bird, roi.visible_top_bird(horizon), mem_c, mem_l, mem_r)
        cmd, det_ov = self.controller.update(tdet, t, self.detector.half_lane_m)
        obstacles = self.obstacle_detector.detect(c.frame, roi, det_ov, horizon) if self.cfg.obstacle.enabled else []
        over = self._draw(c, roi, det_ov, cmd, horizon, obstacles) if render else c.frame
        self.last = StepResult(c.frame, horizon, over, det_ov, cmd, c.y0, roi, obstacles)
        return self.last

    def render_result(self, result: StepResult) -> np.ndarray:
        result.overlay = self._draw(
            Cropped(result.frame, result.y0), result.roi or self.roi,
            result.detection, result.command, result.horizon_row, result.obstacles,
        )
        return result.overlay

    def redraw(self, frame: np.ndarray | Cropped, result: StepResult | None = None) -> np.ndarray:
        c = frame if isinstance(frame, Cropped) else self.crop(frame)
        res = self.last if result is None else result
        if res is None:
            return c.frame.copy()
        return self._draw(c, self.roi, res.detection, res.command, self.roi.find_horizon(c.frame), res.obstacles)
