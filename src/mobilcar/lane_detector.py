"""Lane detection on the bird's-eye image (REQ-04, REQ-05, REQ-06).

Unified detector supporting both:
  - Light track (whiteboard/paper) with dark or colored lines (`dark_lines=True`)
  - Dark/black track with bright lines (`dark_lines=False`)

Cue priority:
  1. "center"   - dashed center line (primary guide, curve-following chain)
  2. "edges"    - midpoint between the two solid outer lane borders
  3. "one_edge" - single solid border shifted inward by half a lane (turns)
  4. "memory"   - brief dropout, reuse previous path up to `memory_frames`
  5. "lost"     - no cue for longer; previous path kept only for overlay

Internal representation: ordered near->far polyline `path_pts` (N, 2) in
bird's-eye pixels, plus a near-arc polynomial `poly` for overlay/obstacle
compatibility.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import DetectorConfig

CENTER, EDGES, ONE_EDGE, MEMORY, LOST = "center", "edges", "one_edge", "memory", "lost"
TRACKING_SOURCES = (CENTER, EDGES, ONE_EDGE, MEMORY)


@dataclass
class Blob:
    xs: np.ndarray
    ys: np.ndarray
    length: float
    width: float
    angle: float                    # degrees from vertical (0 = pointing ahead)
    thickness: float                # area / length
    direction: tuple[float, float]  # unit vector along the blob
    cx: float
    cy: float


@dataclass
class _Border:
    pts: np.ndarray                 # ordered near -> far (N, 2) bird (x, y)
    poly: np.ndarray                # near-arc polynomial x = f(y)
    y_top: int
    y_bot: int
    length: float


@dataclass
class Detection:
    source: str                      # CENTER, EDGES, ONE_EDGE, MEMORY, LOST
    poly: np.ndarray | None          # center line x = polyval(poly, y)
    left_poly: np.ndarray | None = None
    right_poly: np.ndarray | None = None
    dash_count: int = 0
    visible_top: int = 0             # bird's-eye row where visible road ends
    support_top: int = 0             # farthest row with real line pixels
    half_lane: float = 140.0         # current center-to-edge distance (bird px)
    left_top: int = 0
    right_top: int = 0
    white_mask: np.ndarray | None = field(default=None, repr=False)
    edge_mask: np.ndarray | None = field(default=None, repr=False)
    confidence: float = 1.0
    left_measured: bool = False
    right_measured: bool = False
    outer_left_poly: np.ndarray | None = None
    outer_right_poly: np.ndarray | None = None
    path_pts: np.ndarray | None = field(default=None, repr=False)
    left_pts: np.ndarray | None = field(default=None, repr=False)
    right_pts: np.ndarray | None = field(default=None, repr=False)

    dash_pts: np.ndarray | None = field(default=None, repr=False)  # accepted dashes, before border refinement

    @property
    def found(self) -> bool:
        """True when the controller may drive normally on this path."""
        return self.poly is not None and self.source in TRACKING_SOURCES


def _pad2(poly: np.ndarray) -> np.ndarray:
    """Pad any degree 0..2 polynomial to [a, b, c]."""
    poly = np.asarray(poly, float)
    return np.concatenate([np.zeros(3 - len(poly)), poly])


# ------------------------------------------------------------------ polyline geometry helpers
def polyline_arc_lengths(pts: np.ndarray) -> np.ndarray:
    """Cumulative arc length along an (N, 2) polyline (s[0] = 0)."""
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=float)
    diffs = np.diff(pts, axis=0)
    return np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])


def _resample_polyline(ctrl: np.ndarray, step_px: float = 18.0) -> np.ndarray:
    """Resample an ordered (K, 2) polyline uniformly by arc length with light
    strictly-local smoothing so far points never affect near waypoints."""
    if len(ctrl) <= 1:
        return np.asarray(ctrl, dtype=float)
    clean = [ctrl[0]]
    for p in ctrl[1:]:
        if float(np.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1])) >= 4.0:
            clean.append(p)
    pts = np.asarray(clean, dtype=float)
    if len(pts) <= 1:
        return pts
    s = polyline_arc_lengths(pts)
    total = float(s[-1])
    if total < 4.0:
        return pts
    n_out = max(2, int(round(total / max(step_px, 4.0))) + 1)
    s_new = np.linspace(0.0, total, n_out)
    out = np.column_stack([np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])])
    if len(out) >= 3:
        for _ in range(2):
            sm = out.copy()
            sm[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
            out = sm
    return out


def build_dash_polyline(dashes: list[Blob], bird_h: int, step_px: float = 18.0) -> np.ndarray:
    """Build an ordered near->far polyline from chained dashes.
    Stops before any sharp >95 deg reversal so parallel return loops never contaminate the path."""
    if not dashes:
        return np.empty((0, 2), dtype=float)
    kept = [dashes[0]]
    prev_u: tuple[float, float] | None = None
    for b in dashes[1:]:
        dx, dy = b.cx - kept[-1].cx, b.cy - kept[-1].cy
        d = float(np.hypot(dx, dy))
        if d < 6.0:
            continue
        ux, uy = dx / d, dy / d
        if prev_u is not None and (ux * prev_u[0] + uy * prev_u[1]) < -0.10:
            break
        kept.append(b)
        prev_u = (ux, uy)

    centers = [[float(b.cx), float(b.cy)] for b in kept]
    if len(centers) >= 2:
        v0x, v0y = centers[1][0] - centers[0][0], centers[1][1] - centers[0][1]
        n0 = max(float(np.hypot(v0x, v0y)), 1e-6)
        ext0 = min(0.45 * kept[0].length, 24.0)
        near_tip = [centers[0][0] - ext0 * (v0x / n0), min(float(bird_h - 1), centers[0][1] - ext0 * (v0y / n0))]

        vkx, vky = centers[-1][0] - centers[-2][0], centers[-1][1] - centers[-2][1]
        nk = max(float(np.hypot(vkx, vky)), 1e-6)
        extk = min(0.45 * kept[-1].length, 24.0)
        far_tip = [centers[-1][0] + extk * (vkx / nk), max(0.0, centers[-1][1] + extk * (vky / nk))]
        ctrl = np.asarray([near_tip] + centers + [far_tip], dtype=float)
    else:
        b0 = kept[0]
        vx, vy = b0.direction
        if vy > 0:
            vx, vy = -vx, -vy
        half_l = max(0.5 * b0.length, 10.0)
        ctrl = np.asarray([
            [b0.cx - half_l * vx, min(float(bird_h - 1), b0.cy - half_l * vy)],
            [b0.cx + half_l * vx, max(0.0, b0.cy + half_l * vy)],
        ], dtype=float)
    return _resample_polyline(ctrl, step_px=step_px)


def poly_to_polyline(poly: np.ndarray, y_top: float, y_bot: float, step_px: float = 18.0) -> np.ndarray:
    """Sample a polynomial x = f(y) from near (y_bot) to far (y_top)."""
    if y_bot <= y_top + 2.0:
        x0 = float(np.polyval(poly, y_bot))
        return np.asarray([[x0, y_bot], [x0, max(0.0, y_bot - 20.0)]], dtype=float)
    ys = np.linspace(float(y_bot), float(y_top), max(4, int(round((y_bot - y_top) / 16.0)) + 1))
    return _resample_polyline(np.column_stack([np.polyval(poly, ys), ys]), step_px=step_px)


def closest_on_polyline(query_pts: np.ndarray, ref_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project query_pts (M, 2) onto piecewise-linear ref_pts (N, 2).
    Returns (closest_pts (M, 2), dists (M,), s_along_ref (M,))."""
    q = np.asarray(query_pts, dtype=float)
    r = np.asarray(ref_pts, dtype=float)
    if len(r) == 1:
        c = np.repeat(r, len(q), axis=0)
        d = np.hypot(q[:, 0] - r[0, 0], q[:, 1] - r[0, 1])
        return c, d, np.zeros(len(q), dtype=float)
    a = r[:-1]
    ab = r[1:] - a
    ab2 = np.sum(ab * ab, axis=1)
    ab2_safe = np.where(ab2 > 1e-9, ab2, 1.0)
    s_cum = polyline_arc_lengths(r)
    seg_len = np.sqrt(ab2)

    ap = q[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2_safe[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    diff = q[:, None, :] - proj
    dist2 = np.sum(diff * diff, axis=2)
    best_seg = np.argmin(dist2, axis=1)
    idx_m = np.arange(len(q))
    return proj[idx_m, best_seg], np.sqrt(dist2[idx_m, best_seg]), s_cum[best_seg] + t[idx_m, best_seg] * seg_len[best_seg]


def smooth_polyline(cand_pts: np.ndarray, prev_pts: np.ndarray, alpha: float) -> np.ndarray:
    """Light temporal perpendicular smoothing in waypoint space (keeps latest frame dominant)."""
    if len(cand_pts) < 2 or len(prev_pts) < 2 or alpha <= 0.0:
        return cand_pts
    closest, dists, _ = closest_on_polyline(cand_pts, prev_pts)
    out = cand_pts.copy()
    for i in range(len(out)):
        if dists[i] <= 42.0:
            w_dist = max(0.0, 1.0 - max(0.0, dists[i] - 26.0) / 16.0)
            beta = alpha * w_dist
            out[i] = (1.0 - beta) * out[i] + beta * closest[i]
    if len(out) >= 3:
        sm = out.copy()
        sm[1:-1] = 0.2 * out[:-2] + 0.6 * out[1:-1] + 0.2 * out[2:]
        out = sm
    return out


def polyline_sample_at_arc(pts: np.ndarray, s_target: float) -> tuple[float, float, float]:
    """Sample (x, y, heading_deg) at arc length s_target along near->far polyline.
    heading_deg = 0 straight up (-y), +90 right, -90 left."""
    p = np.asarray(pts, dtype=float)
    if len(p) == 0:
        return 0.0, 0.0, 0.0
    if len(p) == 1:
        return float(p[0, 0]), float(p[0, 1]), 0.0
    s = polyline_arc_lengths(p)
    total = float(s[-1])
    st = float(np.clip(s_target, 0.0, total))
    x = float(np.interp(st, s, p[:, 0]))
    y = float(np.interp(st, s, p[:, 1]))
    s0, s1 = max(0.0, st - 22.0), min(total, st + 22.0)
    if s1 - s0 < 1e-3:
        dx, dy = float(p[-1, 0] - p[0, 0]), float(p[-1, 1] - p[0, 1])
    else:
        dx = float(np.interp(s1, s, p[:, 0]) - np.interp(s0, s, p[:, 0]))
        dy = float(np.interp(s1, s, p[:, 1]) - np.interp(s0, s, p[:, 1]))
    return x, y, float(np.degrees(np.arctan2(dx, -dy)))


def polyline_at_car_dist(
    pts: np.ndarray, car_x: float, car_y: float, radius: float, s_start: float = 0.0
) -> tuple[float, float, float]:
    """Geometric Pure Pursuit circle intersection: first point forward along `pts`
    (from `s_start`) at Euclidean distance `radius` from `(car_x, car_y)`."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 2:
        return polyline_sample_at_arc(p, 0.0)
    s = polyline_arc_lengths(p)
    d = np.hypot(p[:, 0] - car_x, p[:, 1] - car_y)
    start_idx = min(max(int(np.searchsorted(s, s_start, side="left")), 0), len(p) - 1)
    if d[start_idx] >= radius:
        # Nearest point is already farther than `radius` (e.g. offset entering a sharp bend):
        # advance a full `radius` forward along the polyline so we aim INTO the turn.
        s_adv = min(float(s[-1]), float(s[start_idx]) + radius)
        return polyline_sample_at_arc(p, s_adv)
    for i in range(start_idx, len(p) - 1):
        if d[i + 1] >= radius:
            denom = max(float(d[i + 1] - d[i]), 1e-6)
            frac = float(np.clip((radius - d[i]) / denom, 0.0, 1.0))
            return polyline_sample_at_arc(p, float(s[i] + frac * (s[i + 1] - s[i])))
    return polyline_sample_at_arc(p, float(s[-1]))


def polyline_offset(pts: np.ndarray, lateral_px: float) -> np.ndarray:
    """Shift an (N, 2) near->far polyline perpendicularly by lateral_px (+ right, - left)."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 2 or abs(lateral_px) < 1e-6:
        return p.copy()
    tangents = np.zeros_like(p)
    tangents[0] = p[1] - p[0]
    tangents[-1] = p[-1] - p[-2]
    if len(p) > 2:
        tangents[1:-1] = p[2:] - p[:-2]
    norms = np.hypot(tangents[:, 0], tangents[:, 1])
    norms = np.where(norms > 1e-6, norms, 1.0)
    tx, ty = tangents[:, 0] / norms, tangents[:, 1] / norms
    return np.column_stack([p[:, 0] + lateral_px * (-ty), p[:, 1] + lateral_px * tx])


def trace_blob_polyline(xs: np.ndarray, ys: np.ndarray, step_px: float = 18.0) -> np.ndarray:
    """Trace an arbitrary curved solid border blob (straight, 90-deg, or 180-deg hairpin)
    into an ordered near->far polyline via local annular ridge marching."""
    n = len(xs)
    if n == 0:
        return np.empty((0, 2), dtype=float)
    if n == 1:
        return np.array([[float(xs[0]), float(ys[0])]], dtype=float)
    if n > 900:
        idx_sub = np.linspace(0, n - 1, 900, dtype=np.int32)
        px, py = xs[idx_sub].astype(np.float64), ys[idx_sub].astype(np.float64)
    else:
        px, py = xs.astype(np.float64), ys.astype(np.float64)
    m = len(px)
    y_max = float(np.max(py))
    near_mask = py >= y_max - 14.0
    if float(np.max(px[near_mask]) - np.min(px[near_mask])) > 36.0:
        i0 = int(np.argmax(py))
        d0 = np.hypot(px - px[i0], py - py[i0]) <= 18.0
        cx, cy = float(np.mean(px[d0])), float(np.mean(py[d0]))
    else:
        cx, cy = float(np.mean(px[near_mask])), float(np.mean(py[near_mask]))

    visited = np.zeros(m, dtype=bool)
    ctrl = [[cx, cy]]
    ux, uy, has_dir = 0.0, 0.0, False
    for _ in range(85):
        dx, dy = px - cx, py - cy
        d2 = dx * dx + dy * dy
        visited |= (d2 <= 18.0 * 18.0)
        ring = (~visited) & (d2 >= 14.0 * 14.0) & (d2 <= 44.0 * 44.0)
        if not np.any(ring):
            ring = (~visited) & (d2 >= 14.0 * 14.0) & (d2 <= 72.0 * 72.0)
            if not np.any(ring):
                break
        rx, ry, rd = dx[ring], dy[ring], np.sqrt(d2[ring])
        if has_dir:
            fwd = (rx * ux + ry * uy) / np.maximum(rd, 1e-6) >= 0.05
            if not np.any(fwd):
                break
            rx, ry, rd = rx[fwd], ry[fwd], rd[fwd]
        near_ring = rd <= float(np.min(rd)) + 18.0
        nx, ny = cx + float(np.mean(rx[near_ring])), cy + float(np.mean(ry[near_ring]))
        sx, sy = nx - cx, ny - cy
        sd = float(np.hypot(sx, sy))
        if sd < 4.0:
            break
        if has_dir:
            ntx, nty = 0.7 * (sx / sd) + 0.3 * ux, 0.7 * (sy / sd) + 0.3 * uy
            nm = max(float(np.hypot(ntx, nty)), 1e-6)
            ux, uy = ntx / nm, nty / nm
        else:
            ux, uy, has_dir = sx / sd, sy / sd, True
        cx, cy = nx, ny
        ctrl.append([cx, cy])
    return _resample_polyline(np.asarray(ctrl, dtype=float), step_px=step_px)


def signed_offset_to_polyline(
    query_pts: np.ndarray, ref_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed perpendicular distance from query_pts to near->far ref_pts (+ right, - left)."""
    closest, _, s_ref = closest_on_polyline(query_pts, ref_pts)
    p = np.asarray(ref_pts, dtype=float)
    s = polyline_arc_lengths(p)
    tangents = np.zeros_like(p)
    if len(p) >= 2:
        tangents[0] = p[1] - p[0]
        tangents[-1] = p[-1] - p[-2]
        if len(p) > 2:
            tangents[1:-1] = p[2:] - p[:-2]
    else:
        tangents[:] = [0.0, -1.0]
    norms = np.hypot(tangents[:, 0], tangents[:, 1])
    norms = np.where(norms > 1e-6, norms, 1.0)
    tx = np.interp(s_ref, s, tangents[:, 0] / norms)
    ty = np.interp(s_ref, s, tangents[:, 1] / norms)
    diff = np.asarray(query_pts, dtype=float) - closest
    signed = diff[:, 0] * (-ty) + diff[:, 1] * tx
    return signed, closest, s_ref


def midpoint_polyline(
    left_pts: np.ndarray, right_pts: np.ndarray, half_lane: float, step_px: float = 18.0
) -> np.ndarray:
    """Piecewise center polyline halfway between left_pts and right_pts, continuing
    seamlessly along whichever border extends closer or farther."""
    lp, rp = np.asarray(left_pts, dtype=float), np.asarray(right_pts, dtype=float)
    if len(lp) < 2 and len(rp) < 2:
        return np.empty((0, 2), dtype=float)
    if len(lp) < 2:
        return polyline_offset(rp, -half_lane)
    if len(rp) < 2:
        return polyline_offset(lp, +half_lane)
    min_w, max_w = 0.45 * 2.0 * half_lane, 1.65 * 2.0 * half_lane
    if float(polyline_arc_lengths(lp)[-1]) >= float(polyline_arc_lengths(rp)[-1]):
        base, other, sign_shift = lp, rp, +half_lane
    else:
        base, other, sign_shift = rp, lp, -half_lane
    closest_o, dists, s_o = closest_on_polyline(base, other)
    s_o_max = float(polyline_arc_lengths(other)[-1])
    in_ov = (s_o > 0.5) & (s_o < max(s_o_max - 0.5, 1.0))
    valid = in_ov & (dists >= min_w) & (dists <= max_w)
    if int(np.sum(valid)) < 2:
        valid = (dists >= min_w) & (dists <= max_w)
    if int(np.sum(valid)) < 2:
        return polyline_offset(base, sign_shift)
    valid_idx = np.where(valid)[0]
    i0, i1 = int(valid_idx[0]), int(valid_idx[-1])
    mids = 0.5 * (base[valid] + closest_o[valid])
    base_shifted = polyline_offset(base, sign_shift)
    prefix = [base_shifted[k] + (mids[0] - base_shifted[i0]) for k in range(i0)] if i0 > 0 else []
    suffix = [base_shifted[k] + (mids[-1] - base_shifted[i1]) for k in range(i1 + 1, len(base))] if i1 < len(base) - 1 else []
    return _resample_polyline(np.asarray(prefix + list(mids) + suffix, dtype=float), step_px=step_px)


def refine_center_with_borders(
    center_pts: np.ndarray,
    left_pts: np.ndarray | None,
    right_pts: np.ndarray | None,
    half_lane: float,
) -> np.ndarray:
    """Lightly stabilize dash-gap wobble using measured borders and keep center inside the lane."""
    pts = np.asarray(center_pts, dtype=float).copy()
    if len(pts) < 2 or left_pts is None or right_pts is None or len(left_pts) < 2 or len(right_pts) < 2:
        return pts
    l_cl, l_d, l_s = closest_on_polyline(pts, left_pts)
    r_cl, r_d, r_s = closest_on_polyline(pts, right_pts)
    l_s_max = float(polyline_arc_lengths(left_pts)[-1])
    r_s_max = float(polyline_arc_lengths(right_pts)[-1])
    min_d, max_d = 0.45 * half_lane, 1.55 * half_lane
    for i in range(len(pts)):
        in_l = 0.5 < l_s[i] < max(l_s_max - 0.5, 1.0)
        in_r = 0.5 < r_s[i] < max(r_s_max - 0.5, 1.0)
        if in_l and in_r and min_d <= l_d[i] <= max_d and min_d <= r_d[i] <= max_d:
            mid = 0.5 * (l_cl[i] + r_cl[i])
            p_new = 0.80 * pts[i] + 0.20 * mid
            span_v = r_cl[i] - l_cl[i]
            w_seg = float(np.hypot(span_v[0], span_v[1]))
            if w_seg > 10.0:
                u_lr = span_v / w_seg
                proj_t = float(np.dot(p_new - l_cl[i], u_lr))
                margin = 0.25 * w_seg
                if proj_t < margin:
                    p_new = l_cl[i] + margin * u_lr
                elif proj_t > w_seg - margin:
                    p_new = l_cl[i] + (w_seg - margin) * u_lr
            pts[i] = p_new
    if len(pts) >= 3:
        sm = pts.copy()
        sm[1:-1] = 0.2 * pts[:-2] + 0.6 * pts[1:-1] + 0.2 * pts[2:]
        pts = sm
    return pts


def _ordered_fragment(xs: np.ndarray, ys: np.ndarray, start: np.ndarray, step_px: float = 12.0) -> np.ndarray:
    """A short, roughly straight edge fragment as a polyline that starts at the end nearest `start`."""
    P = np.column_stack([xs, ys]).astype(float)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    u = vt[0]
    t = (P - c) @ u
    if np.dot(start - c, u) > 0:                   # walk from the end nearest `start`
        t, u = -t, -u
    bins = np.arange(float(t.min()), float(t.max()) + step_px, step_px)
    out = []
    for lo in bins:
        m = (t >= lo) & (t < lo + step_px)
        if np.any(m):
            out.append(P[m].mean(axis=0))
    return np.asarray(out, dtype=float)


def chain_border_fragments(
    border_pts: np.ndarray,
    fragments: list[tuple[np.ndarray, np.ndarray]],
    used: set[int],
    max_gap_px: float = 45.0,
    max_turn_deg: float = 100.0,
    max_links: int = 10,
    max_side_px: float = 30.0,
) -> np.ndarray:
    """v0.7: in a tight turn the far part of a solid border breaks into short pieces
    (too short or too sideways to count as a border alone). Continue the border from
    its far end through the pieces that start close to it and go on in about the same
    direction. `fragments` are (xs, ys) pixel sets; indices put in `used` are taken."""
    pts = np.asarray(border_pts, dtype=float)
    for _ in range(max_links):
        if len(pts) < 2:
            break
        end = pts[-1]
        k = len(pts) - 2
        while k > 0 and np.hypot(*(end - pts[k])) < 10.0:
            k -= 1
        u = end - pts[k]
        nu = float(np.hypot(u[0], u[1]))
        if nu < 1e-6:
            break
        u /= nu
        best = None
        for idx, (xs, ys) in enumerate(fragments):
            if idx in used:
                continue
            d = np.hypot(xs - end[0], ys - end[1])
            j = int(np.argmin(d))
            if float(d[j]) > max_gap_px:
                continue
            frag = _ordered_fragment(xs, ys, end)
            if len(frag) < 2:
                continue
            v = frag[-1] - frag[0]
            nv = float(np.hypot(v[0], v[1]))
            if nv < 8.0:
                continue
            turn = math.degrees(math.acos(float(np.clip(np.dot(u, v / nv), -1.0, 1.0))))
            if turn > max_turn_deg or float(np.dot(frag[-1] - end, u)) <= 0.0:
                continue
            w0 = frag[0] - end                     # a dash of the center line lies half a lane aside
            if abs(float(w0[0] * u[1] - w0[1] * u[0])) > max_side_px:
                continue
            if best is None or float(d[j]) < best[0]:
                best = (float(d[j]), idx, frag)
        if best is None:
            break
        used.add(best[1])
        pts = np.vstack([pts, best[2]])
    return pts


def _clean_offset(border: np.ndarray, lateral_px: float) -> np.ndarray:
    """Offset a border by lateral_px without the loops an offset makes on the inside of
    a curve tighter than lateral_px: smooth, offset, keep only points that really are
    ~|lateral_px| from the border (the apex of a tight turn is bridged)."""
    b = _resample_polyline(border, step_px=8.0) if len(border) >= 2 else border
    if len(b) >= 5:
        k = np.ones(5) / 5.0
        sm = b.copy()
        sm[2:-2, 0] = np.convolve(b[:, 0], k, mode="valid")
        sm[2:-2, 1] = np.convolve(b[:, 1], k, mode="valid")
        b = sm
    off = polyline_offset(b, lateral_px)
    _, d, _ = closest_on_polyline(off, b)
    off = off[d >= 0.8 * abs(lateral_px)]
    if len(off) < 2:
        return off
    keep = [off[0]]
    for p in off[1:]:
        if float(np.hypot(*(p - keep[-1]))) >= 3.0:
            keep.append(p)
    return np.asarray(keep, dtype=float)


def extend_center_along_borders(
    center_pts: np.ndarray,
    left_pts: np.ndarray | None,
    right_pts: np.ndarray | None,
    half_lane: float,
    min_extra_px: float = 30.0,
) -> np.ndarray:
    """v0.7: far dashes are small and faint and are often not found, while the solid
    border is seen far into the turn. Continue the center path past its last dash
    along the matched border that reaches farthest, offset by half a lane
    (left border -> +half_lane to its right, right border -> -half_lane)."""
    pts = np.asarray(center_pts, dtype=float)
    if len(pts) < 2:
        return pts
    end = pts[-1:]
    best: np.ndarray | None = None
    best_len = min_extra_px
    for border, side in ((left_pts, +1.0), (right_pts, -1.0)):
        if border is None or len(border) < 2:
            continue
        mid = _clean_offset(np.asarray(border, dtype=float), side * half_lane)
        if len(mid) < 2:
            continue
        _, d_end, s_end = closest_on_polyline(end, mid)
        if float(d_end[0]) > 0.9 * half_lane:      # the border does not run along the path's end
            continue
        s_mid = polyline_arc_lengths(mid)
        extra = float(s_mid[-1] - s_end[0])
        if extra <= best_len:
            continue
        tail = mid[s_mid > s_end[0] + 6.0]
        if len(tail) >= 2:
            best, best_len = tail, extra
    if best is None:
        return pts
    # start the extension where the path ends (shift its first part onto the path end)
    shift = pts[-1] - best[0]
    s_t = polyline_arc_lengths(best)
    w = np.clip(1.0 - s_t / 60.0, 0.0, 1.0)[:, None]
    return np.vstack([pts, best + w * shift])


def fit_path(xs: np.ndarray, ys: np.ndarray, height: int, allow_curve: bool = True) -> np.ndarray:
    """Weighted Ridge-regularized quadratic fit x = f(y) (smooth across short/long spans)."""
    span = float(ys.max() - ys.min()) if len(ys) else 0.0
    if span <= 3:
        return _pad2([float(np.mean(xs))]) if len(xs) else _pad2([0.0])
    h_f = max(float(height), 1.0)
    ys_f, xs_f = np.asarray(ys, float), np.asarray(xs, float)
    w = 1.0 + 0.8 * (ys_f / h_f) ** 2
    if not allow_curve or len(ys_f) < 6:
        return _pad2(np.polyfit(ys_f, xs_f, 1, w=w))
    sw = float(np.sum(w))
    ym = float(np.sum(w * ys_f)) / sw
    u = (ys_f - ym) / h_f
    u2 = u * u
    reg = 8.0e-5 * sw
    M = np.array([
        [float(np.sum(w * u2 * u2)) + reg, float(np.sum(w * u2 * u)), float(np.sum(w * u2))],
        [float(np.sum(w * u2 * u)),       float(np.sum(w * u2)),     float(np.sum(w * u))],
        [float(np.sum(w * u2)),           float(np.sum(w * u)),      sw],
    ], dtype=float)
    rhs = np.array([
        float(np.sum(w * u2 * xs_f)),
        float(np.sum(w * u * xs_f)),
        float(np.sum(w * xs_f)),
    ], dtype=float)
    try:
        c2, c1, c0 = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        return _pad2(np.polyfit(ys_f, xs_f, 1, w=w))
    a = c2 / (h_f * h_f)
    b = c1 / h_f - 2.0 * a * ym
    c = c0 - c1 * ym / h_f + a * ym * ym
    return np.array([a, b, c], dtype=float)


def _near_poly_from_pts(pts: np.ndarray, height: int, max_arc: float = 280.0) -> np.ndarray:
    """Fit a compatibility polynomial strictly to the near monotonic arc of `pts`."""
    s = polyline_arc_lengths(pts)
    n_mono = max(min(len(pts), 2), int(np.sum(s <= max_arc)))
    for k_i in range(2, n_mono):
        if pts[k_i, 1] > pts[k_i - 1, 1] + 6.0:
            n_mono = k_i
            break
    sub = pts[:max(min(len(pts), 2), n_mono)]
    return fit_path(sub[:, 0], sub[:, 1], height, allow_curve=len(sub) >= 5)


# ------------------------------------------------------------------ LaneDetector
class LaneDetector:
    def __init__(self, cfg: DetectorConfig, bird_width: int, bird_height: int):
        self.cfg = cfg
        self.w = bird_width
        self.h = bird_height
        self.reset()

    def reset(self) -> None:
        self.prev_poly: np.ndarray | None = None
        self.prev_path_pts: np.ndarray | None = None
        self.prev_left_pts: np.ndarray | None = None
        self.prev_right_pts: np.ndarray | None = None
        self.prev_source: str | None = None
        self.left_age: int = 999
        self.right_age: int = 999
        self.missed: int = 0
        self.half_lane: float = float(self.cfg.half_lane_px)
        self.visible_top: int = 0
        self.support_top: int = self.h - 1

    # ---------- masks (white track vs dark track) ----------
    def masks(self, bird_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        hsv = cv2.cvtColor(bird_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (c.tophat_size, c.tophat_size))
        k3 = np.ones((3, 3), np.uint8)

        if c.dark_lines:
            # Light/white track with dark or colored marker lines (black, blue, red, green)
            gray = cv2.cvtColor(bird_bgr, cv2.COLOR_BGR2GRAY)
            min_ch = cv2.min(cv2.min(bird_bgr[..., 0], bird_bgr[..., 1]), bird_bgr[..., 2])
            lum = ((gray.astype(np.uint16) + min_ch.astype(np.uint16)) // 2).astype(np.uint8)
            inside = cv2.erode((v > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, k)
            blackhat = cv2.subtract(bg, lum)
            # Keep only lines sitting on the bright track surface (adapts to camera exposure
            # while rejecting darker textured carpet/floor visible beside the whiteboard).
            bh_h, bh_w = lum.shape[:2]
            near_bg = bg[int(0.50 * bh_h):int(0.95 * bh_h), int(0.25 * bh_w):int(0.75 * bh_w)]
            near_in = inside[int(0.50 * bh_h):int(0.95 * bh_h), int(0.25 * bh_w):int(0.75 * bh_w)]
            board_bg = float(np.percentile(near_bg[near_in], 75)) if near_in.any() else 160.0
            paint = inside & (lum <= c.dark_line_v_max) & (bg >= 0.80 * board_bg) & (blackhat >= c.tophat_min)
            white = cv2.morphologyEx(paint.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
            edge = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            return white, edge

        # Dark/black track with bright lines (and optional red/yellow curbs)
        tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, k)
        paint = (v >= c.white_v_min) & (tophat >= c.tophat_min)
        if not c.center_any_color:
            paint &= s <= c.white_s_max
        white = cv2.morphologyEx(paint.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
        red = ((h <= 10) | (h >= 170)) & (s >= c.curb_s_min) & (v >= c.curb_v_min)
        yellow = (h >= 12) & (h <= 33) & (s >= c.curb_s_min) & (v >= c.curb_v_min)
        if c.curb_requires_contrast:
            contrast = (v >= c.white_v_min) & (tophat >= c.tophat_min)
            red &= contrast
            yellow &= contrast
        edge = cv2.bitwise_or(white, (red | yellow).astype(np.uint8) * 255)
        edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return white, edge

    def is_dark_road(self, bird_bgr: np.ndarray) -> bool:
        """Reject a light non-road floor when driving on a dark track (`road_check=True`)."""
        start = max(self.visible_top, int(self.h * (1.0 - self.cfg.road_check_frac)))
        hsv = cv2.cvtColor(bird_bgr[start:], cv2.COLOR_BGR2HSV)
        inside = hsv[..., 2] > 0
        if not inside.any():
            return False
        v = float(np.median(hsv[..., 2][inside]))
        s = float(np.median(hsv[..., 1][inside]))
        return v <= self.cfg.road_v_max or s >= self.cfg.road_s_min

    def _blobs(self, mask: np.ndarray) -> tuple[list[Blob | None], np.ndarray]:
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs: list[Blob | None] = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.cfg.min_blob_area:
                blobs.append(None)
                continue
            x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            ys, xs = np.nonzero(labels[y0:y0 + bh, x0:x0 + bw] == i)
            ys, xs = ys + y0, xs + x0
            pts = np.column_stack([xs, ys]).astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            vx, vy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
            angle = float(np.degrees(np.arctan2(abs(vx), abs(vy))))
            length = max(rw, rh, 1.0)
            blobs.append(Blob(
                xs, ys, length, min(rw, rh), angle, len(xs) / length,
                (float(vx), float(vy)), float(cents[i][0]), float(cents[i][1]),
            ))
        return blobs, labels

    def expected_x(self, y: float) -> float:
        return self.w / 2.0 if self.prev_poly is None else float(np.polyval(self.prev_poly, y))

    # ---------- unified curve-following dash chainer ----------
    @staticmethod
    def best_chain(
        dashes: list[Blob],
        max_gap: float = 160.0,
        expected_fn=None,
        seed_mask: list[bool] | None = None,
        border_mask: np.ndarray | None = None,
    ) -> list[Blob]:
        """Grow dash chains from valid near seeds along local travel tangent.
        Follows straight roads and sharp 90-180 deg curves smoothly without jumping
        across painted solid borders into adjacent track loops."""
        if len(dashes) <= 1:
            if seed_mask is not None and len(dashes) == 1 and not seed_mask[0]:
                return []
            return dashes

        order = sorted(range(len(dashes)), key=lambda idx: -dashes[idx].cy)
        ordered = [dashes[idx] for idx in order]
        seeds_ok = [seed_mask[idx] for idx in order] if seed_mask is not None else [True] * len(ordered)
        max_step = min(max_gap, 165.0)
        best: list[Blob] = []
        best_score = (-1e9, 0.0)
        blocked_links: dict[tuple[int, int], bool] = {}

        for i, seed in enumerate(ordered):
            if not seeds_ok[i]:
                continue
            vx, vy = seed.direction
            if vy > 0:
                vx, vy = -vx, -vy
            tx, ty = float(vx), float(vy)
            chain = [seed]
            used = {i}
            last_idx = i

            while True:
                last = chain[-1]
                best_j = None
                best_cost = float("inf")
                for j, b in enumerate(ordered):
                    if j in used:
                        continue
                    dx, dy = b.cx - last.cx, b.cy - last.cy
                    dist = float(np.hypot(dx, dy))
                    if dist < 18.0 or dist > max_step:
                        continue
                    fwd = dx * tx + dy * ty
                    if fwd < 10.0:
                        continue
                    if len(chain) <= 2 and dy > 15.0:
                        continue
                    lat = abs(dx * (-ty) + dy * tx)
                    if lat > 24.0 + 0.50 * dist:
                        continue
                    ux, uy = dx / dist, dy / dist
                    if abs(ux * b.direction[0] + uy * b.direction[1]) < 0.55:
                        continue
                    cost = dist + 1.4 * lat
                    if cost >= best_cost:
                        continue
                    if border_mask is not None:
                        key = (min(last_idx, j), max(last_idx, j))
                        if key not in blocked_links:
                            n = int(np.ceil(dist)) + 1
                            xs_l = np.clip(np.rint(np.linspace(last.cx, b.cx, n)).astype(int), 0, border_mask.shape[1] - 1)
                            ys_l = np.clip(np.rint(np.linspace(last.cy, b.cy, n)).astype(int), 0, border_mask.shape[0] - 1)
                            blocked_links[key] = bool(border_mask[ys_l, xs_l].any())
                        if blocked_links[key]:
                            continue
                    best_cost, best_j = cost, j

                if best_j is None:
                    break
                nxt = ordered[best_j]
                dx, dy = nxt.cx - last.cx, nxt.cy - last.cy
                dist = max(float(np.hypot(dx, dy)), 1e-6)
                ux, uy = dx / dist, dy / dist
                bx, by = nxt.direction
                if bx * ux + by * uy < 0:
                    bx, by = -bx, -by
                ntx, nty = 0.65 * ux + 0.35 * bx, 0.65 * uy + 0.35 * by
                nmag = max(float(np.hypot(ntx, nty)), 1e-6)
                tx, ty = ntx / nmag, nty / nmag
                chain.append(nxt)
                used.add(best_j)
                last_idx = best_j

            seed_err = abs(seed.cx - expected_fn(seed.cy)) if expected_fn is not None else 0.0
            near_bonus = 0.012 * seed.cy
            primary = (12.0 if len(chain) >= 2 else 0.0) + float(len(chain)) + near_bonus - 0.04 * seed_err
            score = (primary, sum(g.length for g in chain))
            if score > best_score:
                best, best_score = chain, score
        return best

    # ---------- border matching helpers ----------
    def _short_chain_is_far_edge(self, cand_pts: np.ndarray, borders: list[_Border]) -> tuple[_Border, str] | None:
        """v0.7c: a 'center' of only one or two dashes that lies ~two half-lanes from a solid
        border, with no border ~one half-lane from it, is the far edge line broken into
        pieces (glare on the board, run 2026-12-08 10:47: the dashes were washed out, the
        inner line came in two pieces and the car steered onto it). Reject it: the border
        then gives the center (ONE_EDGE / EDGES). Returns (that border, its side: the
        rejected chain lies across the lane from it), else None."""
        hl = max(float(self.half_lane), 1.0)
        near_any = False
        far: tuple[_Border, str] | None = None
        for bd in borders:
            lo, hi = max(bd.y_top, float(np.min(cand_pts[:, 1]))), min(bd.y_bot, float(np.max(cand_pts[:, 1])))
            pts = cand_pts[(cand_pts[:, 1] >= lo - 30.0) & (cand_pts[:, 1] <= hi + 30.0)]
            if len(pts) == 0:
                continue
            _, d, _ = closest_on_polyline(pts, bd.pts)
            dist = float(np.median(d))
            if dist <= 1.4 * hl:
                near_any = True
            elif 1.5 * hl <= dist <= 3.0 * hl and far is None:
                y_mid = float(np.median(pts[:, 1]))
                x_bd = float(np.interp(y_mid, bd.pts[::-1, 1], bd.pts[::-1, 0]))
                far = (bd, "left" if float(np.median(pts[:, 0])) > x_bd else "right")
        return None if near_any else far

    def _match_borders_to_center(
        self, borders: list[_Border], center_pts: np.ndarray
    ) -> tuple[_Border | None, _Border | None]:
        """Find left and right solid borders matching a detected center polyline."""
        min_d, max_d = 0.48 * self.half_lane, 1.55 * self.half_lane
        s_max = float(polyline_arc_lengths(center_pts)[-1])
        left_b = right_b = None
        left_d = right_d = None
        for b in borders:
            if b.y_bot < int(0.45 * self.h) or len(b.pts) < 2:
                continue
            sd, _, s_ref = signed_offset_to_polyline(b.pts, center_pts)
            ov = (s_ref > 1.0) & (s_ref < max(s_max - 1.0, 2.0))
            if int(np.sum(ov)) < 2:
                ov = np.abs(sd) <= 1.75 * self.half_lane
            if int(np.sum(ov)) < 2:
                continue
            sd_ov = sd[ov]
            d_med = float(np.median(sd_ov[:max(2, len(sd_ov) // 2 + 1)]))
            if -max_d <= d_med <= -min_d and float(np.mean(sd_ov < -4.0)) >= 0.85:
                if left_d is None or abs(d_med + self.half_lane) < abs(left_d + self.half_lane):
                    left_d, left_b = d_med, b
            elif min_d <= d_med <= max_d and float(np.mean(sd_ov > 4.0)) >= 0.85:
                if right_d is None or abs(d_med - self.half_lane) < abs(right_d - self.half_lane):
                    right_d, right_b = d_med, b
        return left_b, right_b

    def _find_edge_pair(
        self, borders: list[_Border], near_row: float, tracking: bool
    ) -> tuple[_Border, _Border, float] | None:
        """Find the best (left, right) solid border pair with valid lane width."""
        cfg_w = 2.0 * float(self.cfg.half_lane_px)
        cur_w = 2.0 * float(self.half_lane)
        min_w = max(0.50 * cfg_w, 0.50 * cur_w)
        max_w = min(1.55 * cfg_w, 1.55 * cur_w)
        car_x = self.w / 2.0
        best: tuple[float, _Border, _Border, float] | None = None

        for i, bi in enumerate(borders):
            for j, bj in enumerate(borders):
                if i == j or max(bi.y_bot, bj.y_bot) < near_row:
                    continue
                if len(bi.pts) < 2 or len(bj.pts) < 2:
                    continue
                # Require bj to lie consistently to the right of bi at valid lane width
                sd, _, s_ref = signed_offset_to_polyline(bj.pts, bi.pts)
                s_i_max = float(polyline_arc_lengths(bi.pts)[-1])
                ov = (s_ref > 1.0) & (s_ref < max(s_i_max - 1.0, 2.0))
                if int(np.sum(ov)) < 2:
                    ov = np.ones(len(sd), dtype=bool)
                sd_ov = sd[ov]
                if float(np.mean(sd_ov > 8.0)) < 0.85:
                    continue
                w_med = float(np.median(sd_ov))
                if not (min_w <= w_med <= max_w):
                    continue
                if float(np.max(sd_ov) - np.min(sd_ov)) > 0.60 * max(w_med, cfg_w):
                    continue

                mid_pts = midpoint_polyline(bi.pts, bj.pts, self.half_lane, step_px=18.0)
                if len(mid_pts) < 2:
                    continue
                if tracking and self.prev_path_pts is not None:
                    near_k = min(4, len(mid_pts))
                    _, nd, _ = closest_on_polyline(mid_pts[:near_k], self.prev_path_pts)
                    jump = float(np.mean(nd))
                    # Reject teleport pairs jumping into an adjacent loop
                    if self.prev_source in (CENTER, EDGES) and jump > max(52.0, 1.25 * self.half_lane):
                        continue
                    score = jump + 0.3 * abs(w_med - cur_w)
                else:
                    # Prefer pair bracketing the car near the bottom
                    xl = float(bi.pts[0, 0])
                    xr = float(bj.pts[0, 0])
                    contains = -40.0 if (xl <= car_x <= xr) else 0.0
                    score = abs(float(mid_pts[0, 0]) - car_x) + 0.3 * abs(w_med - cur_w) + contains
                if best is None or score < best[0]:
                    best = (score, bi, bj, w_med)
        return None if best is None else (best[1], best[2], best[3])

    def _assign_single_border(
        self, borders: list[_Border], near_row: float
    ) -> tuple[_Border | None, str | None, float]:
        """Assign a single visible border to 'left' or 'right' using recent memory or car position."""
        c = self.cfg
        near_borders = [b for b in borders if b.y_bot >= near_row and len(b.pts) >= 2]
        if not near_borders:
            return None, None, 0.25

        has_prev_l = self.prev_left_pts is not None and self.left_age <= c.boundary_memory_frames
        has_prev_r = self.prev_right_pts is not None and self.right_age <= c.boundary_memory_frames

        # 1. Match against recent left/right border identity first (preserves identity across turns)
        best_match: tuple[float, _Border, str] | None = None
        for b in near_borders:
            near_k = min(5, len(b.pts))
            err_l = float(np.mean(closest_on_polyline(b.pts[:near_k], self.prev_left_pts)[1])) if has_prev_l else float("inf")
            err_r = float(np.mean(closest_on_polyline(b.pts[:near_k], self.prev_right_pts)[1])) if has_prev_r else float("inf")
            match_l = err_l <= c.boundary_match_px
            match_r = err_r <= c.boundary_match_px
            if match_l and (not match_r or err_l + 20.0 <= err_r):
                if best_match is None or err_l < best_match[0]:
                    best_match = (err_l, b, "left")
            elif match_r and (not match_l or err_r + 20.0 <= err_l):
                if best_match is None or err_r < best_match[0]:
                    best_match = (err_r, b, "right")
        if best_match is not None:
            return best_match[1], best_match[2], 0.85

        # 2. Fresh start: classify relative to the car center (w/2)
        car_x = self.w / 2.0
        closest = min(near_borders, key=lambda b: abs(float(b.pts[0, 0]) - car_x))
        side = "left" if float(closest.pts[0, 0]) < car_x else "right"
        implied_c = float(closest.pts[0, 0]) + (self.half_lane if side == "left" else -self.half_lane)
        if not (-0.15 * self.w <= implied_c <= 1.15 * self.w):
            return None, None, 0.25
        return closest, side, 0.75

    # ---------- main detection ----------
    def detect(self, bird_bgr: np.ndarray, visible_top: int = 0) -> Detection:
        """Find the center path on the bird's-eye image."""
        c = self.cfg
        self.visible_top = int(visible_top)
        white, edge = self.masks(bird_bgr)
        if self.visible_top > 0:
            white[:self.visible_top] = 0
            edge[:self.visible_top] = 0

        if not c.dark_lines and c.road_check and not self.is_dark_road(bird_bgr):
            return self._no_cue(white, edge)

        if c.dark_lines and c.max_mask_blobs > 0:
            n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
            n_blobs = int(np.sum(cc_stats[1:, cv2.CC_STAT_AREA] >= 6)) if n_cc > 1 else 0
            if n_blobs > c.max_mask_blobs:
                return self._no_cue(white, edge)

        # Suppress horizontal cross-road bands (start/stop lines)
        cross_rows = (edge > 0).mean(axis=1) > 0.35
        edge_clean = edge.copy() if np.any(cross_rows) else edge
        if np.any(cross_rows):
            edge_clean[cross_rows] = 0

        # 1. Extract solid outer borders
        edge_blobs, edge_labels = self._blobs(edge_clean)
        solid_ids: set[int] = set()
        borders: list[_Border] = []
        border_mask: np.ndarray | None = None
        border_blob_ids: list[int] = []
        for i, b in enumerate(edge_blobs, start=1):
            if b is None or b.thickness > c.line_max_thickness_px or b.angle > c.solid_max_angle_deg:
                continue
            if b.length >= c.solid_min_length_px:
                solid_ids.add(i)
                b_pts = trace_blob_polyline(b.xs, b.ys, step_px=18.0)
                if len(b_pts) >= 2:
                    b_poly = _near_poly_from_pts(b_pts, self.h, max_arc=280.0)
                    borders.append(_Border(b_pts, b_poly, int(b.ys.min()), int(b.ys.max()), b.length))
                    border_blob_ids.append(i)
        if borders and c.extend_along_borders:
            # v0.7: continue each border through the pieces it broke into in the turn
            # (short pieces, or another border that is the same line past a gap)
            frags, frag_ids = [], []
            border_of_blob: dict[int, int] = {}
            for i, b in enumerate(edge_blobs, start=1):
                if b is None or b.length < 15.0 or b.thickness > c.line_max_thickness_px:
                    continue
                frags.append((b.xs.astype(float), b.ys.astype(float)))
                frag_ids.append(i)
            for bi, blob_id in enumerate(border_blob_ids):
                if blob_id in frag_ids:
                    border_of_blob[frag_ids.index(blob_id)] = bi
            if frags:
                absorbed: set[int] = set()
                order = sorted(range(len(borders)), key=lambda j: -borders[j].y_bot)   # nearest first
                for j in order:
                    if j in absorbed:
                        continue
                    bd = borders[j]
                    own = {k for k, bi in border_of_blob.items() if bi == j}
                    used = set(own)
                    ext = chain_border_fragments(bd.pts, frags, used)
                    if len(ext) > len(bd.pts):
                        bd.pts = ext
                        bd.y_top = int(min(bd.y_top, float(np.min(ext[:, 1]))))
                        bd.length = float(polyline_arc_lengths(ext)[-1])
                    for k in used - own:
                        solid_ids.add(frag_ids[k])
                        if k in border_of_blob:
                            absorbed.add(border_of_blob[k])
                        border_of_blob[k] = j
                borders = [bd for j, bd in enumerate(borders) if j not in absorbed]
        if borders:
            border_mask = np.zeros_like(edge_clean)
            for i in solid_ids:
                b = edge_blobs[i - 1]
                if b is not None:
                    border_mask[b.ys, b.xs] = 1

        # 2. Extract and chain center dashes (primary cue)
        tracking = self.prev_path_pts is not None and self.missed <= c.memory_frames
        center_prior = tracking and self.prev_source == CENTER
        seed_gate = float(c.center_gate_px) if center_prior else max(self.w / 3.0, 2.4 * c.half_lane_px)
        near_row = 0.68 * self.h if c.dark_lines else 0.45 * self.h

        white_blobs, _ = self._blobs(white)
        cand_dashes: list[Blob] = []
        seed_flags: list[bool] = []
        for b in white_blobs:
            if b is None:
                continue
            if (b.length > c.dash_max_length_px or b.width > c.dash_max_width_frac * self.w
                    or b.thickness > c.line_max_thickness_px or b.length < 1.5 * max(b.width, 1.0)):
                continue
            if edge_labels[int(b.cy), int(b.cx)] in solid_ids:
                continue
            if center_prior and self.prev_path_pts is not None:
                _, d_pt, _ = closest_on_polyline(np.array([[b.cx, b.cy]]), self.prev_path_pts)
                in_gate = float(d_pt[0]) <= seed_gate
            else:
                in_gate = abs(b.cx - self.w / 2.0) <= seed_gate
            in_seed = in_gate and b.angle <= c.dash_max_angle_deg and b.cy >= near_row
            cand_dashes.append(b)
            seed_flags.append(in_seed)

        max_gap = 135.0 if c.dark_lines else 165.0
        dashes = self.best_chain(
            cand_dashes,
            max_gap=max_gap,
            expected_fn=self.expected_x if center_prior else (lambda _y: self.w / 2.0),
            seed_mask=seed_flags,
            border_mask=border_mask,
        )
        if len(dashes) == 1 and (c.dark_lines or not tracking or dashes[0].cx < 14.0 or dashes[0].cx > self.w - 14.0):
            dashes = []

        new_path_pts: np.ndarray | None = None
        left_pts = right_pts = None
        left_poly = right_poly = None
        left_top = right_top = self.h - 1
        left_measured = right_measured = False
        confidence = 1.0
        source: str | None = None

        dash_pts = None
        far_edge_hint: tuple[_Border, str] | None = None
        # --- Cue 1: CENTER (dashed center line) ---
        if dashes:
            cand_pts = build_dash_polyline(dashes, self.h, step_px=18.0)
            reject = len(cand_pts) < 2
            if not reject and center_prior and self.prev_path_pts is not None:
                near_k = min(5, len(cand_pts))
                _, near_dists, near_s = closest_on_polyline(cand_pts[:near_k], self.prev_path_pts)
                near_jump = float(np.max(near_dists))
                s_cand = polyline_arc_lengths(cand_pts)
                _, _, ang_new = polyline_sample_at_arc(cand_pts, min(40.0, float(s_cand[-1])))
                _, _, ang_prev = polyline_sample_at_arc(self.prev_path_pts, float(near_s[0]))
                d_ang = abs((ang_new - ang_prev + 180.0) % 360.0 - 180.0)
                if near_jump > max(50.0, 1.2 * self.half_lane) or (d_ang > 50.0 and len(dashes) <= 3):
                    reject = True
            if not reject and len(dashes) <= 2 and borders:
                far_edge_hint = self._short_chain_is_far_edge(cand_pts, borders)
                reject = far_edge_hint is not None
            if (not reject and not center_prior and tracking and self.prev_path_pts is not None
                    and len(dashes) <= 2):
                # v0.7c: one or two 'dashes' far from where an edge put the center a moment
                # ago are not believed either (same glare case, frame without the border)
                near_k = min(5, len(cand_pts))
                _, near_dists, _ = closest_on_polyline(cand_pts[:near_k], self.prev_path_pts)
                if float(np.max(near_dists)) > max(50.0, 1.2 * self.half_lane):
                    reject = True

            if reject:
                dashes = []
            else:
                new_path_pts = (
                    smooth_polyline(cand_pts, self.prev_path_pts, c.smoothing)
                    if (tracking and self.prev_path_pts is not None)
                    else cand_pts
                )
                dash_pts = cand_pts
                source = CENTER
                if borders:
                    lb, rb = self._match_borders_to_center(borders, new_path_pts)
                    if lb is not None:
                        left_pts = smooth_polyline(lb.pts, self.prev_left_pts, c.smoothing) if (
                            self.prev_left_pts is not None and self.left_age <= c.boundary_memory_frames
                        ) else lb.pts
                        left_poly, left_top, left_measured = _near_poly_from_pts(left_pts, self.h), lb.y_top, True
                    if rb is not None:
                        right_pts = smooth_polyline(rb.pts, self.prev_right_pts, c.smoothing) if (
                            self.prev_right_pts is not None and self.right_age <= c.boundary_memory_frames
                        ) else rb.pts
                        right_poly, right_top, right_measured = _near_poly_from_pts(right_pts, self.h), rb.y_top, True
                    if left_pts is not None and right_pts is not None:
                        _, lr_d, _ = closest_on_polyline(left_pts, right_pts)
                        ok_w = lr_d[(lr_d >= 0.9 * self.half_lane) & (lr_d <= 3.1 * self.half_lane)]
                        if len(ok_w) >= 2:
                            self.half_lane = 0.8 * self.half_lane + 0.2 * (float(np.median(ok_w)) / 2.0)
                        new_path_pts = refine_center_with_borders(new_path_pts, left_pts, right_pts, self.half_lane)
                    if c.extend_along_borders and (left_pts is not None or right_pts is not None):
                        new_path_pts = extend_center_along_borders(new_path_pts, left_pts, right_pts, self.half_lane)

        # --- Cue 2 & 3: EDGES / ONE_EDGE fallback ---
        if new_path_pts is None and borders:
            pair = self._find_edge_pair(borders, near_row=near_row, tracking=tracking)
            if pair is not None:
                lb, rb, w_med = pair
                left_pts = smooth_polyline(lb.pts, self.prev_left_pts, c.smoothing) if (
                    self.prev_left_pts is not None and self.left_age <= c.boundary_memory_frames
                ) else lb.pts
                right_pts = smooth_polyline(rb.pts, self.prev_right_pts, c.smoothing) if (
                    self.prev_right_pts is not None and self.right_age <= c.boundary_memory_frames
                ) else rb.pts
                left_poly, left_top, left_measured = _near_poly_from_pts(left_pts, self.h), lb.y_top, True
                right_poly, right_top, right_measured = _near_poly_from_pts(right_pts, self.h), rb.y_top, True
                self.half_lane = 0.8 * self.half_lane + 0.2 * (w_med / 2.0)
                cand_mid = midpoint_polyline(left_pts, right_pts, self.half_lane, step_px=18.0)
                if len(cand_mid) >= 2:
                    new_path_pts = smooth_polyline(cand_mid, self.prev_path_pts, c.smoothing) if (
                        tracking and self.prev_path_pts is not None
                    ) else cand_mid
                    source = EDGES
                    confidence = 1.0
            else:
                b, side, conf = self._assign_single_border(borders, near_row=near_row)
                confidence = conf
                if far_edge_hint is not None and (b is None or side not in ("left", "right")):
                    b, side = far_edge_hint      # the border whose far edge was rejected above
                if b is not None and side in ("left", "right"):
                    if side == "left":
                        left_pts = smooth_polyline(b.pts, self.prev_left_pts, c.smoothing) if (
                            self.prev_left_pts is not None and self.left_age <= c.boundary_memory_frames
                        ) else b.pts
                        cand_mid = polyline_offset(left_pts, +self.half_lane)
                        left_poly, left_top, left_measured = _near_poly_from_pts(left_pts, self.h), b.y_top, True
                    else:
                        right_pts = smooth_polyline(b.pts, self.prev_right_pts, c.smoothing) if (
                            self.prev_right_pts is not None and self.right_age <= c.boundary_memory_frames
                        ) else b.pts
                        cand_mid = polyline_offset(right_pts, -self.half_lane)
                        right_poly, right_top, right_measured = _near_poly_from_pts(right_pts, self.h), b.y_top, True

                    jump_ok = True
                    if tracking and self.prev_path_pts is not None:
                        near_k = min(4, len(cand_mid))
                        if float(np.max(closest_on_polyline(cand_mid[:near_k], self.prev_path_pts)[1])) > max(65.0, 1.5 * self.half_lane):
                            jump_ok = False
                    if jump_ok and len(cand_mid) >= 2:
                        new_path_pts = smooth_polyline(cand_mid, self.prev_path_pts, c.smoothing) if (
                            tracking and self.prev_path_pts is not None
                        ) else cand_mid
                        source = ONE_EDGE

        # Update border identity memory
        if left_measured and left_pts is not None and len(left_pts) >= 2:
            self.prev_left_pts = left_pts
            self.left_age = 0
        else:
            self.left_age += 1
        if right_measured and right_pts is not None and len(right_pts) >= 2:
            self.prev_right_pts = right_pts
            self.right_age = 0
        else:
            self.right_age += 1

        # --- Cue 4 & 5: MEMORY / LOST ---
        if new_path_pts is None or source is None or len(new_path_pts) < 2:
            return self._no_cue(white, edge, left_poly, right_poly, left_top, right_top, confidence=confidence)

        new_poly = _near_poly_from_pts(new_path_pts, self.h, max_arc=280.0)
        support = int(np.min(new_path_pts[:, 1]))
        self.prev_path_pts = new_path_pts
        self.prev_poly = new_poly
        self.prev_source = source
        self.support_top = support
        self.missed = 0
        return Detection(
            source=source,
            poly=self.prev_poly,
            left_poly=left_poly,
            right_poly=right_poly,
            dash_count=len(dashes),
            visible_top=self.visible_top,
            support_top=self.support_top,
            half_lane=self.half_lane,
            left_top=left_top,
            right_top=right_top,
            white_mask=white,
            edge_mask=edge,
            confidence=confidence,
            left_measured=left_measured,
            right_measured=right_measured,
            path_pts=self.prev_path_pts,
            dash_pts=dash_pts,
            left_pts=left_pts,
            right_pts=right_pts,
        )

    def _no_cue(
        self, white, edge, left_poly=None, right_poly=None, left_top=0, right_top=0, confidence: float = 0.0
    ) -> Detection:
        self.missed += 1
        source = MEMORY if (self.prev_poly is not None and self.missed <= self.cfg.memory_frames) else LOST
        return Detection(
            source=source,
            poly=self.prev_poly,
            left_poly=left_poly,
            right_poly=right_poly,
            dash_count=0,
            visible_top=self.visible_top,
            support_top=self.support_top,
            half_lane=self.half_lane,
            left_top=left_top,
            right_top=right_top,
            white_mask=white,
            edge_mask=edge,
            confidence=confidence,
            left_measured=False,
            right_measured=False,
            path_pts=self.prev_path_pts,
        )
