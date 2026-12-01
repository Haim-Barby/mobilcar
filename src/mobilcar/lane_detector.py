"""Lane detection on the bird's-eye image (REQ-04, REQ-05, REQ-06).

Output: the estimated path of the road's center line as a polynomial
x = f(y) in bird's-eye pixels (y = 0 is far, y = bird_height - 1 is next to the car).

Cue priority:
  1. "center"   - white dashes of the center line (REQ-04, primary cue on real mat)
  2. "edges"    - midpoint of the two lane boundary lines (REQ-05)
  3. "one_edge" - one lane boundary line shifted inward by half a lane (REQ-06, turns)
  4. "memory"   - nothing confident found, reuse the previous path for a few frames
  5. "lost"     - nothing for longer; the previous path is still returned so
                  the controller can keep the last direction (REQ-22)

Edge lines can be white lines or red/white or yellow/black curbs, so the
edge mask is "white OR red OR yellow". Dashes are found in the white mask only.
"""

from __future__ import annotations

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
    angle: float   # direction of the long side, degrees from vertical (0 = pointing ahead)
    thickness: float  # area / length: about the paint width for a line, large for a patch
    direction: tuple[float, float]  # unit vector along the blob (from cv2.fitLine)
    cx: float
    cy: float


@dataclass
class _BoundaryCandidate:
    poly: np.ndarray
    y_top: int
    y_bot: int
    total_len: float
    is_dashed: bool = False
    is_divider: bool = False  # True when candidate pixels match the yellow center divider


@dataclass
class Detection:
    source: str                      # one of CENTER, EDGES, ONE_EDGE, MEMORY, LOST
    poly: np.ndarray | None          # center line, x = polyval(poly, y); None = never seen
    left_poly: np.ndarray | None = None
    right_poly: np.ndarray | None = None
    dash_count: int = 0
    visible_top: int = 0             # bird's-eye row where the visible road ends (0 = top)
    support_top: int = 0             # farthest bird's-eye row that has real line pixels
    half_lane: float = 140.0         # current center-to-edge distance estimate (bird px)
    left_top: int = 0                # farthest row of the left edge line pixels
    right_top: int = 0               # farthest row of the right edge line pixels
    white_mask: np.ndarray | None = field(default=None, repr=False)
    edge_mask: np.ndarray | None = field(default=None, repr=False)
    confidence: float = 1.0          # 0..1 confidence in the lane assignment
    left_measured: bool = False      # True when left_poly was directly measured this frame
    right_measured: bool = False     # True when right_poly was directly measured this frame
    outer_left_poly: np.ndarray | None = None   # adjacent left lane's outer road boundary, if seen
    outer_right_poly: np.ndarray | None = None  # adjacent right lane's outer road boundary, if seen

    @property
    def found(self) -> bool:
        """True when the controller may drive normally on this path."""
        return self.poly is not None and self.source in TRACKING_SOURCES


def _pad2(poly: np.ndarray) -> np.ndarray:
    """Make any polynomial (degree 0..2) a 3-coefficient array [a, b, c]."""
    poly = np.asarray(poly, float)
    return np.concatenate([np.zeros(3 - len(poly)), poly])


def fit_path(xs: np.ndarray, ys: np.ndarray, height: int, allow_curve: bool = True) -> np.ndarray:
    """Fit x = f(y). Degree 2 (a curve) if allowed and the points cover more than
    30% of the height, else degree 1 (a straight line)."""
    span = float(ys.max() - ys.min()) if len(ys) else 0.0
    if allow_curve and span > 0.3 * height:
        deg = 2
    elif span > 3:
        deg = 1
    else:
        return _pad2([float(np.mean(xs))])
    return _pad2(np.polyfit(ys, xs, deg))


class LaneDetector:
    def __init__(self, cfg: DetectorConfig, bird_width: int, bird_height: int):
        self.cfg = cfg
        self.w = bird_width
        self.h = bird_height
        self.reset()

    def reset(self) -> None:
        self.prev_poly: np.ndarray | None = None
        self.prev_left_poly: np.ndarray | None = None
        self.prev_right_poly: np.ndarray | None = None
        self.left_age: int = 999
        self.right_age: int = 999
        self.missed = 0
        self.half_lane = float(self.cfg.half_lane_px)
        self.visible_top = 0
        self.support_top = self.h - 1
        self.solid_mode = False
        self._yellow_mask: np.ndarray | None = None

    # ---------- masks ----------
    def masks(self, bird_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        hsv = cv2.cvtColor(bird_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        # Top-hat keeps only THIN bright structures (paint lines) and removes big
        # bright areas such as walls or the floor that leak into the ROI.
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (c.tophat_size, c.tophat_size))
        tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, k)
        paint = (v >= c.white_v_min) & (tophat >= c.tophat_min)      # thin and brighter than around it
        if not c.center_any_color:
            paint &= s <= c.white_s_max                                 # white only (v0.4)
        white = paint.astype(np.uint8) * 255
        k3 = np.ones((3, 3), np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k3)
        red = ((h <= 10) | (h >= 170)) & (s >= c.curb_s_min) & (v >= c.curb_v_min)
        yellow_s = min(c.curb_s_min, 80) if c.yellow_divider else c.curb_s_min
        yellow = (h >= 12) & (h <= 33) & (s >= yellow_s) & (v >= c.curb_v_min)
        if c.curb_requires_contrast:
            contrast = (v >= c.white_v_min) & (tophat >= c.tophat_min)
            red &= contrast
            yellow &= contrast
        self._yellow_mask = cv2.morphologyEx(yellow.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
        curb = red | yellow
        edge = cv2.bitwise_or(white, curb.astype(np.uint8) * 255)
        edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return white, edge

    def _blobs(self, mask: np.ndarray) -> tuple[list[Blob | None], np.ndarray]:
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs: list[Blob | None] = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.cfg.min_blob_area:
                blobs.append(None)  # keep index alignment with labels
                continue
            x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            ys, xs = np.nonzero(labels[y0:y0 + bh, x0:x0 + bw] == i)   # only inside its box (fast)
            ys, xs = ys + y0, xs + x0
            pts = np.column_stack([xs, ys]).astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            vx, vy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
            angle = float(np.degrees(np.arctan2(abs(vx), abs(vy))))
            length = max(rw, rh, 1.0)
            blobs.append(Blob(xs, ys, length, min(rw, rh), angle, len(xs) / length,
                              (float(vx), float(vy)), float(cents[i][0]), float(cents[i][1])))
        return blobs, labels

    # ---------- main ----------
    def expected_x(self, y: float) -> float:
        if self.prev_poly is None:
            return self.w / 2.0
        return float(np.polyval(self.prev_poly, y))

    @staticmethod
    def best_chain(dashes: list[Blob]) -> list[Blob]:
        """Keep the longest chain of dashes that follow each other along the
        road (the dashed center line), dropping lone white marks. The chain is
        grown from a near dash to farther ones; each next dash must be where
        the previous dash points, so the chain can follow a curve."""
        if len(dashes) <= 1:
            return dashes
        ordered = sorted(dashes, key=lambda b: -b.cy)          # near (bottom) first
        best: list[Blob] = []
        best_score = (0, 0.0)
        for i, seed in enumerate(ordered):
            chain = [seed]
            last = seed
            for b in ordered[i + 1:]:
                gap = last.cy - b.cy
                if gap <= 0:
                    continue
                vx, vy = last.direction
                if abs(vy) < 0.2:
                    continue                                    # last dash lies sideways
                x_pred = last.cx - gap * vx / vy                # walk up the image by `gap`
                same_dir = abs(vx * b.direction[0] + vy * b.direction[1]) >= 0.8   # < ~37 degrees
                if same_dir and abs(b.cx - x_pred) <= 12.0 + 0.3 * gap:
                    chain.append(b)
                    last = b
            score = (len(chain), sum(g.length for g in chain))  # more dashes, then longer
            if score > best_score:
                best, best_score = chain, score
        return best

    def _chain_boundary_blobs(self, blobs: list[Blob]) -> list[_BoundaryCandidate]:
        """Group collinear edge blobs (solid segments and dashes) into boundary
        candidates in lane-boundary mode. Uses centroid-to-centroid secant
        extrapolation so perspective-warped fragments in sharp curves still chain
        cleanly even when individual short blobs appear nearly vertical."""
        c = self.cfg
        ordered = sorted(blobs, key=lambda b: -b.cy)
        # Tag each blob as yellow vs white so the chainer never bridges a yellow divider onto a white edge.
        blob_yellow = [False] * len(ordered)
        if c.yellow_divider and self._yellow_mask is not None:
            for idx, b in enumerate(ordered):
                if len(b.xs) > 0:
                    blob_yellow[idx] = float(np.mean(self._yellow_mask[b.ys, b.xs] > 0)) >= 0.30
        used = [False] * len(ordered)
        candidates: list[_BoundaryCandidate] = []
        max_step_dx = max(28.0, 0.75 * float(c.half_lane_px))

        for i, seed in enumerate(ordered):
            if used[i]:
                continue
            chain = [seed]
            used[i] = True
            seed_yellow = blob_yellow[i]
            while True:
                last = chain[-1]
                best_j = None
                best_cost = float("inf")
                for j in range(i + 1, len(ordered)):
                    if used[j] or blob_yellow[j] != seed_yellow:
                        continue
                    b = ordered[j]
                    gap = last.cy - b.cy
                    if gap <= 5.0 or gap > 180.0:
                        continue
                    if len(chain) == 1:
                        if last.length >= 120.0 and abs(last.direction[1]) >= 0.25:
                            x_pred = last.cx - gap * last.direction[0] / last.direction[1]
                            tol = min(max_step_dx, 24.0 + 0.45 * gap)
                            err = abs(b.cx - x_pred)
                        else:
                            tol = min(max_step_dx, 24.0 + 1.35 * gap)
                            err = abs(b.cx - last.cx)
                        if err <= tol:
                            cost = float(np.hypot(b.cx - last.cx, gap))
                            if cost < best_cost:
                                best_cost, best_j = cost, j
                    else:
                        prev = chain[-2]
                        dy_prev = prev.cy - last.cy
                        dx_dy = (prev.cx - last.cx) / dy_prev if abs(dy_prev) > 1e-3 else 0.0
                        x_pred = last.cx - gap * dx_dy
                        tol = min(max_step_dx, 24.0 + 0.35 * gap)
                        err = abs(b.cx - x_pred)
                        if err <= tol:
                            cost = err + 0.25 * gap
                            if cost < best_cost:
                                best_cost, best_j = cost, j
                if best_j is None:
                    break
                chain.append(ordered[best_j])
                used[best_j] = True

            xs = np.concatenate([b.xs for b in chain])
            ys = np.concatenate([b.ys for b in chain])
            y_top, y_bot = int(ys.min()), int(ys.max())
            span = float(y_bot - y_top)
            total_len = sum(b.length for b in chain)
            has_solid = any(b.length >= c.solid_min_length_px for b in chain)
            if has_solid or span >= c.boundary_min_span_px or total_len >= c.solid_min_length_px:
                # Only fit a degree-2 curve when the boundary reaches the lower half,
                # avoiding wild quadratic extrapolation from far-only fragments.
                allow_curve = (has_solid or len(chain) >= 3) and (y_bot >= 0.55 * self.h)
                poly = fit_path(xs, ys, self.h, allow_curve=allow_curve)
                is_div = False
                if c.yellow_divider and self._yellow_mask is not None and len(xs) > 0:
                    y_frac = float(np.mean(self._yellow_mask[ys, xs] > 0))
                    is_div = y_frac >= 0.30
                candidates.append(_BoundaryCandidate(poly, y_top, y_bot, total_len,
                                                     is_dashed=not has_solid, is_divider=is_div))
        return candidates

    def _eval_ys(self) -> np.ndarray:
        """Multi-distance rows for evaluating boundary ordering, width, and continuity."""
        y_top = max(float(self.visible_top), 0.45 * self.h)
        y_bot = 0.85 * self.h
        if y_bot <= y_top + 10.0:
            return np.array([0.85 * self.h])
        return np.linspace(y_top, y_bot, 4)

    def _pair_width(self, p_left: np.ndarray, p_right: np.ndarray, ys: np.ndarray) -> tuple[bool, float]:
        """Check whether (p_left, p_right) is a geometrically valid lane pair
        across all rows in `ys`. Returns (is_valid, mean_width)."""
        c = self.cfg
        xl = np.polyval(p_left, ys)
        xr = np.polyval(p_right, ys)
        ws = xr - xl
        if np.any(ws <= 10.0):
            return False, 0.0
        w_mean = float(np.mean(ws))
        cfg_w = 2.0 * float(c.half_lane_px)
        cur_w = 2.0 * float(self.half_lane)
        if not (0.45 * cfg_w <= w_mean <= 1.55 * cfg_w):
            return False, w_mean
        if not (0.45 * cur_w <= w_mean <= 1.55 * cur_w):
            return False, w_mean
        if float(np.max(ws) - np.min(ws)) > 0.55 * max(w_mean, cfg_w):
            return False, w_mean
        return True, w_mean

    def _find_outer_boundaries(
        self,
        candidates: list[_BoundaryCandidate],
        left_cand: _BoundaryCandidate | None,
        right_cand: _BoundaryCandidate | None,
        ys: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Find adjacent-lane outer road boundaries if visible (tolerant of curve foreshortening)."""
        outer_left = None
        outer_right = None
        cur_w = 2.0 * float(self.half_lane)
        if left_cand is not None:
            xl_ys = np.polyval(left_cand.poly, ys)
            best_ol = None
            for cand in candidates:
                if cand is left_cand or cand is right_cand or cand.is_divider:
                    continue
                ws = xl_ys - np.polyval(cand.poly, ys)
                w_mean = float(np.mean(ws))
                if np.all(ws > 8.0) and 0.40 * cur_w <= w_mean <= 1.85 * cur_w:
                    if best_ol is None or abs(w_mean - cur_w) < best_ol[0]:
                        best_ol = (abs(w_mean - cur_w), cand.poly)
            if best_ol is not None:
                outer_left = best_ol[1]
        if right_cand is not None:
            xr_ys = np.polyval(right_cand.poly, ys)
            best_or = None
            for cand in candidates:
                if cand is left_cand or cand is right_cand or cand.is_divider:
                    continue
                ws = np.polyval(cand.poly, ys) - xr_ys
                w_mean = float(np.mean(ws))
                if np.all(ws > 8.0) and 0.40 * cur_w <= w_mean <= 1.85 * cur_w:
                    if best_or is None or abs(w_mean - cur_w) < best_or[0]:
                        best_or = (abs(w_mean - cur_w), cand.poly)
            if best_or is not None:
                outer_right = best_or[1]
        return outer_left, outer_right

    def _assign_single_boundary(
        self,
        candidates: list[_BoundaryCandidate],
        ys: np.ndarray,
    ) -> tuple[_BoundaryCandidate | None, str | None, float]:
        """Assign a single boundary (when no valid pair exists) to 'left' or 'right',
        or return (None, None, low_conf) when two interpretations are plausibly ambiguous."""
        c = self.cfg
        y_ref = float(ys[-1])
        car_x = self.w / 2.0
        has_prev_l = self.prev_left_poly is not None and self.left_age <= c.boundary_memory_frames
        has_prev_r = self.prev_right_poly is not None and self.right_age <= c.boundary_memory_frames

        # 0. When yellow_divider mode is active, a plausible yellow center divider is
        # unambiguously the LEFT boundary of the driven right lane (never right edge).
        tracking_center = self.prev_poly is not None and self.missed <= c.memory_frames
        prev_c_ref = float(np.polyval(self.prev_poly, y_ref)) if tracking_center else car_x

        if c.yellow_divider:
            dividers = []
            for cand in candidates:
                if not cand.is_divider:
                    continue
                implied_c = float(np.polyval(cand.poly, y_ref)) + self.half_lane
                if not (0.0 <= implied_c <= 1.35 * float(self.w)):
                    continue
                if tracking_center and abs(implied_c - prev_c_ref) > 0.9 * self.half_lane:
                    continue
                dividers.append(cand)
            if dividers:
                best_div = max(dividers, key=lambda cand: cand.total_len)
                return best_div, "left", 0.90

        # 1. Try matching against recently tracked boundary identities first.
        # This preserves left/right identity when a divider crosses image center in a turn,
        # while ignoring stale/diverged priors that are far from the actual candidate.
        best_match: tuple[float, _BoundaryCandidate, str] | None = None
        ambiguous = False
        for cand in candidates:
            xs = np.polyval(cand.poly, ys)
            err_l = float(np.mean(np.abs(xs - np.polyval(self.prev_left_poly, ys)))) if has_prev_l else float("inf")
            err_r = float(np.mean(np.abs(xs - np.polyval(self.prev_right_poly, ys)))) if has_prev_r else float("inf")
            x_ref = float(xs[-1])

            left_plausible = (-0.25 * self.w) <= (x_ref + self.half_lane) <= (1.35 * self.w)
            right_plausible = (-0.35 * self.w) <= (x_ref - self.half_lane) <= (1.25 * self.w)

            match_l = err_l <= c.boundary_match_px and left_plausible
            match_r = err_r <= c.boundary_match_px and right_plausible
            if match_l and match_r and abs(err_l - err_r) < 30.0:
                ambiguous = True
                continue
            if match_l and (not match_r or err_l + 30.0 <= err_r):
                if best_match is None or err_l < best_match[0]:
                    best_match = (err_l, cand, "left")
            elif match_r and (not match_l or err_r + 30.0 <= err_l):
                if best_match is None or err_r < best_match[0]:
                    best_match = (err_r, cand, "right")

        if best_match is not None:
            return best_match[1], best_match[2], 0.85
        if ambiguous:
            return None, None, 0.2

        # 2. No matching recent boundary history (fresh start or stale/wrong prior):
        # classify relative to the car (or previous center when edge_side_from_car is False).
        center_ref = car_x if c.edge_side_from_car else self.expected_x(y_ref)
        closest = min(candidates, key=lambda cand: abs(float(np.polyval(cand.poly, y_ref)) - center_ref))
        x_closest = float(np.polyval(closest.poly, y_ref))
        d = x_closest - center_ref
        if c.single_edge_ambiguity_px > 0.0 and abs(d) < c.single_edge_ambiguity_px:
            return None, None, 0.25
        side = "left" if d < 0 else "right"
        implied_c = x_closest + self.half_lane if side == "left" else x_closest - self.half_lane
        if not (-0.15 * self.w <= implied_c <= 1.15 * self.w):
            return None, None, 0.25
        return closest, side, 0.75

    def detect(self, bird_bgr: np.ndarray, visible_top: int = 0) -> Detection:
        """Find the center path. visible_top = bird's-eye row where the road
        ends (from the horizon estimate); nothing above it is used."""
        c = self.cfg
        self.visible_top = int(visible_top)
        white, edge = self.masks(bird_bgr)
        if self.visible_top > 0:
            white[: self.visible_top] = 0
            edge[: self.visible_top] = 0

        if c.road_check and not self.is_dark_road(bird_bgr):
            # Not a dark road in front of us (e.g. a light floor): do not trust any line.
            return self._no_cue(white, edge)

        # Suppress horizontal cross-road bands (e.g. checkered start/finish lines) so they
        # cannot bridge or corrupt vertical lane boundaries.
        row_frac = (edge > 0).mean(axis=1)
        cross_rows = row_frac > 0.35
        if np.any(cross_rows):
            edge_clean = edge.copy()
            edge_clean[cross_rows] = 0
        else:
            edge_clean = edge

        # Solid edge lines: long, non-horizontal blobs in the edge mask.
        edge_blobs, edge_labels = self._blobs(edge_clean)
        solid_ids = set()
        solids: list[Blob] = []
        edge_line_blobs: list[Blob] = []
        for i, b in enumerate(edge_blobs, start=1):
            if b is None:
                continue
            if b.thickness > c.line_max_thickness_px or b.angle > c.solid_max_angle_deg:
                continue
            if b.length >= c.solid_min_length_px:
                solid_ids.add(i)
                solids.append(b)
                edge_line_blobs.append(b)
            elif not c.dashed_center and b.length >= 20.0 and b.length >= 1.2 * max(b.width, 1.0):
                edge_line_blobs.append(b)

        tracking = self.prev_poly is not None and self.missed <= c.memory_frames
        gate = c.center_gate_px if tracking else self.w / 3.0  # wide search after a loss

        dashes: list[Blob] = []
        if c.dashed_center:
            # Real-mat mode: short, thin, elongated white blobs not part of a solid line.
            white_blobs, _ = self._blobs(white)
            for b in white_blobs:
                if b is None:
                    continue
                if b.length > c.dash_max_length_px or b.width > c.dash_max_width_frac * self.w:
                    continue
                if b.thickness > c.line_max_thickness_px:
                    continue
                if b.length < 1.5 * max(b.width, 1.0):
                    continue  # blob, not a dash
                if b.angle > c.dash_max_angle_deg:
                    continue  # lies across the road (stop line, checkered start line, curb)
                if edge_labels[int(b.cy), int(b.cx)] in solid_ids:
                    continue
                if abs(b.cx - self.expected_x(b.cy)) > gate:
                    continue
                dashes.append(b)
            dashes = self.best_chain(dashes)
            if len(dashes) == 1 and not tracking:
                dashes = []   # a single short white mark is not enough to start following a line

        new_poly = None
        support = self.h - 1
        left_poly = right_poly = None
        outer_left_poly = outer_right_poly = None
        left_top = right_top = self.h - 1
        left_measured = right_measured = False
        confidence = 1.0
        source = None

        if dashes:
            xs = np.concatenate([b.xs for b in dashes])
            ys = np.concatenate([b.ys for b in dashes])
            new_poly = fit_path(xs, ys, self.h, allow_curve=len(dashes) >= 3)
            source = CENTER
            support = int(ys.min())

        if not dashes and solids and c.solid_center:
            center_blob = self.solid_center_line(solids, tracking and self.solid_mode, gate)
            if center_blob is not None:
                solids = [b for b in solids if b is not center_blob]
                edge_line_blobs = [b for b in edge_line_blobs if b is not center_blob]
                new_poly = fit_path(center_blob.xs, center_blob.ys, self.h)
                source = CENTER
                support = int(center_blob.ys.min())

        # Build boundary candidates
        if not c.dashed_center:
            candidates = self._chain_boundary_blobs(edge_line_blobs)
        else:
            candidates = [
                _BoundaryCandidate(fit_path(b.xs, b.ys, self.h), int(b.ys.min()), int(b.ys.max()), b.length, False)
                for b in solids
            ]

        ys_eval = self._eval_ys()
        y_ref = float(ys_eval[-1])

        if candidates:
            if new_poly is not None:
                # Center line already found (real mat): pick closest valid left & right boundaries around it.
                center_ref = float(np.polyval(new_poly, y_ref))
                left_cand = right_cand = None
                left_d = right_d = None
                for cand in candidates:
                    d = float(np.polyval(cand.poly, y_ref)) - center_ref
                    if d < 0 and (left_d is None or d > left_d):
                        left_d, left_cand = d, cand
                    elif d >= 0 and (right_d is None or d < right_d):
                        right_d, right_cand = d, cand
                if left_cand is not None:
                    left_poly, left_top, left_measured = left_cand.poly, left_cand.y_top, True
                if right_cand is not None:
                    right_poly, right_top, right_measured = right_cand.poly, right_cand.y_top, True
                if left_poly is not None and right_poly is not None:
                    ok, w_mean = self._pair_width(left_poly, right_poly, ys_eval)
                    if ok:
                        self.half_lane = 0.8 * self.half_lane + 0.2 * (w_mean / 2.0)
                outer_left_poly, outer_right_poly = self._find_outer_boundaries(candidates, left_cand, right_cand, ys_eval)
            else:
                # Lane-boundary mode (or no dashes seen): match a valid boundary pair for the same lane.
                best_pair: tuple[float, _BoundaryCandidate, _BoundaryCandidate, float] | None = None
                car_x = self.w / 2.0
                has_prev = self.prev_poly is not None and self.missed <= c.boundary_memory_frames
                has_prev_l = self.prev_left_poly is not None and self.left_age <= c.boundary_memory_frames
                has_prev_r = self.prev_right_poly is not None and self.right_age <= c.boundary_memory_frames

                for i in range(len(candidates)):
                    for j in range(len(candidates)):
                        if i == j:
                            continue
                        ci, cj = candidates[i], candidates[j]
                        # In yellow-divider mode, the yellow center divider is ALWAYS the
                        # left boundary of the driven right lane — never pair it as right edge.
                        if c.yellow_divider and cj.is_divider and not ci.is_divider:
                            continue
                        ok, w_mean = self._pair_width(ci.poly, cj.poly, ys_eval)
                        if not ok:
                            continue
                        mid_xs = 0.5 * (np.polyval(ci.poly, ys_eval) + np.polyval(cj.poly, ys_eval))
                        width_cost = 0.3 * abs(w_mean - 2.0 * self.half_lane)
                        div_bonus = -60.0 if (c.yellow_divider and ci.is_divider and not cj.is_divider) else 0.0
                        if has_prev:
                            mid_jump = float(np.mean(np.abs(mid_xs - np.polyval(self.prev_poly, ys_eval))))
                            # Reject pairs that jump into an adjacent lane (unless anchored by
                            # an explicit yellow divider on the left).
                            if mid_jump > 0.75 * self.half_lane and not (c.yellow_divider and ci.is_divider):
                                continue
                            ci_xs = np.polyval(ci.poly, ys_eval)
                            cj_xs = np.polyval(cj.poly, ys_eval)
                            if has_prev_l and not (c.yellow_divider and ci.is_divider):
                                prev_l_xs = np.polyval(self.prev_left_poly, ys_eval)
                                err_ci_l = float(np.mean(np.abs(ci_xs - prev_l_xs)))
                                err_cj_l = float(np.mean(np.abs(cj_xs - prev_l_xs)))
                                if err_cj_l <= c.boundary_match_px and err_cj_l + 30.0 < err_ci_l:
                                    continue
                            if has_prev_r and not (c.yellow_divider and ci.is_divider):
                                prev_r_xs = np.polyval(self.prev_right_poly, ys_eval)
                                err_ci_r = float(np.mean(np.abs(ci_xs - prev_r_xs)))
                                err_cj_r = float(np.mean(np.abs(cj_xs - prev_r_xs)))
                                if err_ci_r <= c.boundary_match_px and err_ci_r + 30.0 < err_cj_r:
                                    continue
                            cont_cost = mid_jump
                            if has_prev_l:
                                cont_cost += 0.4 * float(np.mean(np.abs(ci_xs - np.polyval(self.prev_left_poly, ys_eval))))
                            if has_prev_r:
                                cont_cost += 0.4 * float(np.mean(np.abs(cj_xs - np.polyval(self.prev_right_poly, ys_eval))))
                            score = cont_cost + width_cost + div_bonus
                        else:
                            xl_ref = float(np.polyval(ci.poly, y_ref))
                            xr_ref = float(np.polyval(cj.poly, y_ref))
                            contains_car = -40.0 if (xl_ref <= car_x <= xr_ref) else 0.0
                            score = abs(float(mid_xs[-1]) - car_x) + width_cost + contains_car + div_bonus
                        if best_pair is None or score < best_pair[0]:
                            best_pair = (score, ci, cj, w_mean)

                if best_pair is not None:
                    _, left_cand, right_cand, w_mean = best_pair
                    left_poly, left_top, left_measured = left_cand.poly, left_cand.y_top, True
                    right_poly, right_top, right_measured = right_cand.poly, right_cand.y_top, True
                    new_poly = (left_poly + right_poly) / 2.0
                    source = EDGES
                    support = max(left_top, right_top)
                    confidence = 1.0
                    self.half_lane = 0.8 * self.half_lane + 0.2 * (w_mean / 2.0)
                    outer_left_poly, outer_right_poly = self._find_outer_boundaries(candidates, left_cand, right_cand, ys_eval)
                else:
                    cand, side, conf = self._assign_single_boundary(candidates, ys_eval)
                    confidence = conf
                    if cand is not None and side == "left":
                        left_poly, left_top, left_measured = cand.poly, cand.y_top, True
                        new_poly = left_poly + np.array([0.0, 0.0, self.half_lane])
                        source = ONE_EDGE
                        support = left_top
                        outer_left_poly, outer_right_poly = self._find_outer_boundaries(candidates, cand, None, ys_eval)
                    elif cand is not None and side == "right":
                        right_poly, right_top, right_measured = cand.poly, cand.y_top, True
                        new_poly = right_poly - np.array([0.0, 0.0, self.half_lane])
                        source = ONE_EDGE
                        support = right_top
                        outer_left_poly, outer_right_poly = self._find_outer_boundaries(candidates, None, cand, ys_eval)

        # Update temporal boundary identity memory
        if left_measured and left_poly is not None:
            self.prev_left_poly = left_poly
            self.left_age = 0
        else:
            self.left_age += 1
        if right_measured and right_poly is not None:
            self.prev_right_poly = right_poly
            self.right_age = 0
        else:
            self.right_age += 1

        self.solid_mode = source == CENTER and not dashes      # following a solid center line
        if new_poly is None:
            return self._no_cue(white, edge, left_poly, right_poly, left_top, right_top, confidence=confidence)
        if self.prev_poly is not None and self.missed <= c.memory_frames:
            new_poly = c.smoothing * self.prev_poly + (1.0 - c.smoothing) * new_poly
        self.prev_poly = new_poly
        self.support_top = support
        self.missed = 0
        return Detection(
            source, self.prev_poly, left_poly, right_poly, len(dashes),
            self.visible_top, self.support_top, self.half_lane, left_top, right_top,
            white, edge, confidence=confidence,
            left_measured=left_measured, right_measured=right_measured,
            outer_left_poly=outer_left_poly, outer_right_poly=outer_right_poly,
        )

    def solid_center_line(self, solids: list[Blob], tracking: bool, gate: float) -> Blob | None:
        """The solid line that is the center line, or None (see detect())."""
        y_ref = 0.85 * self.h
        xs = [float(np.polyval(fit_path(b.xs, b.ys, self.h), y_ref)) for b in solids]
        if tracking:                     # continue a solid center line already followed
            expected = self.expected_x(y_ref)
            best = min(range(len(solids)), key=lambda i: abs(xs[i] - expected))
            if abs(xs[best] - expected) <= gate:
                return solids[best]
        for i, x in enumerate(xs):
            left = [xo for j, xo in enumerate(xs) if j != i and xo < x - 0.5 * self.cfg.half_lane_px]
            right = [xo for j, xo in enumerate(xs) if j != i and xo > x + 0.5 * self.cfg.half_lane_px]
            if left and right:
                return solids[i]
        return None

    def is_dark_road(self, bird_bgr: np.ndarray) -> bool:
        """The track road is dark blue-grey. The ROI counts as road if its median
        brightness is low OR its median color saturation is high (blue), so a
        light grey floor with cracks and marks is rejected. Only the part right in
        front of the car is checked (road_check_frac of the bird height): the far
        part may include the room when the camera tilts."""
        start = max(self.visible_top, int(self.h * (1.0 - self.cfg.road_check_frac)))
        near = bird_bgr[start:]
        hsv = cv2.cvtColor(near, cv2.COLOR_BGR2HSV)
        inside = hsv[..., 2] > 0           # ignore black pixels outside the camera frame
        if not inside.any():
            return False
        v = float(np.median(hsv[..., 2][inside]))
        s = float(np.median(hsv[..., 1][inside]))
        return v <= self.cfg.road_v_max or s >= self.cfg.road_s_min

    def _no_cue(
        self, white, edge, left_poly=None, right_poly=None, left_top=0, right_top=0, confidence: float = 0.0
    ) -> Detection:
        self.missed += 1
        source = MEMORY if (self.prev_poly is not None and self.missed <= self.cfg.memory_frames) else LOST
        return Detection(
            source, self.prev_poly, left_poly, right_poly, 0,
            self.visible_top, self.support_top, self.half_lane, left_top, right_top,
            white, edge, confidence=confidence,
            left_measured=False, right_measured=False,
        )
