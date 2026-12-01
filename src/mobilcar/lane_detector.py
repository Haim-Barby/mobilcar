"""Lane detection on the bird's-eye image (REQ-04, REQ-05, REQ-06).

Output: the estimated path of the road's center line as a polynomial
x = f(y) in bird's-eye pixels (y = 0 is far, y = bird_height - 1 is next to the car).

Cue priority:
  1. "center"   - white dashes of the center line (REQ-04, primary cue)
  2. "edges"    - midpoint of the two solid edge lines (REQ-05)
  3. "one_edge" - one solid edge line shifted by half a lane (REQ-06, turns)
  4. "memory"   - nothing found, reuse the previous path for a few frames
                  (a gap between dashes)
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
        self.prev_poly: np.ndarray | None = None
        self.missed = 0
        self.half_lane = float(cfg.half_lane_px)
        self.visible_top = 0
        self.support_top = bird_height - 1
        self.solid_mode = False

    def reset(self) -> None:
        self.prev_poly = None
        self.missed = 0
        self.half_lane = float(self.cfg.half_lane_px)
        self.visible_top = 0
        self.support_top = self.h - 1
        self.solid_mode = False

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
        # Colored curbs: red (hue near 0/180) or yellow (hue ~15-35), saturated.
        red = ((h <= 10) | (h >= 170)) & (s >= c.curb_s_min) & (v >= c.curb_v_min)
        yellow = (h >= 15) & (h <= 35) & (s >= c.curb_s_min) & (v >= c.curb_v_min)
        curb = (red | yellow).astype(np.uint8) * 255
        k3 = np.ones((3, 3), np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k3)
        edge = cv2.morphologyEx(cv2.bitwise_or(white, curb), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return white, edge

    def _blobs(self, mask: np.ndarray) -> tuple[list[Blob], np.ndarray]:
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs: list[Blob] = []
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
            blobs.append(Blob(xs, ys, length, min(rw, rh), angle, len(xs) / length, (float(vx), float(vy)), float(cents[i][0]), float(cents[i][1])))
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

        # Solid edge lines: long blobs in the edge mask.
        edge_blobs, edge_labels = self._blobs(edge)
        solid_ids = set()
        solids: list[Blob] = []
        for i, b in enumerate(edge_blobs, start=1):
            if b is not None and b.length >= c.solid_min_length_px \
                    and b.thickness <= c.line_max_thickness_px:
                solid_ids.add(i)
                solids.append(b)

        # Dashes: short, thin, elongated white blobs that are not part of a solid line.
        white_blobs, _ = self._blobs(white)
        tracking = self.prev_poly is not None and self.missed <= c.memory_frames
        gate = c.center_gate_px if tracking else self.w / 3.0  # wide search after a loss
        dashes: list[Blob] = []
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

        new_poly = None
        support = self.h - 1
        left_poly = right_poly = None
        left_top = right_top = self.h - 1
        source = None

        dashes = self.best_chain(dashes)
        if len(dashes) == 1 and not tracking:
            dashes = []   # a single short white mark is not enough to start following a line
        if dashes:
            xs = np.concatenate([b.xs for b in dashes])
            ys = np.concatenate([b.ys for b in dashes])
            new_poly = fit_path(xs, ys, self.h, allow_curve=len(dashes) >= 3)
            source = CENTER
            support = int(ys.min())
        if not dashes and solids and c.solid_center:
            # v0.5: a SOLID center line (the simulator draws most center lines
            # solid). It is STARTED only when a solid line lies on each side
            # of it (both edges and a center line in view); then it is
            # followed while it stays within the center gate. A single edge
            # line near the expected center is never taken for the center
            # (on the course mat that put the "center" on an edge line).
            center_blob = self.solid_center_line(solids, tracking and self.solid_mode, gate)
            if center_blob is not None:
                solids = [b for b in solids if b is not center_blob]
                new_poly = fit_path(center_blob.xs, center_blob.ys, self.h)
                source = CENTER
                support = int(center_blob.ys.min())
        if solids:
            y_ref = 0.85 * self.h
            if new_poly is not None:                        # dashes seen: sides from the center line
                center_ref = float(np.polyval(new_poly, y_ref))
            elif c.edge_side_from_car:
                # v0.6: no dashes: a line to the right of the CAR is the right edge
                # (while the car is on the road). The previous estimate drifts,
                # and a single edge line was then given the wrong side.
                center_ref = self.w / 2.0
            else:
                center_ref = self.expected_x(y_ref)
            left_best = right_best = None
            for b in solids:
                p = fit_path(b.xs, b.ys, self.h)
                x_ref = float(np.polyval(p, y_ref))
                d = x_ref - center_ref
                if d < 0 and (left_best is None or d > left_best[0]):
                    left_best = (d, p, int(b.ys.min()))
                elif d >= 0 and (right_best is None or d < right_best[0]):
                    right_best = (d, p, int(b.ys.min()))
            left_poly = left_best[1] if left_best else None
            right_poly = right_best[1] if right_best else None
            left_top = left_best[2] if left_best else self.h - 1
            right_top = right_best[2] if right_best else self.h - 1
            if left_poly is not None and right_poly is not None:
                width = (np.polyval(right_poly, y_ref) - np.polyval(left_poly, y_ref)) / 2.0
                if 0.5 * c.half_lane_px < width < 1.5 * c.half_lane_px:
                    self.half_lane = 0.8 * self.half_lane + 0.2 * width  # learn the real lane width
            if new_poly is None:
                if left_poly is not None and right_poly is not None:
                    new_poly = (left_poly + right_poly) / 2.0
                    source = EDGES
                    support = max(left_top, right_top)
                elif left_poly is not None:
                    new_poly = left_poly + np.array([0, 0, self.half_lane])
                    source = ONE_EDGE
                    support = left_top
                elif right_poly is not None:
                    new_poly = right_poly - np.array([0, 0, self.half_lane])
                    source = ONE_EDGE
                    support = right_top

        self.solid_mode = source == CENTER and not dashes      # following a solid center line
        if new_poly is None:
            return self._no_cue(white, edge, left_poly, right_poly, left_top, right_top)
        if self.prev_poly is not None and self.missed <= c.memory_frames:
            new_poly = c.smoothing * self.prev_poly + (1.0 - c.smoothing) * new_poly
        self.prev_poly = new_poly
        self.support_top = support
        self.missed = 0
        return Detection(source, self.prev_poly, left_poly, right_poly, len(dashes), self.visible_top, self.support_top, self.half_lane, left_top, right_top, white, edge)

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

    def _no_cue(self, white, edge, left_poly=None, right_poly=None, left_top=0, right_top=0) -> Detection:
        self.missed += 1
        source = MEMORY if (self.prev_poly is not None and self.missed <= self.cfg.memory_frames) else LOST
        return Detection(source, self.prev_poly, left_poly, right_poly, 0, self.visible_top, self.support_top, self.half_lane, left_top, right_top, white, edge)
