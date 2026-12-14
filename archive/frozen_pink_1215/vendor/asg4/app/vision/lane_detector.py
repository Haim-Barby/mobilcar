"""Image-space road detector (stage 3a).

Target: the ROAD CENTRE, i.e. the dashed middle line. The whole road between the
two edge lines is drivable (a lane exit means crossing an edge line), so this is
the line the controller follows and the overlay draws in yellow.

Pipeline per frame (all at proc size, default 640x360):
1. Resize, then HSV only on thin bands around N scan rows (fast).
2. Per row: white runs (line paint) of plausible width, and for each run which
   side has asphalt: left edge with the road on its right ("L"), right edge with
   the road on its left ("R"), asphalt on both sides ("I", the dashed centre
   line), red beside it ("C", a curb, so an edge) or unknown ("U").
3. Three-line road model: with road centre c and one lane width w(y) =
   a*(y - y0), lines sit at c - w (left edge), c (centre) and c + w (right edge).
   Every run proposes centre candidates; each candidate is scored by how many
   runs land where the model expects lines, with matching types, minus runs
   inside a lane, minus distance to the prior beyond one lane width
   (the car normally drives in one lane, off the road centre).
4. A small dynamic programme picks one candidate per row (or skips the row).
   Transitions are second order: a path carries its slope dx/dy and the next
   row is predicted by extending it, so lines that bend hard on sharp turns
   are followed; young paths lean on convergence towards the vanishing point.
5. Lane width in px changes a lot with camera pitch, so before step 3 a vote
   over type-compatible run pairs scales w(y) for this frame; after step 4 the
   width line is re-fitted from rows where two lines were matched, and steps
   3-4 run again with it.
6. Centre points (the dashed line itself where seen, otherwise edge midpoints
   or one edge +- w; dark_on_light, S9d: a chain of dash components on the ground
   replaces them when one exists, see _dash_chain) are fitted with a degree<=2 polynomial x(y), robust by
   consensus over all minimal point subsets.
7. Ground width model (S8b) for the BEV camera's per-frame pitch: the row gaps
   of step 5 are horizontal, but where the road crosses a row at an angle psi
   (bends, heading error) the gap is the lane width / cos psi, which biased the
   pitch on bends (median horizon -10 px in the sim). The gaps are corrected by
   cos psi of the centre line on the ground and re-fitted. Matching (steps 3-5)
   keeps the horizontal model, because it matches along rows.

The detector returns the raw points as well, so the BEV stage (S7) only adds a
transform on top. It holds no state: temporal smoothing is in lane_filter.py,
which feeds its prediction back as `prior`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.vision.camera_model import CameraModel
from app.vision.lane_state import LaneState, describe_poly

DEFAULT_CONFIG = Path(__file__).parent / "config" / "real.yaml"

OFFSETS = np.array([-1.0, 0.0, 1.0])     # left edge, centre line, right edge, in lane widths from c
OFFSET_W = np.array([0.8, 1.0, 0.8])
TYPE_L, TYPE_R, TYPE_I, TYPE_U, TYPE_C = 0, 1, 2, 3, 4
# compatibility[run type, offset]
TYPE_COMPAT = np.array([
    #  left  centre right
    [1.0, 0.15, 0.15],   # L: asphalt on its right only
    [0.15, 0.15, 1.0],   # R: asphalt on its left only
    [0.15, 1.0, 0.15],   # I: asphalt on both sides
    [0.6, 0.7, 0.6],     # U: unknown
    [0.8, 0.05, 0.8],    # C: curb (red beside it) or a long solid line, so an edge, never the centre
])
# width vote (_vote_scale): how well a run type fits as left edge / centre / right edge, by type index
VOTE_LEFT = np.array([1.0, 0.0, 0.0, 0.3, 1.0])
VOTE_RIGHT = np.array([0.0, 1.0, 0.0, 0.3, 1.0])
VOTE_MID = np.array([0.0, 0.0, 1.0, 0.3, 0.0])
W_CENTRE, W_PAIR, W_EDGE = 1.0, 0.8, 0.4   # centre-point weights by evidence
INLIER_TOL = 0.12                          # fit inlier residual, fraction of w(y)


@dataclass(frozen=True)
class DetectorConfig:
    proc_w: int = 640
    proc_h: int = 360
    vp_x: float = 0.524 * 640
    vp_y: float = 0.498 * 360
    k_width: float = 2.47           # one lane: w(y) = k * (y - vp_y)
    white_lo: tuple = (0, 0, 147)
    white_hi: tuple = (179, 57, 255)
    white_v_rel: float = 3.0        # dark frames: V threshold = clamp(rel * median V of the scan bands,
    white_v_min: float = 110.0      #   white_v_min, white_lo V), so paint is still found
    asphalt_lo: tuple = (95, 30, 27)
    asphalt_hi: tuple = (131, 129, 90)
    red_ranges: tuple = (((0, 110, 90), (8, 255, 255)), ((170, 110, 90), (179, 255, 255)))
    curb_red_frac: float = 0.12     # red share beside a run that makes it a curb
    solid_rows: int = 6             # a chain of runs in this many consecutive scan rows is a solid line ...
    solid_near: int = 5             # ... if it starts within the nearest rows (far dashes blur together)
    solid_min_z: float = 0.45       # ... and covers this much ground (lane widths, nominal camera): near the
                                    #   car one 0.29-lane-width dash spans 7 scan rows (S8b); shorter = unsure
    dash_max_rows: int = 4          # longest segment that can still be one dash ...
    dash_max_z: float = 0.35        # ... or one that covers no more ground than this (lane widths)
    scan_top: float = 0.575         # fraction of height, far scan row
    scan_bottom: float = 0.975      # near scan row
    n_rows: int = 14
    band: int = 2                   # rows above/below each scan row
    near_row: float = 335.0         # proc px, where lateral error is measured
    mid_row: float = 290.0
    far_row: float = 245.0
    max_run_frac: float = 0.22      # widest accepted run, fraction of w(y)
    min_run_px: int = 2
    match_tol: float = 0.10         # line match tolerance, fraction of w(y) ...
    match_tol_px: float = 3.0       # ... plus this many px
    side_win: tuple = (0.05, 0.25)  # asphalt check window beside a run, fraction of w(y)
    asphalt_hi_frac: float = 0.45
    asphalt_lo_frac: float = 0.15
    side_blur: int = 1              # horizontal box blur (px) before the asphalt / red masks: sensor noise
                                    #   makes the hue of dark navy jump (S8b, sim seed 1); 0/1 = off. White is unblurred.
    inside_pen: float = 0.5         # per run lying inside a lane
    prior_gain: float = 0.6         # per lane width beyond prior_free away from the prior (capped)
    prior_free: float = 1.0         # lane widths around the prior with no cost (the car drives in a lane)
    trans_sigma: float = 0.18       # row-to-row tolerance around the slope-extended prediction, fraction of w(y)
    young_vp: float = 0.5           # weight of vanishing-point convergence in a path's prediction: young_vp ** (points - 1)
    slope_sigma: float = 0.35       # tolerance grows with |carried slope| (nearly horizontal lines bend fast)
    slope_blend: float = 0.5        # carried slope = blend * last step + (1 - blend) * previous slope
    trans_cap: float = 3.0
    skip_pen: float = 0.3
    max_skip: int = 3
    top_k: int = 8
    width_slope_range: tuple = (0.5, 1.6)   # refined width slope, fraction of k_width
    vote_min: float = 1.5           # vote density needed to trust the per-frame width scale
    width_y0_tol: float = 60.0      # refined width zero row, px from vp_y (pitch moves it)
    edge_min_zspan: float = 0.5     # single-edge centre (S8d): ground Z span (lane widths) the edge needs
    edge_max_slope: float = 1.73    #   for the normal offset; |dX/dZ| cap = tan 60 deg
    # S9c: mat polarity. light_on_dark = the dark mat with white paint (S1-S9, the sim);
    # dark_on_light = the hand-drawn race mat (white paper, black marker lines); auto = decide
    # once from the scan bands' median V over the first frames (and again after reset()).
    polarity: str = "light_on_dark"
    paper_pct: float = 75.0         # dark_on_light: paper level = this percentile of V in the scan bands
    line_v_rel: float = 0.55        #   line paint: V <= rel * paper level ...
    line_s_max: int = 255           #   ... and S <= this (near-black pixels have noisy S, so off by default)
    road_v_rel: float = 0.8         #   road surface (paper): V >= rel * paper level ...
    road_s_max: int = 60            #   ... and S <= this (brown wood / coloured floor is out)
    line_sat_delta: float = 0.0     # S14z: coloured ink (blue / red / green marker) is a line too: S >= the band's
                                    #   paper S (median S of that scan band) + this, any hue. 0 = off (black-only
                                    #   test, bit for bit). Friend's board: blue ink V 0.74-0.92 x paper (fails
                                    #   line_v_rel), S 150-250 vs paper median 16-71 (the paper itself reads bluish)
    line_sat_min: float = 0.0       #   ... and S >= this absolute floor (0 = none). Road then: S < the line threshold
    line_sat_skip_h: tuple = (8, 55)  # ... and hue NOT in [lo, hi] (OpenCV 0-179): wood / beige floor and skin are
                                    #   saturated and warm (093559 at delta 60: H 10-20, S 82-114); as ink they would
                                    #   also hide the floor from paper_guard. Blue / green / purple / red (H <= 7,
                                    #   >= 170) ink stays; orange / yellow / brown ink is not seen. (0, -1) = no skip
    auto_v_lo: float = 100.0        # auto: median band V below this -> light_on_dark, above auto_v_hi ->
    auto_v_hi: float = 125.0        #   dark_on_light; in between (hysteresis band) keep collecting
    auto_frames: int = 5            #   frames whose median of medians decides
    auto_rule: str = "median_v"     # S14y: what auto votes with. median_v = the median band V (above, absolute:
                                    #   beige floor in view at start, 095802, gave 99 and voted the dark mat);
                                    #   contrast = per scan band median V / p98 V, median over the bands. Paper fills
                                    #   most of the view, so its median sits near its brightest pixels (0.75-0.90 at
                                    #   start on every board and room, floor or lamp gradient in view); the dark
                                    #   mat's paint is thin and bright (S1 videos 0.30-0.37, old dark sim <= 0.68)
    auto_contrast: float = 0.72     #   contrast: paper when the median vote is >= this
    indirect_w: float = 0.1         # dark_on_light: fit weight factor of edge-derived centre points
                                    #   when >= 3 dash points exist (hand-drawn lanes differ in width)
    dash_chain: bool = True         # dark_on_light (S9d): a chain of >= 2 dash components (measured
                                    #   on the ground) gives the centre points instead of the path
    dash_min_px: int = 12           #   smallest dash component (px area): marker specks are noise
    dash_max_len: float = 0.8       #   longest dash on the ground, lane widths
    dash_link: float = 1.2          #   longest gap centroid to centroid on the ground, lane widths
    dash_angle: float = 35.0        #   step direction vs dash axis (deg)
    dash_aspect: float = 1.6        #   a dash needs this length/width ratio for its axis to count
    dash_gap: float = 0.3           #   end-to-end gap / mean dash length at least this: a hand-drawn
                                    #   solid line breaks into pieces with tiny gaps between them
    dash_len_w: float = 0.1         #   chain choice: score = dash_len_w * dashes - lane widths from the prior
    dash_flat: float = 10.0         #   a step this close to horizontal (deg) ends the chain: x(y)
                                    #   cannot follow it, and the mat's far side lies flat on the horizon
    dash_solid_guard: bool = False  # S14v: a chain link whose image segment crosses a solid line component
                                    #   is cut (the car at the outer line: marks beyond it on the paper
                                    #   border / floor bent a false trusted lane outward). Off = S14t bit for bit
    # S13d-b clutter guard (dark_on_light only; off = the S13d detector bit for bit): a detection
    # is dropped (the filter holds) when its road centre does not lie on the paper. Facing the
    # floor beyond the board edge, the centre implied from the board's edge line, or a chain of
    # dark marks on the floor, lands on the floor: about as bright as the paper (V 140-200 vs
    # 180-240), so the global road test took it for road, but locally darker and warm-tinted.
    # Floor colour: wood / beige / skin is caught by the warm test and a darker floor by brightness;
    # a bright neutral (grey / white) floor passes as paper, so the guard then does nothing (no extra
    # holds). If the paper itself reads warm at start-up, or the start-up view is mostly warm floor,
    # the warm test switches off and only brightness is left: it can only drop fewer detections.
    paper_guard: bool = False
    guard_pct: float = 90.0         #   local paper level = this percentile of V on each scan band
    guard_v_rel: float = 0.7        #   paper = V >= rel * local level ...
    guard_level_floor: float = 0.8  #   local level >= this x the brightest band's level (0 = off): a band
                                    #   with no paper in it otherwise takes the floor as its paper level
    guard_warm: tuple = (5, 55, 6)  #   ... and not warm: hue in [lo, hi] (OpenCV 0-179) with S >= the
                                    #   third value is floor / wood / skin (S13b board: paper neutral,
                                    #   S ~5, or bluish at the vignetted sides; floor H 22-50, S 4-30)
    guard_ref_frames: int = 5       #   warm test dropped (brightness only) when the paper itself reads
    guard_warm_paper: float = 0.2   #   warm: the share of warm pixels among the band pixels at or above the
                                    #   local level, median over the first frames after reset() (the car
                                    #   starts on the board), is at least this (S9c mat: far rows H 15-24)
    guard_centre_win: float = 0.15  #   +- this * w(y) around the centre on each scan row it crosses ...
    guard_centre_frac: float = 0.5  #   ... must be at least this paper share (line pixels left out)
    guard_warm_dark: bool = False   # S14y: a centre that fails only through warm pixels is dropped only if the
                                    #   brightness test alone fails on >= 1 judged row too (card option c): warm
                                    #   lamp light tints the paper, the floor beyond the board is also darker there
    guard_dark_rows: float = 1.0    #   ... on a row among the nearest this share of the scan rows (1 = any row)
    guard_rows: float = 1.0         # S14y: only the nearest this share of the scan rows is judged (1 = all). The
                                    #   farthest rows look past the board's far edge whenever the car heads at it
                                    #   (warm room 093559: floor + warm-lit paper there dropped 45 % of frames);
                                    #   facing the floor off the board (204940) the near rows are floor as well
    guard_sides: bool = False       #   each half window on its own (S13d-b A/B: with win 0.6, 3 instead of 5
                                    #   false locks on 204940, but road holds 9.7 -> 12.5 %; kept off)

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG) -> "DetectorConfig":
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        w, h = cfg["proc"]["width"], cfg["proc"]["height"]
        col = cfg["colors_hsv"]
        kw = dict(
            proc_w=w, proc_h=h,
            vp_x=cfg["vanishing_point"]["x_frac"] * w,
            vp_y=cfg["vanishing_point"]["y_frac"] * h,
            k_width=cfg["lane_width"]["k"],
            white_lo=tuple(col["white"]["lo"]), white_hi=tuple(col["white"]["hi"]),
            asphalt_lo=tuple(col["asphalt"]["lo"]), asphalt_hi=tuple(col["asphalt"]["hi"]),
            red_ranges=tuple((tuple(r["lo"]), tuple(r["hi"])) for r in col["red"]["ranges"]),
        )
        for key, val in (cfg.get("detector") or {}).items():
            kw[key] = tuple(val) if isinstance(val, list) else val
        return cls(**kw)

    @staticmethod
    def overrides(path: Path | str | None) -> dict:
        """S14v: the `detector:` section of a tuned controller file (e.g. `dash_solid_guard: true`),
        applied on top of real.yaml with dataclasses.replace; {} when absent (= the old behaviour)."""
        if not path:
            return {}
        sec = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("detector") or {}
        return {k: tuple(v) if isinstance(v, list) else v for k, v in sec.items()}

    def width_at(self, y):
        return self.k_width * (np.asarray(y, float) - self.vp_y)

    @property
    def cam_x(self) -> float:
        return self.proc_w / 2.0


@dataclass
class Detection:
    """Raw detector output for one frame; `state` is None when nothing usable was found."""
    rows: np.ndarray                                       # scan rows (proc px), near to far
    runs: list[np.ndarray]                                 # per row: (n, 3) x, width, type
    center_pts: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))  # y, x, weight
    line_pts: tuple = (np.empty((0, 2)),) * 3              # y, x per line: left edge, centre, right edge
    width_model: tuple[float, float] = (0.0, 0.0)          # w(y) = a * (y - y0), refined on this frame
    ground_width_model: tuple[float, float] | None = None  # same, gaps corrected to the ground normal (BEV pitch)
    state: LaneState | None = None
    ms: float = 0.0
    guard_dropped: bool = False                            # S14b: paper_guard dropped this frame's state


@lru_cache(maxsize=64)
def _subsets(n: int, k: int) -> np.ndarray:
    return np.array(list(combinations(range(n), k)))


@lru_cache(maxsize=64)
def _pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs a < b in loop order (a outer, b inner)."""
    return np.triu_indices(n, 1)


def _median_u8(img: np.ndarray, ch: int) -> float:
    """np.median(img[..., ch]) of a uint8 image from its histogram (same value, ~10x faster)."""
    cs = np.cumsum(cv2.calcHist([img], [ch], None, [256], [0, 256]).ravel().astype(np.int64))
    n = int(cs[-1])
    hi = int(np.searchsorted(cs, n // 2, side="right"))
    if n % 2:
        return float(hi)
    lo = int(np.searchsorted(cs, n // 2 - 1, side="right"))
    return (lo + hi) / 2.0


def _percentile_u8(img: np.ndarray, ch: int, q: float) -> float:
    """Lower q-th percentile of a uint8 channel from its histogram."""
    cs = np.cumsum(cv2.calcHist([img], [ch], None, [256], [0, 256]).ravel().astype(np.int64))
    return float(np.searchsorted(cs, q / 100.0 * cs[-1], side="left"))


def polyfit(x: np.ndarray, y: np.ndarray, deg: int, w: np.ndarray | None = None) -> np.ndarray:
    """np.polyfit (same steps, so the same result) without its argument checks and wrapper
    overhead; the detector calls it ~10 times a frame (S8c). No RankWarning."""
    lhs = np.vander(np.asarray(x, float), deg + 1)
    rhs = np.asarray(y, float) + 0.0
    if w is not None:
        w = np.asarray(w, float)
        lhs *= w[:, None]
        rhs *= w
    scale = np.sqrt((lhs * lhs).sum(axis=0))
    lhs /= scale
    c = np.linalg.lstsq(lhs, rhs, len(x) * np.finfo(float).eps)[0]
    return c / scale


def fit_degree(y: np.ndarray) -> int:
    """Polynomial degree the centre points support, from their image rows (proc px);
    -1 = too little, fall back to a straight line through the vanishing point."""
    span = np.ptp(y) if len(y) else 0.0
    if len(y) >= 5 and span >= 60:
        return 2
    if len(y) >= 2 and span >= 15:
        return 1
    return -1


def robust_polyfit(u: np.ndarray, v: np.ndarray, wt: np.ndarray, deg: int, scale: np.ndarray) -> np.ndarray:
    """Weighted polyfit v(u) of degree `deg`, robust by consensus over every minimal subset
    (deg + 1 points; at most C(14, 3) = 364), so a couple of junk points at one end (e.g. a
    checkered start line that looks like dashes) cannot bend the fit; then least squares on
    the inliers. A residual counts as an inlier below INLIER_TOL * scale (one lane width at
    that point). Shared by the image fit and the BEV fit (camera_model.py)."""
    sub = _subsets(len(u), deg + 1)
    V = np.vander(u, deg + 1)
    try:
        polys = np.linalg.solve(V[sub], v[sub][..., None])[..., 0]   # (S, deg + 1)
    except np.linalg.LinAlgError:
        polys = np.array([polyfit(u, v, deg)])
    res = np.abs(polys @ V.T - v[None, :]) / scale[None, :]      # (S, n)
    inl = res < INLIER_TOL
    score = (inl * wt[None, :]).sum(axis=1) - 0.01 * np.where(inl, res, INLIER_TOL).sum(axis=1)
    keep = inl[int(score.argmax())]
    if keep.sum() < deg + 2:
        keep = np.ones(len(u), bool)
    p = polyfit(u[keep], v[keep], deg, w=np.sqrt(wt[keep]))
    new = np.abs(np.polyval(p, u) - v) / scale < INLIER_TOL
    if new.sum() >= deg + 2 and not (new == keep).all():
        p = polyfit(u[new], v[new], deg, w=np.sqrt(wt[new]))
    return p


def _fit(pts: np.ndarray, w_at, vp: tuple[float, float]) -> np.ndarray:
    """Weighted robust polyfit x(y) of degree <= 2; pts is (n, 3) y, x, weight."""
    y, x, wt = pts[:, 0], pts[:, 1], pts[:, 2]
    deg = fit_degree(y)
    if deg < 0:
        # too little: a straight line through the points towards the vanishing point
        vx, vy = vp
        xm = np.average(x, weights=wt)
        slope = (xm - vx) / (y.mean() - vy)
        return np.array([slope, xm - slope * y.mean()])
    return robust_polyfit(y, x, wt, deg, w_at(y))


class LaneDetector:
    def __init__(self, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig.from_yaml()
        c = self.cfg
        self.rows = np.linspace(c.scan_bottom * c.proc_h, c.scan_top * c.proc_h, c.n_rows).round().astype(int)
        self.widths = c.width_at(self.rows)
        self.cam0 = CameraModel.from_detector(c)
        self.z_rows = self.cam0.z_of_row(self.rows.astype(float))   # ground, lane widths
        b = c.band
        self.band_idx = (self.rows[:, None] + np.arange(-b, b + 1)[None, :]).clip(0, c.proc_h - 1)
        self.white_lo, self.white_hi = np.array(c.white_lo, np.uint8), np.array(c.white_hi, np.uint8)
        self.asph_lo, self.asph_hi = np.array(c.asphalt_lo, np.uint8), np.array(c.asphalt_hi, np.uint8)
        self.red = [(np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in c.red_ranges]
        if c.polarity not in ("light_on_dark", "dark_on_light", "auto"):
            raise ValueError(f"polarity must be light_on_dark, dark_on_light or auto, not {c.polarity!r}")
        if c.auto_rule not in ("median_v", "contrast"):
            raise ValueError(f"auto_rule must be median_v or contrast, not {c.auto_rule!r}")
        self._cc_kernel = np.ones((3, 1), np.uint8)
        self._last_polarity: str | None = None      # set per frame by _paint_masks
        self._sat_thr: np.ndarray | None = None      # S14z per-band ink S threshold (_paint_masks)
        self._roi_hsv: np.ndarray | None = None      # scan region in HSV, paper frames only (_scan)
        self.guard_drops = 0                         # S14b: detections dropped by paper_guard (never reset)
        self.reset()

    def reset(self) -> None:
        """Forget the auto polarity decision (a new run, or the car was put back on the mat)."""
        self.polarity = None if self.cfg.polarity == "auto" else self.cfg.polarity
        self._auto_v: list[float] = []
        self._paper_refs: list[float] = []      # S13d-b warm share of the paper, learnt after reset
        self._paper_ref: float | None = None

    def _band_contrast(self, hsv: np.ndarray) -> float:
        """S14y auto_rule contrast: median over the scan bands of (band median V / band p98 V).
        Relative per band, so no room brightness, tint or top-to-bottom gradient enters it."""
        V = hsv[..., 2].reshape(len(self.rows), -1)
        n = V.shape[1] - 1
        k50, k98 = n // 2, int(round(0.98 * n))
        part = np.partition(V, (k50, k98), axis=1)
        return float(np.median(part[:, k50] / np.maximum(part[:, k98], 1).astype(float)))

    def _polarity_for(self, med_v: float, hsv: np.ndarray | None = None) -> str:
        """auto: the first `auto_frames` frames vote with their median band V; a frame inside
        the hysteresis band does not vote. Decided once, never per frame (feet or floor in view
        would flip it). Until then each frame uses its own guess, paper only above auto_v_hi.
        auto_rule contrast (S14y): every frame votes with its band contrast instead."""
        c = self.cfg
        if self.polarity is not None:
            return self.polarity
        if c.auto_rule == "contrast" and hsv is not None:
            r = self._band_contrast(hsv)
            self._auto_v.append(r)
            if len(self._auto_v) >= c.auto_frames:
                self.polarity = "dark_on_light" if np.median(self._auto_v) >= c.auto_contrast else "light_on_dark"
                return self.polarity
            return "dark_on_light" if r >= c.auto_contrast else "light_on_dark"
        if med_v <= c.auto_v_lo or med_v >= c.auto_v_hi:
            self._auto_v.append(med_v)
        # provisional, until decided: paper only when clearly bright (a bright sim frame, beige
        # floor in view, reaches 114; the paper clips 143-233 after the first frames)
        guess = "dark_on_light" if med_v >= c.auto_v_hi else "light_on_dark"
        if len(self._auto_v) >= c.auto_frames:
            self.polarity = "dark_on_light" if np.median(self._auto_v) >= c.auto_v_hi else "light_on_dark"
            return self.polarity
        return guess

    def _paint_masks(self, hsv: np.ndarray, hsv_s: np.ndarray):
        """(line paint, road surface) masks of the scan bands. light_on_dark: white paint and the
        hue-based asphalt range (S1). dark_on_light: both relative to the paper level, so a
        dimmer or brighter room needs no new constants; inverted brown wood no longer looks like
        road (it fell inside the asphalt hue range)."""
        c = self.cfg
        med_v = _median_u8(hsv, 2)
        self._last_polarity = self._polarity_for(med_v, hsv)
        self._sat_thr = None
        if self._last_polarity == "light_on_dark":
            v_thr = float(np.clip(c.white_v_rel * med_v, c.white_v_min, self.white_lo[2]))
            lo = self.white_lo.copy()
            lo[2] = int(v_thr)
            return cv2.inRange(hsv, lo, self.white_hi), cv2.inRange(hsv_s, self.asph_lo, self.asph_hi)
        paper = _percentile_u8(hsv, 2, c.paper_pct)
        self._line_hi = np.array([179, c.line_s_max, int(c.line_v_rel * paper)], np.uint8)
        line = cv2.inRange(hsv, np.zeros(3, np.uint8), self._line_hi)
        road = cv2.inRange(hsv_s, np.array([0, 0, min(255, int(np.ceil(c.road_v_rel * paper)))], np.uint8),
                           np.array([179, c.road_s_max, 255], np.uint8))
        if c.line_sat_delta > 0:
            # S14z: per band paper S (median: paper fills most of a band), so bluish paper at the
            # vignetted sides or under cold light raises its own threshold; road = bright and below it
            n = len(self.rows)
            S = cv2.extractChannel(hsv, 1)
            Ss = S.reshape(n, -1)[:, ::4]            # every 4th pixel: the paper median, 4x cheaper
            k = (Ss.shape[1] - 1) // 2
            med = np.partition(Ss, k, axis=1)[:, k].astype(float)
            self._sat_thr = np.clip(np.ceil(np.maximum(med + c.line_sat_delta, c.line_sat_min)), 1, 255).astype(int)
            nb = hsv.shape[0] // n
            slabs = [(b * nb, (b + 1) * nb, int(t)) for b, t in enumerate(self._sat_thr)]
            over = self._s_over(S, slabs)
            line = line | self._sat_ink(hsv, over)
            over_s = over if hsv_s is hsv else self._s_over(cv2.extractChannel(hsv_s, 1), slabs)
            vmin = min(255, int(np.ceil(c.road_v_rel * paper)))
            bright = cv2.threshold(cv2.extractChannel(hsv_s, 2), vmin - 1, 255, cv2.THRESH_BINARY)[1]
            road = cv2.bitwise_and(bright, cv2.bitwise_not(over_s))   # road = bright and below the ink threshold
        return line, road

    def _line_mask_roi(self, roi: np.ndarray, y0: int) -> np.ndarray:
        """Line mask of the whole scan region (rows y0..), same test as _paint_masks: dark, or with
        line_sat_delta (S14z) saturated above the paper S of the nearest scan band."""
        line = cv2.inRange(roi, np.zeros(3, np.uint8), self._line_hi)
        if self._sat_thr is not None:
            r = self.rows - y0                              # near to far (descending)
            cut = np.concatenate([[roi.shape[0]], (r[:-1] + r[1:] + 1) // 2, [0]]).clip(0, roi.shape[0])
            slabs = [(int(cut[b + 1]), int(cut[b]), int(t)) for b, t in enumerate(self._sat_thr) if cut[b] > cut[b + 1]]
            line |= self._sat_ink(roi, self._s_over(cv2.extractChannel(roi, 1), slabs))
        return line

    @staticmethod
    def _s_over(S: np.ndarray, slabs) -> np.ndarray:
        """0 / 255 mask of S >= thr per slab of rows (r0, r1, thr); single-channel threshold per slab."""
        out = np.zeros_like(S)
        for r0, r1, t in slabs:
            out[r0:r1] = cv2.threshold(S[r0:r1], t - 1, 255, cv2.THRESH_BINARY)[1]
        return out

    def _sat_ink(self, hsv: np.ndarray, over: np.ndarray) -> np.ndarray:
        """S14z coloured ink (0 / 255): saturated (`over`, from _s_over) and hue outside line_sat_skip_h."""
        lo, hi = self.cfg.line_sat_skip_h
        if hi < lo:
            return over
        warm = cv2.inRange(cv2.extractChannel(hsv, 0), lo, hi)
        return cv2.bitwise_and(over, cv2.bitwise_not(warm))

    # ---------- steps 1+2: runs ----------
    def _scan(self, proc: np.ndarray) -> list[np.ndarray]:
        c = self.cfg
        nb = self.band_idx.shape[1]
        self._roi_hsv = None
        if self.polarity == "dark_on_light" and c.side_blur <= 1:
            # paper mat (decided): _mark_solid_cc needs the whole scan region in HSV anyway, so
            # convert it once and take the bands from it (cvtColor is per pixel: same values)
            y0 = int(self.band_idx.min())
            self._roi_hsv = cv2.cvtColor(proc[y0:int(self.band_idx.max()) + 1], cv2.COLOR_BGR2HSV)
            hsv = hsv_s = self._roi_hsv[self.band_idx.ravel() - y0]
        else:
            bands = proc[self.band_idx.ravel()]
            hsv = cv2.cvtColor(bands, cv2.COLOR_BGR2HSV)
            if c.side_blur > 1:      # horizontal only: the stacked rows belong to different scan bands
                hsv_s = cv2.cvtColor(cv2.blur(bands, (c.side_blur, 1)), cv2.COLOR_BGR2HSV)
            else:
                hsv_s = hsv
        white, asph = self._paint_masks(hsv, hsv_s)
        self._guard_cum = None
        # only on a mat DECIDED to be paper (fixed in the config, or auto after its vote), never
        # on the provisional per-frame guess: a bright start-up frame on the dark mat must neither
        # run the guard nor feed its paper reference
        if c.paper_guard and self.polarity == "dark_on_light" and self._last_polarity == "dark_on_light":
            self._paper_bands(hsv, white)
        white = white.reshape(c.n_rows, nb, -1)
        asph = asph.reshape(c.n_rows, nb, -1)
        red = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.red:
            red |= cv2.inRange(hsv_s, lo, hi)
        red = red.reshape(c.n_rows, nb, -1)
        wcount = np.count_nonzero(white, axis=1)
        n, W = c.n_rows, c.proc_w
        zero = np.zeros((n, 1))
        acum = np.concatenate([zero, np.cumsum(np.count_nonzero(asph, axis=1), axis=1)], axis=1).ravel()
        rcum = np.concatenate([zero, np.cumsum(np.count_nonzero(red, axis=1), axis=1)], axis=1).ravel()
        need = max(2, nb // 2)
        # all rows at once (S8c): run starts/ends as (row, col) pairs in row-major order
        on = np.zeros((n, W + 2), np.int8)
        on[:, 1:-1] = wcount >= need
        d = np.diff(on, axis=1)
        row, s = np.nonzero(d == 1)
        e = np.nonzero(d == -1)[1]
        w = self.widths[row]
        width = e - s
        ok = (width >= c.min_run_px) & (width <= np.maximum(c.max_run_frac * w, 4))
        row, s, e, width, w = row[ok], s[ok], e[ok], width[ok], w[ok]
        a0, a1 = c.side_win[0] * w, c.side_win[1] * w
        base = row * (W + 1)                   # flat index of each run's row in the cumsums

        def frac(lo, hi, cum):
            lo, hi = np.clip(lo, 0, W).astype(int), np.clip(hi, 0, W).astype(int)
            f = (cum[base + hi] - cum[base + lo]) / (nb * np.maximum(hi - lo, 1))
            return np.where(hi - lo >= 3, f, np.nan)

        aL, aR = frac(s - a1, s - a0, acum), frac(e + a0, e + a1, acum)
        rL, rR = frac(s - a1, s, rcum), frac(e, e + a1, rcum)
        t = np.full(len(s), TYPE_U)
        hi, lo = c.asphalt_hi_frac, c.asphalt_lo_frac
        with np.errstate(invalid="ignore"):
            t[(aL >= hi) & (aR >= hi)] = TYPE_I
            t[(aR >= hi) & (aL <= lo)] = TYPE_L
            t[(aL >= hi) & (aR <= lo)] = TYPE_R
            t[(np.fmax(rL, rR) >= c.curb_red_frac) & (t != TYPE_L) & (t != TYPE_R)] = TYPE_C
        allruns = np.column_stack([(s + e - 1) / 2.0, width, t]).astype(float)
        out = np.split(allruns, np.searchsorted(row, np.arange(1, n)))
        if self._last_polarity == "dark_on_light":
            self._mark_solid_cc(proc, out, row, s, e)
        else:
            self._mark_solid(out)
        return out

    def _paper_bands(self, hsv: np.ndarray, line: np.ndarray) -> None:
        """S13d-b: paper mask of the scan bands, judged against each band's LOCAL paper level
        (not the global one, so a shadow across part of the board does not fail it), minus warm
        pixels unless the paper itself reads warm. Leaves per-band cumulative column counts of
        paper and line pixels for _centre_on_paper."""
        c = self.cfg
        n, W = len(self.rows), c.proc_w
        bands = hsv.reshape(n, -1, W, 3)
        V = bands[..., 2].reshape(n, -1)
        k = int(round(c.guard_pct / 100.0 * (V.shape[1] - 1)))
        lev = np.partition(V, k, axis=1)[:, k]
        if c.guard_level_floor > 0:
            lev = np.maximum(lev, c.guard_level_floor * lev.max())
        h_lo, h_hi, s_min = c.guard_warm
        warm = cv2.inRange(hsv, np.array([h_lo, s_min, 0], np.uint8),
                           np.array([h_hi, 255, 255], np.uint8)).reshape(n, -1, W) > 0
        if self._paper_ref is None:
            self._paper_refs.append(float(warm.reshape(n, -1)[V >= lev[:, None]].mean()))
            if len(self._paper_refs) >= c.guard_ref_frames:
                self._paper_ref = float(np.median(self._paper_refs))
        warm_paper = self._paper_ref if self._paper_ref is not None else self._paper_refs[-1]
        paper = bands[..., 2] >= (c.guard_v_rel * lev.astype(float))[:, None, None]
        if self._sat_thr is not None:          # S14z: coloured ink is as bright as paper; it is line, not paper
            paper &= line.reshape(n, -1, W) == 0
        zero = np.zeros((n, 1), np.int64)
        self._bright_cum = (np.concatenate([zero, np.cumsum(paper.sum(axis=1), axis=1)], axis=1)
                            if c.guard_warm_dark else None)
        if warm_paper < c.guard_warm_paper:     # the paper itself is not warm: warm = floor / wood / skin
            paper &= ~warm
        self._guard_cum = (np.concatenate([zero, np.cumsum(paper.sum(axis=1), axis=1)], axis=1),
                           np.concatenate([zero, np.cumsum(np.count_nonzero(line.reshape(n, -1, W), axis=1),
                                                           axis=1)], axis=1))

    def _centre_on_paper(self, det: Detection) -> bool:
        """S13d-b: the road centre lies on the board. Over the scan rows where the fitted centre
        is inside the image, the windows +- guard_centre_win * w(y) around it (line pixels left
        out: the dash itself) must hold >= guard_centre_frac paper in total."""
        c = self.cfg
        pcum, lcum = self._guard_cum
        a, wy0 = det.width_model
        x = np.polyval(det.state.center_poly, self.rows.astype(float))
        hw = np.maximum(c.guard_centre_win * a * (self.rows - wy0), 2.0)
        inside = (x - hw >= 0) & (x + hw <= c.proc_w)
        if c.guard_rows < 1.0:
            inside &= np.arange(len(self.rows)) < max(1, int(round(c.guard_rows * len(self.rows))))
        if not inside.any():
            return True
        i = np.nonzero(inside)[0]
        lo, mid, hi = (x - hw)[i].astype(int), x[i].astype(int), (x + hw)[i].astype(int) + 1
        nb = self.band_idx.shape[1]

        def share(a0, a1, cum=pcum):
            free = nb * (a1 - a0) - (lcum[i, a1] - lcum[i, a0])
            return (cum[i, a1] - cum[i, a0]).sum() / max(int(free.sum()), 1)

        if c.guard_sides:
            return min(share(lo, mid), share(mid, hi)) >= c.guard_centre_frac
        if share(lo, hi) >= c.guard_centre_frac:
            return True
        if self._bright_cum is None:
            return False
        bc = self._bright_cum                   # S14y guard_warm_dark: brightness alone, row by row
        free = np.maximum(nb * (hi - lo) - (lcum[i, hi] - lcum[i, lo]), 1)
        ok = (bc[i, hi] - bc[i, lo]) / free >= c.guard_centre_frac
        near = i < max(1, int(round(c.guard_dark_rows * len(self.rows))))
        return bool(ok[near].all())

    def _mark_solid_cc(self, proc: np.ndarray, runs: list[np.ndarray], row, s, e) -> None:
        """dark_on_light run typing (S9c). On the paper mat the edge lines have paper on BOTH
        sides (a white margin outside the edge), so the side check types edges like dashes, and
        the scan-row linking of `_mark_solid` (vanishing-point prediction) breaks on curves.
        Instead the line mask of the whole scan region is split into connected components:
        a line drawn without a break is one component however it bends. A run's component
        that reaches `solid_rows` scan rows (starting within the `solid_near` nearest rows or
        running off the image, or twice as many anywhere) is a solid line, so an edge: I/U become C. A component on at
        most `dash_max_rows` scan rows is a dash candidate: a one-sided L/R stays, the rest is
        I. In between: U. Only relative cues (connectivity, scan-row count), no dash length or
        line width, so a hand-drawn mat with uneven dashes needs no constants."""
        c = self.cfg
        y0, y1 = int(self.band_idx.min()), int(self.band_idx.max()) + 1
        roi = self._roi_hsv if self._roi_hsv is not None else cv2.cvtColor(proc[y0:y1], cv2.COLOR_BGR2HSV)
        line = self._line_mask_roi(roi, y0)
        line = cv2.dilate(line, self._cc_kernel)        # bridge 1-px marker breaks
        _, lab, stats, cents = cv2.connectedComponentsWithStats(line, connectivity=8)
        self._cc = (lab, stats, cents, y0, np.zeros(len(stats), bool))   # for _dash_chain (S9d)
        if not len(s):
            return
        # component of each run: the label at its centre on its scan row (dilation covers it)
        ys = self.rows[row] - y0
        lab_run = lab[ys, ((s + e - 1) // 2).astype(int)]
        nlab = int(lab.max()) + 1
        # scan rows each component touches, nearest one
        rows_of = np.zeros((nlab, len(self.rows)), bool)
        rows_of[lab_run, row] = True
        count = rows_of.sum(axis=1)
        first = np.where(count > 0, rows_of.argmax(axis=1), len(self.rows))
        x0, w0, top, h0 = stats[:, 0], stats[:, 2], stats[:, 1], stats[:, 3]
        border = (x0 == 0) | (x0 + w0 >= c.proc_w) | (top + h0 >= y1 - y0)   # runs off the image
        solid = ((count >= c.solid_rows) & ((first < c.solid_near) | border)) | (count >= 2 * c.solid_rows)
        dash = (count <= c.dash_max_rows) & (count > 0)
        solid[0] = dash[0] = False                      # background
        self._cc = (lab, stats, cents, y0, solid)
        # retype every run at once (runs are in row order, like lab_run)
        t = np.concatenate([r[:, 2] for r in runs])
        sol, das = solid[lab_run], dash[lab_run]
        new = t.copy()
        new[sol & ((t == TYPE_I) | (t == TYPE_U))] = TYPE_C
        new[~sol & das & (t != TYPE_L) & (t != TYPE_R)] = TYPE_I
        new[~sol & ~das & (t == TYPE_I)] = TYPE_U
        k = 0
        for r in runs:
            r[:, 2] = new[k:k + len(r)]
            k += len(r)

    def _mark_solid(self, runs: list[np.ndarray]) -> None:
        """Use the dash pattern. Runs are linked into segments over consecutive rows.
        A long segment starting near the car is a solid line (an edge): its I/U runs become C.
        Short segments that continue each other across 1-2 empty rows are dashes of the centre
        line: their L/R/U runs become I (asphalt colour beside a dash is not always reliable,
        e.g. a lighter lane patch). Curbs keep C: their red was found in _scan."""
        c = self.cfg
        xs = [r[:, 0].tolist() for r in runs]       # plain lists: per-element numpy indexing was most of the cost (S8c)
        ts = [r[:, 2].tolist() for r in runs]
        rows = self.rows.tolist()
        seg_of: list[list[int]] = [[] for _ in runs]
        segs: list[list[tuple[int, int]]] = []
        for i in range(len(runs)):
            link = [-1] * len(runs[i])
            if i > 0 and len(runs[i - 1]) and len(runs[i]):
                prev = runs[i - 1][:, 0]
                pred = c.vp_x + (prev - c.vp_x) * (self.rows[i] - c.vp_y) / (self.rows[i - 1] - c.vp_y)
                d = np.abs(pred[None, :] - runs[i][:, 0:1])
                j = d.argmin(axis=1)
                ok = d[np.arange(len(j)), j] <= 0.06 * self.widths[i] + 4
                link = [seg_of[i - 1][jj] if o else -1 for jj, o in zip(j.tolist(), ok.tolist())]
            for k, sid in enumerate(link):
                if sid < 0:
                    sid = len(segs)
                    segs.append([])
                seg_of[i].append(sid)
                segs[sid].append((i, k))
        zr = self.z_rows.tolist()

        def zspan(sg):
            return zr[sg[-1][0]] - zr[sg[0][0]]

        long_ = [len(sg) >= c.solid_rows and sg[0][0] < c.solid_near for sg in segs]
        # long in rows but short on the ground: one near dash or a short visible piece of an
        # edge (S8b). Asphalt on one side only somewhere along it (an L or R run) says edge;
        # otherwise it is ambiguous: I/U become U and the three-line model decides.
        one_sided = [any(ts[i][k] in (TYPE_L, TYPE_R) for i, k in sg) for sg in segs]
        solid = [lg and (zspan(sg) >= c.solid_min_z or os_) for lg, sg, os_ in zip(long_, segs, one_sided)]
        unsure = [lg and not so for lg, so in zip(long_, solid)]
        # dash groups: a short segment continues another one after a gap of 1-2 rows
        group = list(range(len(segs)))

        def root(a):
            while group[a] != a:
                group[a] = group[group[a]]
                a = group[a]
            return a

        def end_point(sg, at_row):
            (i1, k1), (i0, k0) = sg[-1], sg[max(len(sg) - 2, 0)]
            y1, x1 = rows[i1], xs[i1][k1]
            if i0 != i1:
                slope = (x1 - xs[i0][k0]) / (y1 - rows[i0])
            else:
                slope = (x1 - c.vp_x) / (y1 - c.vp_y)
            return x1 + slope * (rows[at_row] - y1)

        widths = self.widths.tolist()
        short = [b for b, sg in enumerate(segs)
                 if (len(sg) <= c.dash_max_rows or zspan(sg) <= c.dash_max_z) and not solid[b]]
        for b in short:
            i_b, k_b = segs[b][0]
            for a in short:
                i_a = segs[a][-1][0]
                if a == b or not (2 <= i_b - i_a <= 3):
                    continue
                if abs(end_point(segs[a], i_b) - xs[i_b][k_b]) <= 0.1 * widths[i_b] + 5:
                    group[root(b)] = root(a)
        short_set = set(short)
        n_in = {}
        for b in short:
            n_in[root(b)] = n_in.get(root(b), 0) + 1
        for sid, sg in enumerate(segs):
            for i, k in sg:
                t = ts[i][k]
                if solid[sid] and t in (TYPE_I, TYPE_U):
                    runs[i][k, 2] = TYPE_C
                elif unsure[sid] and t == TYPE_I:
                    runs[i][k, 2] = TYPE_U
                elif sid in short_set and n_in.get(root(sid), 0) >= 3 and t == TYPE_U:
                    runs[i][k, 2] = TYPE_I

    # ---------- step 3: candidates ----------
    def _candidates(self, runs: np.ndarray, w: float, prior_x: float):
        c = self.cfg
        if len(runs) == 0:
            return np.empty(0), np.empty(0), np.empty((0, 3), int)
        tol = c.match_tol * w + c.match_tol_px
        x, typ = runs[:, 0], runs[:, 2].astype(int)
        cand = (x[:, None] - OFFSETS[None, :] * w).ravel()        # every run as every line
        expected = cand[:, None] + OFFSETS[None, :] * w           # (C, 3)
        dist = np.abs(x[None, None, :] - expected[:, :, None])     # (C, 3, R)
        nearest = dist.argmin(axis=2)
        dmin = dist.min(axis=2)
        hit = dmin <= tol
        compat = TYPE_COMPAT[typ[nearest], np.arange(3)[None, :]]
        support = (hit * OFFSET_W[None, :] * compat * (1.0 - 0.5 * dmin / tol)).sum(axis=1)
        off = np.abs(x[None, :] - cand[:, None])
        inside = ((off > tol) & (off < w - tol)).sum(axis=1)
        far = np.clip(np.abs(cand - prior_x) / w - c.prior_free, 0.0, 1.5)
        cost = -support + c.inside_pen * inside + c.prior_gain * far
        order = np.argsort(cost)[: c.top_k]
        return cand[order], cost[order], np.where(hit, nearest, -1)[order]

    # ---------- step 4: dynamic programme over rows ----------
    def _choose(self, cands, costs, widths):
        """Pick one candidate per row (or skip rows) with second-order transitions: each path
        state carries the slope dx/dy of its recent steps, and the next row is predicted by
        extending that slope, so a line that bends hard on a sharp turn (far from converging to
        the vanishing point) is still followed. A young path has an unreliable slope (two noisy
        points close together can point anywhere), so its prediction is mixed with convergence
        towards the vanishing point, weight young_vp ** (points - 1); a path's first step uses
        convergence only. The tolerance grows with the slope, because a nearly horizontal line
        changes dx/dy fast. A capped step is a jump, not a continuation, so the slope restarts.

        All candidates are flattened; a row's predecessors (the max_skip + 1 rows before it)
        are then one contiguous slice, so each row is a single vectorised step."""
        c = self.cfg
        n = len(self.rows)
        sizes = np.array([len(cs) for cs in cands])
        off = np.concatenate([[0], np.cumsum(sizes)])
        N = int(off[-1])
        if N == 0:
            return []
        X = np.concatenate(cands).astype(float)
        row = np.repeat(np.arange(n), sizes)
        Y = self.rows[row].astype(float)
        best = np.empty(N)
        slope = np.zeros(N)
        npts = np.ones(N)
        back = np.full(N, -1)
        for i in range(n):
            lo_i, hi_i = off[i], off[i + 1]
            if lo_i == hi_i:
                continue
            start = costs[i] + c.skip_pen * i                            # path starts here
            p0 = off[max(0, i - c.max_skip - 1)]
            if p0 == lo_i:
                best[lo_i:hi_i] = start
                continue
            xp, yp, sp, a = X[p0:lo_i], Y[p0:lo_i], slope[p0:lo_i], c.young_vp ** (npts[p0:lo_i] - 1.0)
            yi, wi = float(self.rows[i]), float(widths[i])
            dy = yi - yp
            vp_pred = c.vp_x + (xp - c.vp_x) * (yi - c.vp_y) / (yp - c.vp_y)
            pred = a * vp_pred + (1.0 - a) * (xp + sp * dy)
            sig = c.trans_sigma * wi * (1.0 + c.slope_sigma * (1.0 - a) * np.abs(sp))
            xi = X[lo_i:hi_i]
            tr = np.minimum(((xi[:, None] - pred[None, :]) / sig[None, :]) ** 2, c.trans_cap)
            tot = tr + (best[p0:lo_i] + c.skip_pen * (i - row[p0:lo_i] - 1))[None, :]
            m = tot.argmin(axis=1)
            k = np.arange(len(m))
            via = tot[k, m] + costs[i]
            better = via < start
            best[lo_i:hi_i] = np.where(better, via, start)
            q = p0 + m                                                   # chosen predecessor
            seg = (xi - X[q]) / dy[m]
            prev = npts[q]
            new_slope = np.where(prev > 1, c.slope_blend * seg + (1 - c.slope_blend) * slope[q], seg)
            cont = tr[k, m] < c.trans_cap
            slope[lo_i:hi_i] = np.where(better, new_slope, 0.0)
            npts[lo_i:hi_i] = np.where(better & cont, prev + 1, 1.0)
            back[lo_i:hi_i] = np.where(better, q, -1)
        total = best + c.skip_pen * (n - 1 - row)
        e = int(total.argmin())
        if total[e] >= c.skip_pen * n:
            return []
        path = []
        while e >= 0:
            path.append((int(row[e]), int(e - off[row[e]])))
            e = int(back[e])
        return path[::-1]

    def _candidates_all(self, runs: list[np.ndarray], widths: np.ndarray, prior_x: np.ndarray):
        """`_candidates` for every row in one batch (S8c: the per-row calls were ~30% of the
        detector, all numpy call overhead). Rows are padded to the longest; a pad run sits far
        off the image, so it is never a hit, never the nearest run and never inside a lane.
        Same arithmetic per element as `_candidates`; the final argsort stays per row, so ties
        are broken exactly as before."""
        c = self.cfg
        n = len(runs)
        lens = np.array([len(r) for r in runs])
        rm = int(lens.max()) if n else 0
        if rm == 0:
            return [np.empty(0)] * n, [np.empty(0)] * n, [np.empty((0, 3), int)] * n
        x = np.full((n, rm), 1e9)
        typ = np.zeros((n, rm), int)
        valid = np.arange(rm)[None, :] < lens[:, None]
        allr = np.concatenate(runs)
        x[valid], typ[valid] = allr[:, 0], allr[:, 2].astype(int)
        w = np.asarray(widths, float)[:, None]                       # (n, 1)
        tol = c.match_tol * w + c.match_tol_px                       # (n, 1)
        cand = (x[:, :, None] - OFFSETS[None, None, :] * w[:, :, None]).reshape(n, -1)       # (n, C)
        expected = cand[:, :, None] + OFFSETS[None, None, :] * w[:, :, None]                 # (n, C, 3)
        dist = np.abs(x[:, None, None, :] - expected[:, :, :, None])                         # (n, C, 3, R)
        nearest = dist.argmin(axis=3)
        dmin = np.take_along_axis(dist, nearest[..., None], axis=3)[..., 0]
        tol3 = tol[:, :, None]
        hit = dmin <= tol3
        compat = TYPE_COMPAT[typ[np.arange(n)[:, None, None], nearest], np.arange(3)[None, None, :]]
        support = (hit * OFFSET_W[None, None, :] * compat * (1.0 - 0.5 * dmin / tol3)).sum(axis=2)
        off = np.abs(x[:, None, :] - cand[:, :, None])                                       # (n, C, R)
        inside = ((off > tol[:, :, None]) & (off < (w - tol)[:, :, None])).sum(axis=2)
        far = np.clip(np.abs(cand - prior_x[:, None]) / w - c.prior_free, 0.0, 1.5)
        cost = -support + c.inside_pen * inside + c.prior_gain * far
        hitn = np.where(hit, nearest, -1)
        cands, costs, matches = [], [], []
        for i in range(n):
            nc = 3 * lens[i]
            order = np.argsort(cost[i, :nc])[: c.top_k]
            cands.append(cand[i, order]), costs.append(cost[i, order]), matches.append(hitn[i, order])
        return cands, costs, matches

    def _pass(self, runs, widths, prior_x):
        cands, costs, matches = self._candidates_all(runs, widths, prior_x)
        return self._choose(cands, costs, widths), matches

    # ---------- step 2b: per-frame width scale by voting ----------
    def _vote_scale(self, runs: list[np.ndarray]) -> float | None:
        """Pairs of runs whose types fit (edge + centre, or edge + edge over two lanes) vote for
        distance / model width; the densest ratio wins. Camera pitch and roll change lane width
        in pixels a lot (up to ~40%), so this runs before the row-by-row choice.
        None = no usable vote (detect() then uses 1.0, or the width prior on dark_on_light)."""
        c = self.cfg
        lo, hi = c.width_slope_range
        # S8c: vectorised per row; pairs (a < b) and the two vote kinds keep the old loop order
        ia, ib, pw, start = [], [], [], 0
        for r, w in zip(runs, self.widths):
            n = len(r)
            if n >= 2:
                a, b = _pairs(n)
                ia.append(a + start), ib.append(b + start), pw.append(np.full(len(a), w))
            start += n
        if not ia:
            return None
        allr = np.concatenate(runs)
        ia, ib, pw = np.concatenate(ia), np.concatenate(ib), np.concatenate(pw)
        ta, tb = allr[ia, 2].astype(int), allr[ib, 2].astype(int)
        d = (allr[ib, 0] - allr[ia, 0]) / pw
        wt = np.maximum(VOTE_LEFT[ta] * VOTE_MID[tb], VOTE_MID[ta] * VOTE_RIGHT[tb])
        wt2 = VOTE_LEFT[ta] * VOTE_RIGHT[tb]
        d2 = d / 2
        keep = np.column_stack([(wt > 0) & (lo <= d) & (d <= hi), (wt2 > 0) & (lo <= d2) & (d2 <= hi)]).ravel()
        ratios = np.column_stack([d, d2]).ravel()[keep]
        weights = np.column_stack([wt, wt2]).ravel()[keep]
        if not len(ratios):
            return None
        grid = np.arange(lo, hi + 1e-9, 0.02)
        dens = (weights[None, :] * np.exp(-0.5 * ((grid[:, None] - ratios[None, :]) / 0.04) ** 2)).sum(axis=1)
        k = int(dens.argmax())
        if dens[k] < c.vote_min:
            return None
        near = np.abs(ratios - grid[k]) < 0.08
        return float(np.average(ratios[near], weights=weights[near]))

    # ---------- step 5: per-frame width ----------
    def _width_pairs(self, path, matches, runs) -> tuple[np.ndarray, np.ndarray]:
        """Rows where two lines were matched and the one-lane gap there (horizontal px)."""
        ys, ws = [], []
        for i, k in path:
            m, x = matches[i][k], runs[i][:, 0]
            if m[0] >= 0 and m[2] >= 0:
                ys.append(self.rows[i]), ws.append((x[m[2]] - x[m[0]]) / 2)
            elif m[1] >= 0 and m[0] >= 0:
                ys.append(self.rows[i]), ws.append(x[m[1]] - x[m[0]])
            elif m[1] >= 0 and m[2] >= 0:
                ys.append(self.rows[i]), ws.append(x[m[2]] - x[m[1]])
        return np.array(ys, float), np.array(ws, float)

    def _fit_width(self, ys: np.ndarray, ws: np.ndarray) -> tuple[float, float] | None:
        c = self.cfg
        if not len(ys):
            return None
        lo, hi = c.width_slope_range
        if len(ys) >= 3 and np.ptp(ys) >= 25:
            a, b = polyfit(ys, ws, 1)
            if lo * c.k_width <= a <= hi * c.k_width and abs(-b / a - c.vp_y) <= c.width_y0_tol:
                return float(a), float(-b / a)
        s = float(np.clip(np.median(ws / c.width_at(ys)), lo, hi))
        return s * c.k_width, c.vp_y

    def _refine_width(self, path, matches, runs) -> tuple[float, float] | None:
        return self._fit_width(*self._width_pairs(path, matches, runs))

    def _ground_width(self, det: Detection, ys: np.ndarray, ws: np.ndarray, iters: int = 2) -> tuple[float, float] | None:
        """Step 7: gaps * cos(psi), psi = heading of the centre line on the ground at that row,
        with the camera the current model implies; re-fitted, twice."""
        pts = det.center_pts
        strong = pts[pts[:, 2] > W_EDGE] if len(pts) else pts
        if len(strong) >= 3:     # S8d: single-edge points were placed with the horizontal-model
            pts = strong         #   camera (biased horizon on bends); keep them out of the heading
        if len(ys) < 3 or len(pts) < 3:
            return None
        model = det.width_model
        for _ in range(iters):
            cam = self.cam0.with_width_model(*model)
            X, Z = cam.to_ground(pts[:, 1], pts[:, 0])
            deg = 2 if fit_degree(pts[:, 0]) == 2 else 1
            p = polyfit(Z, X, deg, w=np.sqrt(pts[:, 2]))
            slope = np.polyval(np.polyder(p), cam.z_of_row(ys))
            new = self._fit_width(ys, ws / np.sqrt(1.0 + slope * slope))
            if new is None:
                return None
            model = new
        return model

    # ---------- public ----------
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        c = self.cfg
        if frame.shape[1] != c.proc_w or frame.shape[0] != c.proc_h:
            frame = cv2.resize(frame, (c.proc_w, c.proc_h), interpolation=cv2.INTER_AREA)
        return frame

    def detect(self, frame: np.ndarray, t: float = 0.0, prior: np.ndarray | None = None,
               width_prior: float | None = None) -> Detection:
        """`prior` is a centre polynomial x(y) (e.g. the filter's prediction); without one the
        detector assumes the camera is near the road centre, heading at the vanishing point.
        `width_prior` is the lane width (px) at `near_row` the filter tracks. dark_on_light only
        (S9c): a frame whose own width vote fails (one line in view) starts from it instead of
        k_width, so the width slope is learnt online (camera height and a hand-drawn lane width
        are unknown) rather than fixed per track. light_on_dark ignores it (dark-mat results
        unchanged)."""
        t0 = cv2.getTickCount()
        c = self.cfg
        runs = self._scan(self.preprocess(frame))
        if prior is None:
            prior_x = c.vp_x + (c.cam_x - c.vp_x) * (self.rows - c.vp_y) / (c.proc_h - c.vp_y)
        else:
            prior_x = np.polyval(prior, self.rows)
        if prior is None:
            self._prior_at = lambda y: c.vp_x + (c.cam_x - c.vp_x) * (y - c.vp_y) / (c.proc_h - c.vp_y)
        else:
            self._prior_at = lambda y: np.polyval(prior, y)
        scale = self._vote_scale(runs)
        if scale is None:
            scale = 1.0
            if width_prior and self._last_polarity == "dark_on_light":
                lo, hi = c.width_slope_range
                scale = float(np.clip(width_prior / (c.near_row - c.vp_y) / c.k_width, lo, hi))
        model = (c.k_width * scale, c.vp_y)
        path, matches = self._pass(runs, model[0] * (self.rows - model[1]), prior_x)
        refined = self._refine_width(path, matches, runs) if path else None
        if refined is not None and refined != model:
            model = refined
            path, matches = self._pass(runs, model[0] * (self.rows - model[1]), prior_x)
        det = Detection(rows=self.rows, runs=runs, width_model=model)
        if path:
            self._finish(det, path, matches, t)
            if det.state is not None and self._guard_cum is not None and not self._centre_on_paper(det):
                det.state = None                 # S13d-b: the centre lies off the paper (floor, feet)
                det.guard_dropped = True
                self.guard_drops += 1
            if det.state is not None:
                det.ground_width_model = self._ground_width(det, *self._width_pairs(path, matches, runs))
        det.ms = (cv2.getTickCount() - t0) * 1000.0 / cv2.getTickFrequency()
        return det

    # ---------- step 6a: centre points from one edge ----------
    def _edge_centre(self, pts: np.ndarray, edge: np.ndarray, o: int, model) -> list[tuple]:
        """Centre points for rows where only edge `o` (0 left, 2 right) was matched.
        The centre is one lane width from the edge along the GROUND normal (S8d). The old
        rule, edge +- w(y) along the image row, is right only where the road runs straight
        ahead; on a bend at heading psi the row gap is w / cos psi, so the centre sat
        0.2-0.8 lane widths too close to the edge and the filter walked off the road.

        The edge's matched points (all rows) go to the ground with this frame's camera and a
        robust X(Z) line is fitted (quadratic only with >= 6 points over >= 1 lane width of Z;
        straight beyond the seen Z range). The centre point is kept ON the same scan row (so it
        never lands behind the camera or off the image on a near-hairpin): for row distance Zr
        we look for the edge point Z' whose normal reaches Zr, i.e. Z' - sgn * s / n = Zr
        (3 fixed-point steps), and the centre is X = Xe + (f(Z') - f(Zr)) + sgn / n, anchored
        on the measured edge point. For a straight edge this is exactly Xe +- 1 / cos psi.
        The normal's sign comes from which edge it is, never from the fit: (+1, -s) / n for the
        left edge (road on its right), (-1, +s) / n for the right one; |s| <= tan 60 deg.
        Guards fall back to the row offset: < 4 edge points or < edge_min_zspan of Z span
        (a real frame with ~15 deg camera roll, 0467, has a short zig-zag edge that the
        flat-ground camera reads as a 60 deg heading)."""
        c = self.cfg
        a, y0 = model
        sgn = 1.0 if o == 0 else -1.0
        fallback = [(y, x + sgn * a * (y - y0), W_EDGE) for y, x in pts]
        if len(edge) < 4:
            return fallback
        cam = self.cam0.with_width_model(a, y0)
        X, Z = cam.to_ground(edge[:, 1], edge[:, 0])
        if not (np.isfinite(X).all() and np.isfinite(Z).all() and (Z > 0).all()) or np.ptp(Z) < c.edge_min_zspan:
            return fallback
        deg = 2 if len(Z) >= 6 and np.ptp(Z) >= 1.0 else 1
        p = robust_polyfit(Z, X, np.ones(len(Z)), deg, np.ones(len(Z)))
        dp = np.polyder(p)
        z0, z1 = Z.min(), Z.max()

        def f(z):            # edge X(Z), straight beyond the fitted range
            zc = np.clip(z, z0, z1)
            return np.polyval(p, zc) + np.polyval(dp, zc) * (z - zc)

        def slope(z):
            return np.clip(np.polyval(dp, np.clip(z, z0, z1)), -c.edge_max_slope, c.edge_max_slope)

        Xe, Zr = cam.to_ground(pts[:, 1], pts[:, 0])
        zq = Zr.copy()
        for _ in range(3):
            s = slope(zq)
            zq = Zr + sgn * s / np.sqrt(1.0 + s * s)
        s = slope(zq)
        Xc = Xe + (f(zq) - f(Zr)) + sgn / np.sqrt(1.0 + s * s)
        xc, _ = cam.to_image(Xc, Zr)
        return [(y, float(xi), W_EDGE) if np.isfinite(xi) else fb
                for (y, _x, _w), xi, fb in zip(fallback, xc, fallback)]

    # ---------- step 6 (dark_on_light): dash chain ----------
    def _dash_nodes(self, model) -> list[tuple]:
        """Dash components of the line mask (from `_mark_solid_cc`), measured ON THE GROUND with
        this frame's camera (S9d): the camera sits so low that a dash's length along the road is
        foreshortened below the marker stroke width, so image-space axes point across the road.
        Each node: (image y, image x, ground X, Z, unit axis uX, uZ, half length, aspect), ground
        in lane widths, axis and half length from the second moments of the component's pixels
        mapped to the ground. A dash is a component that is not a solid line and is at most
        `dash_max_len` lane widths long; a dash lying nearly along the scan rows is kept too (its
        runs there are too wide and were dropped). All components at once: one ground mapping of
        their pixels, per-label moments by bincount."""
        c = self.cfg
        lab, stats, cents, y0, solid = self._cc
        cam = self.cam0.with_width_model(*model)
        horizon = cam.horizon_y + 2.0
        a, wy0 = model
        bottom = stats[:, 1] + stats[:, 3] + y0
        ok = (~solid & (stats[:, 4] >= c.dash_min_px) & (cents[:, 1] + y0 > horizon)
              # cheap bound first: wider in px than dash_max_len lane widths at its nearest row
              & (stats[:, 2] <= c.dash_max_len * a * (bottom - wy0) + 2))
        ok[0] = False
        if not ok.any():
            return []
        # pixels of each kept component from its own bounding box (~1.8k px) instead of a mask
        # of the whole region (~95k px): same pixels, and per label in the same row-major order,
        # so the per-label bincount sums below are bit-identical (S9d follow-up, -0.5 ms)
        parts = []
        for i in np.nonzero(ok)[0]:
            bx, by, bw, bh = (int(v) for v in stats[i, :4])
            py, px = np.nonzero(lab[by:by + bh, bx:bx + bw] == i)
            parts.append((py + by, px + bx))
        ys = np.concatenate([p[0] for p in parts]) + y0
        xs = np.concatenate([p[1] for p in parts])
        keep = ys > horizon
        ys, xs = ys[keep], xs[keep]
        L = lab[ys - y0, xs]
        X, Z = cam.to_ground(xs.astype(float), ys.astype(float))
        n = len(stats)

        def tot(v):
            return np.bincount(L, weights=v, minlength=n)

        cnt = np.bincount(L, minlength=n).astype(float)
        m = np.maximum(cnt, 1.0)
        mx, mz = tot(X) / m, tot(Z) / m
        vxx, vzz, vxz = tot(X * X) / m - mx * mx, tot(Z * Z) / m - mz * mz, tot(X * Z) / m - mx * mz
        mid, rad = 0.5 * (vxx + vzz), np.sqrt(0.25 * (vxx - vzz) ** 2 + vxz * vxz)
        ev1, ev0 = mid + rad, mid - rad
        th = 0.5 * np.arctan2(2.0 * vxz, vxx - vzz)            # major axis angle
        half = 2.0 * np.sqrt(np.maximum(ev1, 0.0))              # ~ end of a uniform bar (sqrt 3 sd)
        aspect = np.sqrt(np.maximum(ev1, 1e-9) / np.maximum(ev0, 1e-9))
        good = ok & (cnt >= 3) & np.isfinite(mx) & np.isfinite(mz) & (2.0 * half <= c.dash_max_len)
        return [(float(cents[i, 1] + y0), float(cents[i, 0]), float(mx[i]), float(mz[i]),
                 float(np.cos(th[i])), float(np.sin(th[i])), float(half[i]), float(aspect[i]))
                for i in np.nonzero(good)[0]]

    def _dash_chain(self, model) -> list[tuple[float, float]]:
        """S9d: a chain of dash components, as centre points (each dash's centroid and
        both ends, image px). On the paper mat the dashes are found reliably (connected
        components), while on a hairpin the three-line model's best path follows the long solid
        edge (14 rows of support against 2-4 dash rows) and the centre it implies from that
        edge lands off the road. On the ground, dash B continues dash A when it is not nearer
        the car, the centroid gap is at most `dash_link` lane widths, the end-to-end gap is at
        least `dash_gap` x the mean dash length (a hand-drawn solid line breaks into pieces with
        tiny gaps), and the step runs along both dashes (within `dash_angle`; a blob-like dash,
        aspect < `dash_aspect`, has no reliable axis). In the image the step must not be flatter
        than `dash_flat` (x(y) cannot follow it; the mat's far side lies flat on the horizon).
        From each dash the longest chain is taken; a chain starts in the near half of the scan
        rows, and the start nearest the prior (the car's own lane) wins, `dash_len_w` per extra
        dash breaking near-ties: on a hairpin the return leg also starts near the car and can be
        the longer chain. [] when no chain has >= 2 dashes."""
        c = self.cfg
        nodes = sorted(self._dash_nodes(model), key=lambda nd: -nd[0])
        n = len(nodes)
        if n < 2:
            return []
        y, x, X, Z, u, v, h, asp = np.array(nodes).T
        # pairwise links i -> j (j later = not nearer), all at once
        dX, dZ = X[None, :] - X[:, None], Z[None, :] - Z[:, None]
        d = np.hypot(dX, dZ)
        dx, dy = x[None, :] - x[:, None], y[None, :] - y[:, None]
        sd = np.maximum(d, 1e-9)
        cosmax = np.cos(np.radians(c.dash_angle))
        along_i = (asp[:, None] < c.dash_aspect) | (np.abs(u[:, None] * dX + v[:, None] * dZ) / sd >= cosmax)
        along_j = (asp[None, :] < c.dash_aspect) | (np.abs(u[None, :] * dX + v[None, :] * dZ) / sd >= cosmax)
        link = (np.triu(np.ones((n, n), bool), 1) & (d >= 1e-6) & (d <= c.dash_link) & (dZ >= -0.1)
                & (-dy >= np.sin(np.radians(c.dash_flat)) * np.hypot(dx, dy))
                & (d - h[:, None] - h[None, :] >= c.dash_gap * (h[:, None] + h[None, :]))
                & along_i & along_j)
        start_ok = self._cut_solid_links(link, y, x, model) if c.dash_solid_guard else None
        length = np.ones(n)                      # longest path, index order = near to far
        follow = [-1] * n
        for i in range(n - 2, -1, -1):
            js = np.nonzero(link[i])[0]
            if len(js):
                j = int(js[length[js].argmax()])
                length[i], follow[i] = length[j] + 1, j
        a, y0 = model
        # the chain the car is on: the start nearest the prior wins (on a hairpin the return leg
        # also starts near the car and can be the longer chain); length only breaks near-ties
        off = np.abs(x - self._prior_at(y)) / np.maximum(a * (y - y0), 1.0)
        score = c.dash_len_w * length - off
        score[(length < 2) | (y < 0.5 * (self.rows[0] + self.rows[-1]))] = -np.inf
        if start_ok is not None:
            score[~start_ok] = -np.inf
        i = int(score.argmax())
        if not np.isfinite(score[i]) or length[i] < 2:
            return []
        idx = []
        while i >= 0:
            idx.append(i)
            i = follow[i]
        idx = np.array(idx)
        hu, hv = (u * h)[idx], (v * h)[idx]
        ex, ey = self.cam0.with_width_model(*model).to_image(
            np.concatenate([X[idx] + hu, X[idx] - hu]), np.concatenate([Z[idx] + hv, Z[idx] - hv]))
        ok = np.isfinite(ex) & np.isfinite(ey)
        return list(zip(y[idx].tolist(), x[idx].tolist())) + list(zip(ey[ok].tolist(), ex[ok].tolist()))

    def _cut_solid_links(self, link: np.ndarray, y: np.ndarray, x: np.ndarray, model) -> np.ndarray:
        """S14v: drop every link i -> j whose straight image segment (centroid to centroid) touches
        a pixel of a line component: a solid one, or one wider in px than `dash_max_len` lane widths
        at its nearest row (too long for a dash; the outer line seen nearly along the scan rows
        touches only 2-3 of them, so it is not typed solid, 225805 f1496). Straight ground lines stay
        straight in the image, and the chord between two consecutive centre dashes stays inside the
        road (a lane width from either edge), so only a link that jumps over a line is cut.
        Returns which dashes may START a chain: the segment from the camera (image bottom, cam_x)
        to the dash crosses no such line either (car past the outer line, chain wholly beyond it,
        f1506). Sampled every pixel along the longer axis, only inside the scan region."""
        c = self.cfg
        lab, stats, _cents, y0, solid = self._cc
        a, wy0 = model
        bottom = stats[:, 1] + stats[:, 3] + y0
        block = solid | (stats[:, 2] > c.dash_max_len * a * (bottom - wy0) + 2)
        block[0] = False                                # background
        if not block.any():
            return np.ones(len(y), bool)
        h, w = lab.shape
        # every segment at once: the links, then camera -> each dash
        li, lj = np.nonzero(link)
        cy, cx = float(c.proc_h - 1), float(c.cam_x)
        ya = np.concatenate([y[li], np.full(len(y), cy)])
        xa = np.concatenate([x[li], np.full(len(y), cx)])
        yb, xb = np.concatenate([y[lj], y]), np.concatenate([x[lj], x])
        m = np.ceil(np.maximum(np.abs(xb - xa), np.abs(yb - ya))).astype(int) + 1
        seg = np.repeat(np.arange(len(m)), m)
        tt = (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m)) / np.repeat(np.maximum(m - 1, 1), m)
        yy = np.round(ya[seg] + tt * (yb - ya)[seg]).astype(int) - y0
        xx = np.round(xa[seg] + tt * (xb - xa)[seg]).astype(int)
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        hit = np.zeros(len(m), bool)
        hit[seg[inside][block[lab[yy[inside], xx[inside]]]]] = True
        link[li[hit[:len(li)]], lj[hit[:len(li)]]] = False
        return ~hit[len(li):]

    # ---------- step 6: points, fit, LaneState ----------
    def _finish(self, det: Detection, path, matches, t: float) -> None:
        c = self.cfg
        a, y0 = det.width_model
        w_at = lambda y: a * (np.asarray(y, float) - y0)  # noqa: E731
        lines: list[list] = [[], [], []]
        centre = []
        single: list[list] = [[], [], []]       # rows where only this edge was seen
        for i, k in path:
            y, m, xr = self.rows[i], matches[i][k], det.runs[i][:, 0]
            xs = [xr[m[o]] if m[o] >= 0 else None for o in range(3)]
            for o in range(3):
                if xs[o] is not None:
                    lines[o].append((y, xs[o]))
            if xs[1] is not None:
                centre.append((y, xs[1], W_CENTRE))
            elif xs[0] is not None and xs[2] is not None:
                centre.append((y, (xs[0] + xs[2]) / 2, W_PAIR))
            elif xs[0] is not None:
                single[0].append((y, xs[0]))
            elif xs[2] is not None:
                single[2].append((y, xs[2]))
        det.line_pts = tuple(np.array(p, float).reshape(-1, 2) for p in lines)
        chain = self._dash_chain(det.width_model) if (self._last_polarity == "dark_on_light"
                                                      and c.dash_chain) else []
        if chain:
            # S9d: the dashes ARE the road centre. Edge-derived points are left out: on a hairpin
            # they land off the road, and the fit extrapolates the chain better (eval_paper).
            centre = [(y, x, W_CENTRE) for y, x in chain]
        else:
            for o in (0, 2):
                if single[o]:
                    centre += self._edge_centre(np.array(single[o], float), det.line_pts[o], o, det.width_model)
        det.center_pts = np.array(centre, float).reshape(-1, 3)
        if len(det.center_pts) == 0:
            return
        vp = (c.vp_x, c.vp_y)
        fit_pts = det.center_pts
        if self._last_polarity == "dark_on_light" and c.indirect_w < 1.0 and                 int((fit_pts[:, 2] == W_CENTRE).sum()) >= 3:
            # hand-drawn: the two lanes differ in width, so an edge midpoint or edge + w is off
            # the dashed line by several % of w; with >= 3 dash points they only fill gaps
            fit_pts = fit_pts.copy()
            fit_pts[fit_pts[:, 2] != W_CENTRE, 2] *= c.indirect_w
        cpoly = _fit(fit_pts, w_at, vp)
        edge = [_fit(np.column_stack([p, np.ones(len(p))]), w_at, vp) if len(p) >= 3 and o != 1 else None
                for o, p in enumerate(det.line_pts)]     # edges only: the centre line's own fit was unused
        wts = det.center_pts[:, 2]
        n_direct = int((wts == W_CENTRE).sum())
        if n_direct >= 3:
            tier = 0
        elif len(wts) >= 2:
            tier = 1
        else:
            tier = 2
        y_span = np.ptp(det.center_pts[:, 0]) / (self.rows[0] - self.rows[-1])
        conf = float(np.clip(wts.sum() / (0.5 * len(self.rows)), 0, 1) * (0.5 + 0.5 * y_span))
        width_near = float(w_at(c.near_row))
        lat, head, kap = describe_poly(cpoly, c.near_row, c.mid_row, c.far_row, c.cam_x, width_near, w_at)
        det.state = LaneState(
            t=t, center_poly=cpoly, left_poly=edge[0], right_poly=edge[2], lane_width=width_near,
            lateral_err=lat, heading_err=head, curvature_ahead=kap,
            visible=tuple(len(p) > 0 for p in det.line_pts),
            fallback_tier=tier, confidence=conf,
        )
