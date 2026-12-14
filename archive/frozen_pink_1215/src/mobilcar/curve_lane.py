"""v4.0 curve lane: a second look at the frame, by whole line shapes on the ground (this project, on top of ASG4).

Why (run 08:20, demo9 v3.0, phone + replay):
1. ASG4's centre is a quadratic x(y) in the image, from 14 scan rows. With the camera this low, a U bend's far
   part runs across the image (horizontal), which x(y) cannot show; at the left U after the S its far row read
   e_far +0.7 (right) while the road turned left (t 63.3 / 63.6), and the PD steered right into the U.
2. The inner solid line shows the U well before the dashes do.
3. At t 10.6 / 50.4 the far dashes were missed (small, blurred) and a solid line (or the paper / floor border)
   was taken for the centre line; L / C / R swapped frame to frame, the filter rejected the jumps and held.

What this does, per frame (no scan rows): a mask of dark ink on the paper (morphological black-hat: darker than
the paper around it, low saturation, paper on its border), connected components, each put on the ground in
metres (flat ground, the delay model's camera: horizon vp_y, focal f, height h). A component is a dash (short)
or a solid line (long; ordered into a polyline that may bend any way, a U included).
- Dash chain (item 1): dashes linked from the one nearest the car (or the one nearest last frame's start), each
  link 1-8 cm long, turning at most link_turn_deg from the last, never across a solid line. The centre path
  is the chain (an edge moved one lane width sideways was tried and zigzagged: not used).
  e_far is read on this path at an ARC LENGTH ahead (= the ground distance between the PD's near and far rows),
  so a path that turns sideways still gives the right side.
- Turn cue (item 2): the first sharp turn (>= turn_deg of heading within turn_s of arc) of the centre path or
  of a side-known solid line: -1 left / +1 right; held for turn_hold_s after it was last seen.
- Line identity (item 3): a solid line's side (left / right edge) is taken from the dash chain when there is
  one, else carried over from last frame by position (it is never re-guessed from the image position alone).
  `solid_mask` marks the solid lines' pixels, so the adapter can reject an ASG4 centre that sits on one.

All in metres; X to the right of the camera, Z ahead of the rear axle (the PD's convention).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class CurveLaneConfig:
    enabled: bool = False
    z_max: float = 0.35            # m: farther ink is ignored (at 0.35 m one px is ~1 cm of ground)
    close_kx: int = 51             # px: black-hat kernel (wider / taller than a blurred dash next to the car)
    close_ky: int = 33
    ink_delta: float = 28.0        # V units darker than the paper around it
    ink_ratio: float = 0.75        # ... and V < ratio x that paper
    ink_chroma_max: float = 45.0   # black ink: low chroma = max - min of B, G, R (HSV saturation of a dark pixel is
                                   #   noise: S > 70 on real dashes dropped half of them); floor / skin / cloth more
    ink_color: bool = True         # coloured ink too (Haim's board: blue marker), if its hue is cool:
    cool_h_lo: int = 85            # ... OpenCV hue 85-135 = cyan..blue (the floor, skin and the red shirt are warm,
    cool_h_hi: int = 135           #     H < 30 or > 160, and stay out)
    paper_s_max: float = 60.0
    paper_v_min: float = 60.0
    paper_ring_min: float = 0.55   # share of paper around a component (a line on the paper has paper on both sides)
    min_area: int = 4              # px
    dash_max_len: float = 0.032    # m: a dash (home board ~1.0 x 1.3 cm, blurred far ones ~1.9 cm; Haim's board:
                                   #   marker strokes 0.3-0.4 x 1-3 cm)
    dash_min_width: float = 0.0045 # m: a piece near the car this thin (minor axis) AND shorter than frag_max_len is
    frag_max_len: float = 0.009    # ... part of a solid line (home board: 2-7 mm long); Haim's thin dashes are >= 9 mm
    dash_width_z: float = 0.14     # m: ... tested only this near (farther, a dash is a few rows tall and reads
                                   #   narrow on the ground: at 0.20 the far dashes of the S were dropped)
    dash_dir_elong: float = 1.4    # a dash this elongated (major / minor) points along the road: the chain uses it
    solid_min_len: float = 0.03    # m: a solid line (only ~5 cm of an edge is in view next to the car)
    frag_tol: float = 0.012        # m: a "dash" this close to a solid line or its extension is a piece of it
    frag_ext: float = 0.04         # m: how far a solid line is extended at its ends for that test
    cell_m: float = 0.006          # m: ground grid of a solid line's polyline (wider than the line)
    link_min: float = 0.008        # m: dash-to-dash link
    link_max: float = 0.08
    link_turn_deg: float = 35.0    # per link (the tightest U, centre R ~8 cm, needs ~21 deg per 3 cm)
    side_dash_cos: float = 0.5     # a first dash pointing more than 60 deg off the heading is "sideways": both ways
    link_turn0_deg: float = 70.0   # the first link, from straight ahead (or last frame's heading): the car may be at an angle
    period: float = 0.03           # m: dash to dash (first link; later ones expect the last link's length)
    period_w: float = 1.0          # cost weight of |link - period| / period
    start_z_max: float = 0.30      # m: the chain's first dash with no chain last frame
    start_x_max: float = 1.6       # lane widths: ... and at most this far to the side
    keep_start_tol: float = 0.035  # m: last frame's start dash found again within this
    edge_min: float = 0.55         # lane widths: a solid this far from the chain (median) is an edge
    edge_max: float = 1.6
    track_tol: float = 0.015       # m: a solid line matches last frame's edge within this (median distance)
    track_age_s: float = 1.0       # s: a side is carried over only this long after the chain last confirmed it
                                   #   (and never against the car rule)
    min_dashes: int = 3            # a dash chain this long is a confident centre
    lw_learn: float = 0.1          # lane width (centre line to edge) learned from chain-to-edge distances (EMA rate):
    lw_min: float = 0.03           # ... home board 5 cm, Haim's ~3.7 cm
    lw_max: float = 0.07
    # cue order (as our v0.x detector: center -> edges -> one_edge): with fewer dashes the centre comes from the edges
    edge_step: float = 0.008       # m: an edge polyline is resampled this often and smoothed before it is offset
    edge_smooth: int = 5           # samples in the moving average
    edge_z_max: float = 0.30       # m: an edge's points farther than this are not used for a centre (1 px ~ 7 mm)
    edge_near_z: float = 0.20      # m: an edge used for a centre starts this near the car
    edge_min_arc: float = 0.04     # m: ... and is at least this long
    pair_min: float = 1.4          # lane widths: two edges this far apart (and at most pair_max) are a road
    pair_max: float = 2.6
    hug_age_s: float = 1.0         # s: one edge is "sure" if the chain confirmed its side this recently, or
    car_side_x: float = 0.3        # ... (car rule) its near end is this far to one side of the car (lane widths),
    car_side_z: float = 0.15       # ... at most this far ahead, and it is at least car_side_len long:
    car_side_len: float = 0.06     #     a line to the right of a car on the road is the right edge
    chain2_tol: float = 0.4        # lane widths: an edge-derived centre continues the chain if it passes this near
    kink_deg: float = 28.0         # a far last link that turns this much from the one before is dropped (a fragment):
    kink_z: float = 0.22           # ... far = its dash beyond this (m); at the S entry it gave a false R cue
    extend: bool = True            # a chain that ends before the far point goes on along the edge-derived centre
    turn_deg: float = 60.0         # item 2: heading change of a sharp turn
    turn_s: float = 0.25           # m of arc of the centre path it must happen within (a solid line: all of it in view)
    turn_edge_z0: float = 0.20     # m: a solid line gives the cue only if it starts this near the car
    turn_edge_len: float = 0.08    # m: ... and is at least this long
    turn_r_min: float = 0.04       # m: ... and bends no tighter than this (real edges >= 6.7 cm; glare / pieces 1.3-1.9)
    turn_hold_s: float = 0.25      # s the cue is kept after it was last seen
    # how the adapter (asg_engine) uses it; each can be switched off on its own
    vet: bool = True               # item 3: drop / replace an ASG4 centre on a solid line or against a confident chain
    vet_disagree: float = 0.5      # lane widths at the mid row: "against"
    vet_start_z: float = 0.17      # m: the chain must start this near the car to overrule ASG4
    fill: bool = True              # item 3: no ASG4 centre but a confident chain: use the chain
    prefer_chain: bool = True      # the dashes first: with a good chain (>= min_dashes from near the car) its centre goes
                                   #   to the filter instead of ASG4's (relock alone flickered: ASG4's next frame was
                                   #   rejected again and the edge tracker never got its 3 trusted frames)
    relock: bool = True            # ASG4's filter / edge tracker in HOLD or STOP while the curve lane has dashes (a chain
                                   #   of >= min_dashes from near the car) or both edges: lock the filter onto that centre
                                   #   at once (Haim's board: 507-554 frames held / stopped with a good chain in view)
    far_override: bool = True      # item 1: the PD's far point (and mid point) from the path by arc length
    turn_clamp: bool = True        # item 2: no steering against a sharp turn ahead ...
    clamp_allow: float = 5.0       # ... beyond this many wheel % the other way
    clamp_e_max: float = 0.5       # ... unless the car is this far (lane widths) on the inside: at the S right U the
                                   #   car sat at e -0.78 and needed the outward pull; the left-U bursts came at +0.3..0.45
    # v4.2 (video_phone/original.mp4 review): the clamp as a strength g in 0..1 instead of on / off
    clamp_ramp: bool = False       # limit = 50 +- (clamp_allow + (1 - g) (50 - clamp_allow)) against the turn
    clamp_deg0: float = 40.0       # g from the chain's own bend (path_turn_deg): 0 at this many deg, 1 at turn_deg
    clamp_release_s: float = 0.3   # s for g to fall from 1 to 0 after the cue ends (it rises at once: no entry lag)
    clamp_e_band: float = 0.15     # lane widths: g fades out from clamp_e_max to clamp_e_max + this (not a hard gate)
    far_smooth: float = 0.0        # v4.2: EMA weight of the previous far point (0 = off; 0.5 ~ 1 frame of lag on e_far)


@dataclass
class Solid:
    pts: np.ndarray                # (n, 2) ordered X, Z (m), from the end nearest the car
    side: int = 0                  # -1 left edge, +1 right edge, 0 unknown
    label: int = 0                 # component label (debug)
    seen_t: float | None = None    # when the dash chain last confirmed the side (None = never)
    by_chain: bool = False         # the side was confirmed by this frame's chain
    by_car: bool = False           # the side is from the car rule (a line beside the car)


@dataclass
class CurveResult:
    dashes: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    solids: list = field(default_factory=list)
    chain: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    centre: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))   # ordered X, Z from near
    source: str = "none"           # cue: "center" (dashes), "edges" (midpoint), "one_edge" (an edge offset), "none"
    e_far: float | None = None     # lane widths at the far arc length
    far_pt: np.ndarray | None = None
    turn: int = 0                  # item 2 cue: -1 left / +1 right / 0
    turn_deg: float = 0.0
    turn_src: str = ""
    path_turn_deg: float = 0.0     # v4.2: the dash chain's own heading change within turn_s (signed, also below turn_deg)
    solid_mask: np.ndarray | None = None   # full-frame uint8, 1 = a solid line (dilated)
    ink: np.ndarray | None = None          # full-frame uint8 label image class: 1 dash, 2 solid, 3 other
    y_top: int = 0
    ms: float = 0.0
    lane_w: float = 0.05           # m, learned

    @property
    def confident(self) -> bool:
        """Good enough for the PD's far point: dashes or both edges."""
        return self.source in ("center", "edges") and self.e_far is not None

    @property
    def conf(self) -> float:
        """Confidence of the centre as a lane state (0.5 = PD / edge tracker 'trusted')."""
        return {"center": 0.7, "edges": 0.6, "one_edge": 0.5}.get(self.source, 0.0)


def _seg_cross(p1, p2, q1, q2) -> bool:
    """Do segments p1-p2 and q1-q2 (2D) cross?"""
    d1, d2 = p2 - p1, q2 - q1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return False
    r = q1 - p1
    s = (r[0] * d2[1] - r[1] * d2[0]) / den
    u = (r[0] * d1[1] - r[1] * d1[0]) / den
    return 0.0 < s < 1.0 and 0.0 < u < 1.0


def _arc(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 2:
        return np.zeros(len(pts))
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def _at_arc(pts: np.ndarray, s: float) -> np.ndarray:
    a = _arc(pts)
    return np.array([np.interp(s, a, pts[:, 0]), np.interp(s, a, pts[:, 1])])


def _turning(pts: np.ndarray, s_max: float, step: float = 0.02) -> tuple[float, float]:
    """(first heading change reaching the largest |value| within s_max of arc, in deg; + = to the right)
    along an ordered polyline, sampled every `step` m."""
    a = _arc(pts)
    if len(pts) < 3 or a[-1] < 2 * step:
        return 0.0, 0.0
    ss = np.arange(0.0, min(a[-1], s_max) + 1e-9, step)
    P = np.column_stack([np.interp(ss, a, pts[:, 0]), np.interp(ss, a, pts[:, 1])])
    d = np.diff(P, axis=0)
    hd = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))       # heading from +Z, + = toward +X (right)
    cum = np.clip(np.degrees(hd - hd[0]), -200.0, 200.0)
    i = int(np.argmax(np.abs(cum)))
    # a real bend turns one way: most of the absolute turning up to i is in the net direction (a glare squiggle
    # on Haim's board turned back and forth, 172 deg net)
    tot = float(np.sum(np.abs(np.diff(np.degrees(hd[: i + 1]))))) if i > 0 else 0.0
    if tot > 0.0 and abs(cum[i]) < 0.7 * tot:
        return 0.0, 0.0
    return float(cum[i]), float(ss[i])


class CurveLane:
    def __init__(self, cfg: CurveLaneConfig, *, vp_y: float, f_px: float, cam_h_m: float, cam_forward_m: float,
                 lane_w_m: float, cam_x: float = 320.0):
        self.cfg = cfg
        self.vp, self.f, self.h, self.cf, self.lw, self.cx = vp_y, f_px, cam_h_m, cam_forward_m, lane_w_m, cam_x
        self.lw0 = lane_w_m
        self.y_top = int(np.ceil(vp_y + f_px * cam_h_m / max(cfg.z_max - cam_forward_m, 1e-3)))
        self._kclose = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.close_kx, cfg.close_ky))
        self.reset()

    def reset(self) -> None:
        self.lw = self.lw0
        self.prev_start: np.ndarray | None = None
        self.prev_heading: np.ndarray | None = None
        self.prev_edges: list[Solid] = []
        self.turn = 0
        self.turn_t: float | None = None
        self.turn_deg = 0.0
        self.turn_src = ""
        self.last: CurveResult | None = None

    # ---- camera ----
    def to_ground(self, x, y):
        d = np.maximum(np.asarray(y, float) - self.vp, 1e-3)
        mpp = self.h / d
        return (np.asarray(x, float) - self.cx) * mpp, self.f * mpp + self.cf

    def to_image(self, X, Z):
        d = self.f * self.h / np.maximum(np.asarray(Z, float) - self.cf, 1e-4)
        y = self.vp + d
        return self.cx + np.asarray(X, float) * d / self.h, y

    def z_of_row(self, y: float) -> float:
        return float(self.f * self.h / max(y - self.vp, 1e-3) + self.cf)

    # ---- per frame ----
    def step(self, frame: np.ndarray, t: float, s_near_z: float, s_far_z: float) -> CurveResult:
        import time
        t0 = time.perf_counter()
        c = self.cfg
        H, W = frame.shape[:2]
        y0 = min(max(self.y_top, 0), H - 2)
        strip = frame[y0:]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        S, V = hsv[..., 1], hsv[..., 2]
        chroma = (strip.max(axis=2).astype(np.int16) - strip.min(axis=2))
        # darkness on the darkest channel: black ink is dark in all three, blue ink in red (its V stays high)
        M = strip.min(axis=2)
        closed = cv2.morphologyEx(M, cv2.MORPH_CLOSE, self._kclose)
        Vf, Cf = M.astype(np.int16), closed.astype(np.int16)
        colour_ok = chroma < c.ink_chroma_max
        if c.ink_color:
            hue = hsv[..., 0]
            colour_ok |= (hue >= c.cool_h_lo) & (hue <= c.cool_h_hi)
        ink = ((Cf - Vf) > c.ink_delta) & (Vf < c.ink_ratio * Cf) & colour_ok
        paper = (S < c.paper_s_max) & (V > c.paper_v_min) & ~ink
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        res = CurveResult(y_top=y0)
        cls_img = np.zeros((H, W), np.uint8)
        solid_mask = np.zeros((H, W), np.uint8)
        if n > 1:
            ys, xs = np.nonzero(lab)
            labs = lab[ys, xs]
            order = np.argsort(labs, kind="stable")
            ys, xs, labs = ys[order], xs[order], labs[order]
            cuts = np.searchsorted(labs, np.arange(1, n + 1))
        dashes, solids = [], []
        ii = cv2.integral(paper.astype(np.uint8))    # paper count in any box
        jj = cv2.integral(ink.astype(np.uint8))
        rng = np.random.default_rng(0)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area < c.min_area:
                continue
            # paper on the border: box grown by 4 px, minus the ink inside it
            xa, ya, xb, yb = max(x - 4, 0), max(y - 4, 0), min(x + w + 4, W), min(y + h + 4, V.shape[0])
            tot = (xb - xa) * (yb - ya)
            pap = ii[yb, xb] - ii[ya, xb] - ii[yb, xa] + ii[ya, xa]
            ink_n = jj[yb, xb] - jj[ya, xb] - jj[yb, xa] + jj[ya, xa]
            if pap < c.paper_ring_min * max(tot - ink_n, 1):
                continue
            py, px = ys[cuts[i - 1]:cuts[i]], xs[cuts[i - 1]:cuts[i]]
            if len(py) > 400:
                k = rng.choice(len(py), 400, replace=False)
                py, px = py[k], px[k]
            X, Z = self.to_ground(px, py + y0)
            keep = Z <= c.z_max
            if keep.sum() < 2:
                continue
            P = np.column_stack([X[keep], Z[keep]])
            Q = P[:: max(len(P) // 40, 1)]
            length = float(np.sqrt(((Q[:, None, :] - Q[None, :, :]) ** 2).sum(-1).max()))
            sl = (slice(y + y0, y + y0 + h), slice(x, x + w))
            m = lab[y:y + h, x:x + w] == i
            if length <= c.dash_max_len:
                cen = P.mean(0)
                ddir = None
                if len(P) >= 3:
                    ev, evec = np.linalg.eigh(np.cov((P - cen).T))
                    minor, major = 4.0 * np.sqrt(max(ev[0], 0.0)), 4.0 * np.sqrt(max(ev[1], 0.0))
                    if cen[1] < c.dash_width_z and minor < c.dash_min_width and major < c.frag_max_len:
                        cls_img[sl][m] = 4                 # a thin piece: part of a solid line
                        continue
                    if major >= c.dash_dir_elong * max(minor, 1e-4) and cen[1] < 0.25:
                        ddir = evec[:, 1] * (1.0 if evec[1, 1] >= 0 else -1.0)   # pointing ahead (+Z)
                dashes.append((cen, sl, m, ddir))
            elif length >= c.solid_min_len:
                solids.append(Solid(self._order(P), 0, i))
                cls_img[sl][m] = 2
                solid_mask[sl][m] = 1
            else:
                cls_img[sl][m] = 3
        kept, dirs = [], []
        for cen, sl, m, ddir in dashes:
            frag = self._on_solid(cen, solids)
            cls_img[sl][m] = 4 if frag else 1
            if not frag:
                kept.append(cen)
                dirs.append(ddir)
        res.dashes = np.array(kept).reshape(-1, 2)
        self._dash_dirs = dirs
        res.solids = solids
        res.solid_mask = cv2.dilate(solid_mask, np.ones((5, 5), np.uint8))
        res.ink = cls_img

        res.chain = self._chain(res.dashes, solids)
        self._sides(res, t)
        self._t = t
        self._centre(res, s_near_z, s_far_z)
        self._turn(res, t)
        res.ms = (time.perf_counter() - t0) * 1e3
        self.last = res
        return res

    def _order(self, P: np.ndarray) -> np.ndarray:
        """Ground points of one line -> an ordered polyline from the end nearest the car: grid-cell centroids
        (cells wider than the line, so there is one per step along it), a minimum spanning tree over them, its
        longest path (a thick or bending line gives no zigzag), smoothed."""
        c = self.cfg
        q = np.round(P / c.cell_m).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        inv = inv.ravel()
        cnt = np.bincount(inv)
        C = np.column_stack([np.bincount(inv, P[:, 0]), np.bincount(inv, P[:, 1])]) / cnt[:, None]
        n = len(C)
        if n < 3:
            return C[np.argsort(C[:, 1])]
        D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))
        # Prim
        parent = np.full(n, -1)
        best = D[0].copy()
        inn = np.zeros(n, bool)
        inn[0] = True
        best[0] = np.inf
        par = np.zeros(n, int)
        for _ in range(n - 1):
            b = np.where(inn, np.inf, best)
            j = int(np.argmin(b))
            inn[j] = True
            parent[j] = par[j]
            upd = ~inn & (D[j] < best)
            best[upd] = D[j][upd]
            par[upd] = j
        adj = [[] for _ in range(n)]
        for j in range(1, n):
            w = D[j, parent[j]]
            if w <= 3.0 * c.cell_m:          # long tree edges = gaps: cut
                adj[j].append(parent[j])
                adj[parent[j]].append(j)

        def far(src):
            dist = np.full(n, -1.0)
            prev = np.full(n, -1)
            dist[src] = 0.0
            stack = [src]
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + D[u, v]
                        prev[v] = u
                        stack.append(v)
            return int(np.argmax(dist)), prev

        start = int(np.argmin(C[:, 1] + 0.3 * np.abs(C[:, 0])))   # the part nearest the car
        a, _ = far(start)
        b, prev = far(a)
        path = [b]
        while prev[path[-1]] >= 0:
            path.append(int(prev[path[-1]]))
        L = C[path]
        if np.hypot(*L[-1]) < np.hypot(*L[0]):        # near end first
            L = L[::-1]
        if len(L) >= 5:
            k = np.ones(3) / 3.0
            S2 = np.column_stack([np.convolve(L[:, 0], k, "same"), np.convolve(L[:, 1], k, "same")])
            S2[0], S2[-1] = L[0], L[-1]
            L = S2
        return L

    @staticmethod
    def _seg_dist(p: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
        ab = B - A
        t = np.clip(((p - A) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
        return float(np.min(np.linalg.norm(A + t[:, None] * ab - p, axis=1)))

    def _on_solid(self, p: np.ndarray, solids) -> bool:
        c = self.cfg
        for s in solids:
            S = s.pts
            if len(S) < 2:
                continue
            # the line, plus its end tangents extended by frag_ext
            d0 = S[0] - S[min(2, len(S) - 1)]
            d1 = S[-1] - S[max(len(S) - 3, 0)]
            e0 = S[0] + c.frag_ext * d0 / max(np.linalg.norm(d0), 1e-9)
            e1 = S[-1] + c.frag_ext * d1 / max(np.linalg.norm(d1), 1e-9)
            Q = np.vstack([e0, S, e1])
            if self._seg_dist(p, Q[:-1], Q[1:]) <= c.frag_tol:
                return True
        return False

    def _crosses(self, p, q, solids) -> bool:
        for s in solids:
            S = s.pts
            if len(S) < 2:
                continue
            # quick reject by box
            lo, hi = np.minimum(p, q), np.maximum(p, q)
            if (S[:, 0].max() < lo[0] or S[:, 0].min() > hi[0] or S[:, 1].max() < lo[1] or S[:, 1].min() > hi[1]):
                continue
            for a, b in zip(S[:-1], S[1:]):
                if _seg_cross(p, q, a, b):
                    return True
        return False

    def _chain(self, D: np.ndarray, solids) -> np.ndarray:
        c = self.cfg
        if len(D) == 0:
            self.prev_start = None
            return np.empty((0, 2))
        starts = []
        if self.prev_start is not None:
            d = np.linalg.norm(D - self.prev_start, axis=1)
            j = int(np.argmin(d))
            if d[j] <= c.keep_start_tol:
                starts.append(j)                   # last frame's start, found again
        ok = (D[:, 1] <= c.start_z_max) & (np.abs(D[:, 0]) <= c.start_x_max * self.lw)
        if ok.any():
            cost = D[:, 1] + 0.5 * np.abs(D[:, 0])
            cost[~ok] = np.inf
            fresh = int(np.argmin(cost))
            if fresh not in starts:
                starts.append(fresh)               # and a fresh start: a kept start locked onto a wrong dash
        if not starts:                             #   (Haim's board 004041 t 21.8: chain 1 instead of 4-8)
            self.prev_start = None
            return np.empty((0, 2))
        dirs = getattr(self, "_dash_dirs", [None] * len(D))
        chain = None
        for start in starts:                       # the longer chain; a tie keeps the earlier (the kept start)
            ch = self._chain_from(D, start, dirs, solids)
            if chain is None or len(ch) > len(chain):
                chain = ch
        C = D[chain]
        if len(C) >= 3 and C[-1, 1] > c.kink_z:
            a, b = C[-2] - C[-3], C[-1] - C[-2]
            cosk = float(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
            if cosk < np.cos(np.radians(c.kink_deg)):
                C = C[:-1]
        self.prev_start = C[0].copy()
        if len(C) >= 2:
            h0 = C[1] - C[0]
            self.prev_heading = h0 / max(np.linalg.norm(h0), 1e-9)
        return C

    def _chain_from(self, D: np.ndarray, start: int, dirs, solids) -> list[int]:
        c = self.cfg
        heading = self.prev_heading if self.prev_heading is not None else np.array([0.0, 1.0])
        heads = [heading]
        if dirs[start] is not None:
            dd = dirs[start] if float(dirs[start] @ heading) >= 0.0 else -dirs[start]
            if float(dd @ heading) >= c.side_dash_cos:
                heads = [dd]                       # the first dash points along the road (v0.x detector)
            else:
                # the dash points sideways (the road crosses in front of the car before a sharp turn): link both
                # ways along it and keep the longer chain
                heads = [dd, -dd]
        return max((self._link(D, start, h, dirs, solids) for h in heads), key=len)

    def _link(self, D: np.ndarray, start: int, heading: np.ndarray, dirs, solids) -> list[int]:
        c = self.cfg
        chain = [start]
        used = np.zeros(len(D), bool)
        used[start] = True
        cur = start
        per = c.period
        while True:
            v = D - D[cur]
            d = np.linalg.norm(v, axis=1)
            lim = c.link_turn0_deg if len(chain) == 1 else c.link_turn_deg
            cosmax = np.cos(np.radians(lim))
            cosang = (v @ heading) / np.maximum(d, 1e-9)
            ok = ~used & (d >= c.link_min) & (d <= c.link_max) & (cosang >= cosmax)
            if not ok.any():
                break
            ang = np.arccos(np.clip(cosang, -1, 1))
            cost = c.period_w * np.abs(d - per) / per + ang / np.radians(lim)
            cost[~ok] = np.inf
            nxt = None
            for j in np.argsort(cost)[:3]:
                if not np.isfinite(cost[j]):
                    break
                if not self._crosses(D[cur], D[j], solids):
                    nxt = int(j)
                    break
            if nxt is None:
                break
            new_h = v[nxt] / d[nxt]
            if dirs[nxt] is not None:              # the next link: where this dash points, too
                dd = dirs[nxt] if float(dirs[nxt] @ new_h) >= 0.0 else -dirs[nxt]
                new_h = (new_h + dd) / max(np.linalg.norm(new_h + dd), 1e-9)
            heading = new_h if len(chain) < 2 else (0.6 * new_h + 0.4 * heading) / np.linalg.norm(0.6 * new_h + 0.4 * heading)
            per = float(np.clip(d[nxt], 0.6 * c.period, 1.6 * c.period))
            used[nxt] = True
            chain.append(nxt)
            cur = nxt
        return chain

    def _sides(self, res: CurveResult, t: float) -> None:
        """Item 3: each solid line's side, from the dash chain if there is one, else from last frame's edges."""
        c = self.cfg
        C = res.chain
        widths: list[float] = []
        for s in res.solids:
            side = 0
            if len(C) >= 2:
                # signed distance of the line's points to the chain (+ = right of the direction of travel)
                seg_a, seg_b = C[:-1], C[1:]
                ab = seg_b - seg_a
                L2 = np.maximum((ab ** 2).sum(1), 1e-12)
                P = s.pts[:: max(len(s.pts) // 30, 1)]
                tt = np.clip(((P[:, None, :] - seg_a[None]) * ab[None]).sum(-1) / L2[None], 0, 1)
                proj = seg_a[None] + tt[..., None] * ab[None]
                dist = np.linalg.norm(P[:, None, :] - proj, axis=-1)
                k = np.argmin(dist, axis=1)
                r = P - proj[np.arange(len(P)), k]
                abk = ab[k]
                cross = abk[:, 1] * r[:, 0] - abk[:, 0] * r[:, 1]     # + = right
                dmed = float(np.median(dist[np.arange(len(P)), k])) / self.lw
                sgn = float(np.median(np.sign(cross)))
                if c.edge_min <= dmed <= c.edge_max and sgn != 0.0:
                    side = int(np.sign(sgn))
                    s.by_chain, s.seen_t = True, t
                    if len(C) >= c.min_dashes:
                        widths.append(dmed * self.lw)
            if side == 0 and self.prev_edges:
                best, bd = None, np.inf
                for e in self.prev_edges:
                    if e.seen_t is None or t - e.seen_t > c.track_age_s:
                        continue
                    P = s.pts[:: max(len(s.pts) // 30, 1)]
                    d = np.min(np.linalg.norm(P[:, None, :] - e.pts[None], axis=-1), axis=1)
                    md = float(np.median(d))
                    if md < bd:
                        best, bd = e, md
                if best is not None and bd <= c.track_tol:
                    side, s.seen_t = best.side, best.seen_t
            car = self._car_side(s)
            if side == 0 and car != 0:
                side, s.by_car = car, True
            elif side != 0 and car != 0 and car != side and not s.by_chain:
                side = 0                           # carried over against where the line is: not sure
            s.side = side
        self.prev_edges = [s for s in res.solids if s.side != 0]
        if widths and c.lw_learn > 0.0:
            w = float(np.clip(np.median(widths), c.lw_min, c.lw_max))
            self.lw += c.lw_learn * (w - self.lw)
        res.lane_w = self.lw

    def _car_side(self, s: Solid) -> int:
        """v0.6 rule: while the car is on the road, a long line beside it is the edge on that side."""
        c = self.cfg
        P = s.pts
        if len(P) < 3 or P[0, 1] > c.car_side_z or _arc(P)[-1] < c.car_side_len:
            return 0
        x0 = float(P[0, 0]) / self.lw
        return int(np.sign(x0)) if abs(x0) >= c.car_side_x else 0

    def _smooth_edge(self, P: np.ndarray) -> np.ndarray:
        """An edge polyline resampled every edge_step m (near part only) and smoothed: offsets of the raw polyline
        zigzagged on thick, blurred lines."""
        c = self.cfg
        P = P[: int(np.argmax(P[:, 1] > c.edge_z_max)) or len(P)] if (P[:, 1] > c.edge_z_max).any() else P
        a = _arc(P)
        if len(P) < 3 or a[-1] < 2 * c.edge_step:
            return P
        ss = np.arange(0.0, a[-1] + 1e-9, c.edge_step)
        R = np.column_stack([np.interp(ss, a, P[:, 0]), np.interp(ss, a, P[:, 1])])
        k = min(c.edge_smooth, len(R) if len(R) % 2 else len(R) - 1)
        if k >= 3:
            pad = k // 2
            Rp = np.vstack([np.repeat(R[:1], pad, 0), R, np.repeat(R[-1:], pad, 0)])
            ker = np.ones(k) / k
            R = np.column_stack([np.convolve(Rp[:, 0], ker, "valid"), np.convolve(Rp[:, 1], ker, "valid")])
        return R

    @staticmethod
    def _normals_r(P: np.ndarray) -> np.ndarray:
        d = np.gradient(P, axis=0)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        return np.column_stack([d[:, 1], -d[:, 0]])

    def _edge_centre(self, s: Solid) -> np.ndarray:
        """One edge moved one lane width toward the road (a left edge: to its right)."""
        P = self._smooth_edge(s.pts)
        return P - s.side * self.lw * self._normals_r(P)

    def _cues(self, res: CurveResult, t: float):
        """(cue, path) in the v0.x order: center (dashes) -> edges (midpoint) -> one_edge (a sure edge offset)."""
        c = self.cfg
        C = res.chain
        usable = [s for s in res.solids if s.side != 0 and len(s.pts) >= 3 and s.pts[0, 1] <= c.edge_near_z
                  and _arc(s.pts)[-1] >= c.edge_min_arc]
        L = max((s for s in usable if s.side < 0), key=lambda s: _arc(s.pts)[-1], default=None)
        R = max((s for s in usable if s.side > 0), key=lambda s: _arc(s.pts)[-1], default=None)
        mid = None
        if L is not None and R is not None:
            PL, PR = self._smooth_edge(L.pts), self._smooth_edge(R.pts)
            d = np.linalg.norm(PL[:, None, :] - PR[None], axis=-1)
            j = np.argmin(d, axis=1)
            dd = d[np.arange(len(PL)), j] / self.lw
            ok = (dd >= c.pair_min) & (dd <= c.pair_max)
            if ok.sum() >= 3:
                mid = 0.5 * (PL[ok] + PR[j[ok]])
        sure = [s for s in (L, R) if s is not None and (s.by_chain or s.by_car
                or (s.seen_t is not None and t - s.seen_t <= c.hug_age_s))]
        one = None
        if sure:
            s1 = max(sure, key=lambda s: _arc(s.pts)[-1])
            one = self._edge_centre(s1)
        edge_path = mid if mid is not None else one
        if len(C) >= c.min_dashes:
            return "center", self._extend(C, edge_path)
        if len(C) == 2:                           # the dashes come first, even two of them
            return "center", self._extend(C, edge_path)
        if mid is not None:
            return "edges", mid
        if one is not None:
            return "one_edge", one
        return "none", None

    def _extend(self, C: np.ndarray, E: np.ndarray | None) -> np.ndarray:
        """The chain, then on along an edge-derived centre past its last dash (if that centre passes the last
        dash within chain2_tol lane widths)."""
        if not self.cfg.extend or E is None or len(E) < 2:
            return C
        d = np.linalg.norm(E - C[-1], axis=1)
        j = int(np.argmin(d))
        if d[j] / self.lw > self.cfg.chain2_tol or j >= len(E) - 1:
            return C
        # the edge path must go on away from the chain (same direction as its last link)
        if float((E[j + 1] - E[j]) @ (C[-1] - C[-2])) <= 0.0:
            return C
        return np.vstack([C, E[j + 1:]])

    def _centre(self, res: CurveResult, z_near: float, z_far: float) -> None:
        c = self.cfg
        need = max(z_far - z_near, 0.02)              # arc length from the near row to the far point
        C = res.chain
        src, path = self._cues(res, self._t)
        if path is None:
            res.source = "none"
            return
        res.centre, res.source = path, src
        # the path may start ahead of the near row: that part is straight on to it
        gap = max(path[0, 1] - z_near, 0.0)
        s_far = need - gap
        total = _arc(path)[-1]
        if s_far <= 0.0:
            # the far point is before the first point: along the straight line from the car's near row to it
            P0 = path[0]
            a = need / max(gap, 1e-6)
            p = np.array([P0[0] * a, z_near + (P0[1] - z_near) * a])
        elif s_far <= total:
            p = _at_arc(path, s_far)
        elif total >= 0.6 * s_far and len(path) >= 2:
            p = path[-1]
        else:
            if src != "center" or len(C) < c.min_dashes:
                return
            p = path[-1]
        res.far_pt = p
        res.e_far = float(p[0] / self.lw)

    def _turn(self, res: CurveResult, t: float) -> None:
        """Item 2: the first sharp turn of the centre path, or of a side-known solid line near the car (never
        against the centre path's own bend)."""
        c = self.cfg
        best, src = 0.0, ""
        path_d = 0.0
        if res.source == "center" and len(res.chain) >= c.min_dashes:   # the dash chain (not an edge-derived path)
            path_d, _ = _turning(res.centre, c.turn_s)
            res.path_turn_deg = float(path_d) if abs(path_d) < 190.0 else 0.0
            if c.turn_deg <= abs(path_d) < 190.0:
                best, src = path_d, res.source
        if best == 0.0:
            for s in res.solids:
                if (not s.by_chain or len(s.pts) < 4 or s.pts[0, 1] > c.turn_edge_z0
                        or _arc(s.pts)[-1] < c.turn_edge_len):
                    continue
                d, si = _turning(s.pts, 1.0)
                if d != 0.0 and si / abs(np.radians(d)) < c.turn_r_min:
                    continue
                chain_ok = len(res.chain) >= c.min_dashes
                agrees = (path_d * d > 0.0 and abs(path_d) >= 10.0) if chain_ok else True
                if c.turn_deg <= abs(d) < 190.0 and abs(d) > abs(best) and agrees:
                    best, src = d, "edgeL" if s.side < 0 else "edgeR"
        if best != 0.0:
            self.turn, self.turn_t, self.turn_deg, self.turn_src = int(np.sign(best)), t, best, src
        elif self.turn_t is not None and t - self.turn_t > c.turn_hold_s:
            self.turn, self.turn_deg, self.turn_src = 0, 0.0, ""
        res.turn, res.turn_deg, res.turn_src = self.turn, self.turn_deg, self.turn_src
