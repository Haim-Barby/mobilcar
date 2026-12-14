"""Procedural tracks: a two-lane road with a dashed centre line and red curbs.

World frame: metres, x right, y up, heading psi counter-clockwise from +x.
A track is a closed centre line (the dashed middle line, which is the target)
sampled every `ds` metres. The road is two lanes wide: the edge lines sit one
lane width `lane_w` on each side of the centre line.

Lateral offsets use the image convention of `LaneState`: + = to the right of
the direction of travel.

Fixed tracks are built from straight/arc segments. Each one is a "half" whose
net turn is 180 degrees, repeated twice: the second half is the first one
rotated by 180 degrees, so the loop closes exactly. The hold-out and the
random training tracks are smooth closed curves r(theta) in polar form.

Obstacles are flat (the car does not collide with them; avoidance is out of
scope). `occluder` hides the lines under it; `decoy` has a line-like colour and
pulls the detected line towards itself (plan-review-notes §3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DS = 0.01  # m between centre-line samples
PAD = 256  # samples of wrap-around padding, so windows near the start are plain slices


@dataclass(frozen=True)
class Seg:
    length: float = 0.0       # straight length (m); ignored for arcs
    radius: float = 0.0       # arc radius (m); 0 = straight
    angle_deg: float = 0.0    # arc turn, + = left (counter-clockwise)


@dataclass(frozen=True)
class Obstacle:
    s: float                  # start, metres along the centre line
    lat: float                # centre of the obstacle, m, + = right of the centre line
    length: float             # along the track (m)
    width: float              # across the track (m)
    kind: str                 # "occluder" | "decoy"


@dataclass
class Track:
    id: str
    lane_w: float             # one lane, centre line to edge line (m)
    xy: np.ndarray            # (N, 2) centre line
    psi: np.ndarray           # (N,) heading (rad)
    kappa: np.ndarray         # (N,) signed curvature, + = left
    obstacles: tuple[Obstacle, ...] = ()
    holdout: bool = False
    lane_w_s: np.ndarray | None = None        # (N,) lane width along the track (S14e); None = lane_w everywhere
    s: np.ndarray = field(init=False)
    length: float = field(init=False)
    right: np.ndarray = field(init=False)      # (N, 2) unit vector to the right
    left_edge: np.ndarray = field(init=False)
    right_edge: np.ndarray = field(init=False)

    def __post_init__(self):
        n = len(self.xy)
        self.s = np.arange(n) * DS
        self.length = n * DS
        self.right = np.stack([np.sin(self.psi), -np.cos(self.psi)], axis=1)
        self.w_s = np.full(n, float(self.lane_w)) if self.lane_w_s is None else np.asarray(self.lane_w_s, float)
        self.left_edge = self.xy - self.w_s[:, None] * self.right
        self.right_edge = self.xy + self.w_s[:, None] * self.right
        # modulo indices, so tracks shorter than PAD samples (micro tracks, ~2 m) wrap correctly too
        idx = np.arange(-PAD, n + PAD) % n
        wrap = lambda a: a[idx]
        self.lines_pad = wrap(np.stack([self.left_edge, self.xy, self.right_edge], 1))  # (N+2P, 3, 2)

    @property
    def n(self) -> int:
        return len(self.xy)

    def pose_at(self, s: float) -> tuple[float, float, float]:
        i = int(round(s / DS)) % self.n
        return float(self.xy[i, 0]), float(self.xy[i, 1]), float(self.psi[i])

    def project(self, p: np.ndarray, hint: int | None = None, window: int = 60) -> tuple[int, float, float]:
        """Nearest centre-line sample to point p -> (index, s, lateral m, + = right)."""
        p = np.asarray(p, float)
        if hint is None:
            d = self.xy - p
            j = int(np.argmin(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]))
        else:
            w = min(window, PAD)
            d = self.lines_pad[hint + PAD - w: hint + PAD + w + 1, 1] - p
            j = (hint - w + int(np.argmin(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]))) % self.n
        rx, ry = p[0] - self.xy[j, 0], p[1] - self.xy[j, 1]
        r = self.right[j]
        along = -rx * r[1] + ry * r[0]          # forward unit = (-r_y, r_x)
        return j, (self.s[j] + along) % self.length, float(rx * r[0] + ry * r[1])

    def lateral_many(self, pts: np.ndarray, hint: int, window: int = 40, with_width: bool = False):
        """Lateral offsets (m, + = right) of several points near sample `hint`, in one pass.
        `with_width`: also the lane width at each point's nearest sample."""
        w = min(window, PAD)
        d = self.lines_pad[hint + PAD - w: hint + PAD + w + 1, 1][None, :, :] - pts[:, None, :]
        j = (hint - w + np.argmin((d * d).sum(-1), axis=1)) % self.n
        rel = pts - self.xy[j]
        lat = (rel * self.right[j]).sum(-1)
        return (lat, self.w_s[j]) if with_width else lat

    def min_self_clearance(self) -> float:
        """Smallest distance between centre-line samples that are more than 4 lane widths
        apart along the track. Must exceed the road width (2 lane_w) or the road overlaps itself."""
        step = 5
        pts = self.xy[::step]
        m = len(pts)
        d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        k = np.arange(m)
        gap = np.abs(k[:, None] - k[None, :])
        gap = np.minimum(gap, m - gap) * step * DS
        # only compare points that are far apart along the track
        mask = gap > 4.0 * self.lane_w
        return float(d[mask].min()) if mask.any() else float("inf")


# --- construction --------------------------------------------------------------------------

def _integrate(segs: list[Seg]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kap = []
    for g in segs:
        if g.radius > 0:
            n = int(round(g.radius * np.radians(abs(g.angle_deg)) / DS))
            # whole samples: curvature that gives the exact turn (radius moves by < DS)
            kap.append(np.full(n, np.radians(g.angle_deg) / (n * DS)))
        else:
            kap.append(np.zeros(int(round(g.length / DS))))
    k = np.concatenate(kap)
    psi = np.concatenate([[0.0], np.cumsum(k * DS)])
    # exact integration of a constant-curvature step
    p0, p1 = psi[:-1], psi[1:]
    small = np.abs(k) < 1e-12
    ks = np.where(small, 1.0, k)
    dx = np.where(small, DS * np.cos(p0), (np.sin(p1) - np.sin(p0)) / ks)
    dy = np.where(small, DS * np.sin(p0), (np.cos(p0) - np.cos(p1)) / ks)
    xy = np.concatenate([[[0.0, 0.0]], np.cumsum(np.stack([dx, dy], 1), 0)])[:-1]
    return xy, psi[:-1], k


def from_half(track_id: str, half: list[Seg], lane_w: float, **kw) -> Track:
    """Closed track from a half with a net turn of 180 degrees, repeated twice."""
    turn = sum(g.angle_deg for g in half if g.radius > 0)
    if abs(turn - 180.0) > 1e-6:
        raise ValueError(f"half must turn +180 degrees, got {turn}")
    xy, psi, k = _integrate(half + half)
    return Track(track_id, lane_w, xy, psi, k, **kw)


def polar_track(track_id: str, seed: int, lane_w: float, r0: float = 2.2,
                min_radius: float = 0.8, **kw) -> Track:
    """Smooth closed curve r(theta) = r0 (1 + sum a_k cos(k theta + phi_k)), k = 2..4.

    Amplitudes shrink until the tightest bend has radius >= min_radius."""
    rng = np.random.default_rng(seed)
    amps = rng.uniform(0.05, 0.22, 3)
    phis = rng.uniform(0, 2 * np.pi, 3)
    th = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    for _ in range(30):
        r = r0 * (1 + sum(a * np.cos((i + 2) * th + ph) for i, (a, ph) in enumerate(zip(amps, phis))))
        xy = np.stack([r * np.cos(th), r * np.sin(th)], 1)
        seg = np.diff(np.vstack([xy, xy[:1]]), axis=0)
        cum = np.concatenate([[0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
        total = cum[-1]
        su = np.arange(0, total - DS / 2, DS)
        closed = np.vstack([xy, xy[:1]])
        pts = np.stack([np.interp(su, cum, closed[:, 0]), np.interp(su, cum, closed[:, 1])], 1)
        d1 = (np.roll(pts, -1, 0) - np.roll(pts, 1, 0)) / (2 * DS)
        d2 = (np.roll(pts, -1, 0) - 2 * pts + np.roll(pts, 1, 0)) / DS ** 2
        kap = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(d1[:, 0], d1[:, 1]) ** 3
        if np.max(np.abs(kap)) <= 1.0 / min_radius:
            break
        amps = amps * 0.85
    psi = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
    return Track(track_id, lane_w, pts, psi, kap, **kw)


def place_obstacles(track: Track, n_occluders: int, n_decoys: int, seed: int,
                    scale: float = 1.0) -> tuple[Obstacle, ...]:
    """Random flat obstacles, kept clear of the first 1.5 m (start). `scale` multiplies every
    size and the start clearance (micro tracks: lane 0.05 m instead of 0.35 m)."""
    rng = np.random.default_rng(seed)
    w = track.lane_w
    k = scale
    out = []
    for _ in range(n_occluders):
        line = rng.choice([-w, 0.0, w])                       # over a line
        out.append(Obstacle(float(rng.uniform(1.5 * k, track.length - 0.5 * k)), float(line + rng.normal(0, 0.05 * w)),
                            float(rng.uniform(0.15, 0.35) * k), float(rng.uniform(0.10, 0.25) * k), "occluder"))
    for _ in range(n_decoys):
        lat = rng.choice([-1, 1]) * rng.uniform(0.3, 0.75) * w  # between two lines
        out.append(Obstacle(float(rng.uniform(1.5 * k, track.length - 0.5 * k)), float(lat),
                            float(rng.uniform(0.08, 0.20) * k), float(rng.uniform(0.02, 0.06) * k), "decoy"))
    return tuple(sorted(out, key=lambda o: o.s))


def lane_profile(n: int, lane_w: float, rel_sd: float, lo: float, hi: float, wavelength_m: float,
                 seed: int) -> np.ndarray:
    """Lane width along a closed track (S14e): lane_w x (1 + rel_sd z(s)), z a smooth periodic
    unit-sd Gaussian process with correlation length ~wavelength_m / 4, clipped to [lo, hi] m
    (hand-drawn road 9-15 cm, S13b: lo 0.045, hi 0.075)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    f = np.fft.rfftfreq(n, DS)
    z = np.fft.irfft(np.fft.rfft(z) * np.exp(-0.5 * (f * wavelength_m / 2) ** 2), n)
    z /= z.std() + 1e-12
    return np.clip(lane_w * (1 + rel_sd * z), lo, hi)


def from_points(track_id: str, xy: np.ndarray, lane_w: float, **kw) -> Track:
    """Closed track from centre-line samples DS apart (a traced drawing): heading and curvature
    by periodic central differences."""
    d1 = (np.roll(xy, -1, 0) - np.roll(xy, 1, 0)) / (2 * DS)
    d2 = (np.roll(xy, -1, 0) - 2 * xy + np.roll(xy, 1, 0)) / DS ** 2
    kap = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(d1[:, 0], d1[:, 1]) ** 3
    psi = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
    return Track(track_id, lane_w, xy, psi, kap, **kw)


# --- catalogue -----------------------------------------------------------------------------

LANE_W = 0.35  # m, estimate until the mat is measured (car.yaml carries the range)

_HALVES = {
    # rectangle with tight corners: long straights and sharp bends like the sample videos
    "video": [Seg(2.5), Seg(radius=0.8, angle_deg=90), Seg(1.2), Seg(radius=0.8, angle_deg=90)],
    "oval": [Seg(3.0), Seg(radius=1.2, angle_deg=180)],
    # S-bend: left 120, right 60, left 120
    "s_bend": [Seg(1.5), Seg(radius=1.0, angle_deg=120), Seg(0.4), Seg(radius=1.0, angle_deg=-60),
               Seg(0.4), Seg(radius=1.0, angle_deg=120)],
    "chicane": [Seg(1.0), Seg(radius=0.9, angle_deg=90), Seg(0.8), Seg(radius=0.9, angle_deg=-90),
                Seg(0.8), Seg(radius=0.9, angle_deg=90), Seg(0.6), Seg(radius=1.2, angle_deg=90)],
}
_OBSTACLES = {"video": (0, 0), "oval": (2, 0), "s_bend": (2, 1), "chicane": (1, 2), "holdout": (2, 2)}
FIXED = ("oval", "s_bend", "chicane")
ALL = ("video",) + FIXED + ("holdout",)
HOLDOUT_SEED = 9001


# --- micro tracks (S14): the real car's scale --------------------------------------------------
# The real car is a micro car (wheelbase 0.044 m, R_min ~0.13 m at full lock, car_real.yaml) on a
# hand-drawn road ~10 cm wide (lane_w ~0.05 m, centre line to edge). The home board's tightest bend
# has a centre-line radius of ~0.115 m < R_min (S13b), so `m_tight` and `m_uturn` hold bends the car
# cannot follow on the centre line: it must ride outside it (the lane leaves ~3.6 cm for the wheels).
MICRO_LANE_W = 0.05
MICRO_R_TIGHT = 0.115       # S13b home board, tightest centre-line radius
_MICRO_HALVES = {
    "m_oval": [Seg(0.40), Seg(radius=0.20, angle_deg=180)],
    # home-board S-section: left 120, right 60, left 120, all at the measured 0.115 m
    "m_tight": [Seg(0.30), Seg(radius=MICRO_R_TIGHT, angle_deg=120), Seg(0.06),
                Seg(radius=MICRO_R_TIGHT, angle_deg=-60), Seg(0.06), Seg(radius=MICRO_R_TIGHT, angle_deg=120)],
    # the board loop's sharp end: a 180-degree hairpin at 0.115 m
    "m_uturn": [Seg(0.50), Seg(radius=MICRO_R_TIGHT, angle_deg=180)],
    # just above R_min: followable only near full lock
    "m_hairpin": [Seg(0.45), Seg(radius=0.14, angle_deg=90), Seg(0.15), Seg(radius=0.14, angle_deg=90)],
    "m_chicane": [Seg(0.25), Seg(radius=0.16, angle_deg=90), Seg(0.12), Seg(radius=0.16, angle_deg=-90),
                  Seg(0.12), Seg(radius=0.16, angle_deg=90), Seg(0.10), Seg(radius=0.20, angle_deg=90)],
}
_MICRO_OBSTACLES = {"m_oval": (1, 0), "m_tight": (1, 1), "m_uturn": (0, 1), "m_hairpin": (1, 0),
                    "m_chicane": (1, 1), "m_holdout": (1, 1)}
MICRO_R0 = 0.40             # polar micro tracks: mean radius (m)
MICRO_TRAIN = ("m_oval", "m_tight", "m_uturn", "m_hairpin", "m_chicane", "mrand1", "mrand2", "mrand3")
MICRO_ALL = MICRO_TRAIN[:5] + ("m_holdout",)


def micro_min_radius(seed: int) -> float:
    """Tightest bend of a random micro track: 0.11-0.20 m, so about a third are below R_min."""
    return float(np.random.default_rng(seed + 7).uniform(0.11, 0.20))


# --- traced drawings (S14e): real hand-drawn tracks, hold-out only --------------------------------
# x_friend: the operator's friend's board (photo races/1000398482.jpg, app.tools.trace_track), scaled
# so the median lane is 0.05 m. Its tightest bends (P tip, corners, hairpins) have centre-line radii
# of ~3-6 cm, far below R_min (0.13 m); the top-left corner was outside the photo (bridged).
TRACKS_DIR = Path(__file__).resolve().parent / "tracks"
TRACED = ("x_friend", "x_home", "x_home_rev", "pink_a", "pink_b")
# mobilcar 2026-12-13 (tools/trace_pink_board.py): x_home_rev = x_home driven clockwise; pink_a / pink_b = the pink
# board (70 x 100 cm photo, scale from the board width) driven counter-clockwise (route A) / clockwise (route B).
# x_home (S14r): the operator's home board (races/s14q4_phone_a.mp4, trace_track --board home), 70 x 100 cm.
# Its geometry is a measurement, so it keeps its own size and lane widths whatever lane the car draws.
FIXED_SCALE = ("x_home", "x_home_rev", "pink_a", "pink_b")
# named places, metres along the centre line (start line on the left straight = 0, counter-clockwise)
SPOTS = {"x_home": (("bottom-left corner", 0.30, 0.65), ("bottom-right corner", 0.80, 1.05), ("S entry", 1.05, 1.40),
                    ("S right U", 1.40, 1.86), ("S exit", 1.86, 2.10), ("corner after S", 2.10, 2.55),
                    ("top-left corner", 2.55, 2.95))}


def spot_name(track_id: str, s: float) -> str:
    return next((n for n, a, b in SPOTS.get(track_id, ()) if a <= s < b), "straight" if track_id in SPOTS else "")
# never in tune.py's tracks
HOLDOUT_IDS = ("holdout", "m_holdout") + TRACED


def is_micro(track_id: str) -> bool:
    return track_id.startswith("m_") or track_id.startswith("mrand") or track_id in TRACED


def _traced_track(track_id: str, lane_w: float, vary: bool) -> Track:
    a = np.loadtxt(TRACKS_DIR / f"{track_id}.csv", delimiter=",", comments="#", skiprows=2)
    if track_id in FIXED_SCALE:
        lane_w, vary = MICRO_LANE_W, True
    k = lane_w / MICRO_LANE_W
    xy, w = a[:, :2] * k, a[:, 2] * k
    return from_points(track_id, xy, lane_w, holdout=True, lane_w_s=w if vary else None)


def get_track(track_id: str, lane_w: float = LANE_W, lane_vary: tuple | None = None, vary_seed: int = 0) -> Track:
    """'video', 'oval', 's_bend', 'chicane', 'holdout' or 'rand<seed>' (training);
    micro (S14, real-car scale): 'm_oval', 'm_tight', 'm_uturn', 'm_hairpin', 'm_chicane',
    'm_holdout' or 'mrand<seed>' (training); traced hold-out drawings (S14e): 'x_friend', 'x_home' (S14r).

    `lane_vary` = (rel_sd, lo_m, hi_m, wavelength_m): lane width varying along the track
    (S14e, `lane_profile`, seeded by `vary_seed` and the track id); a traced track uses its
    measured widths instead. None = one width everywhere (as before S14e)."""
    if track_id in TRACED:
        return _traced_track(track_id, lane_w, lane_vary is not None)
    if is_micro(track_id):
        t = _micro_track(track_id, lane_w)
    else:
        t = _big_track(track_id, lane_w)
    if lane_vary is not None:
        rel_sd, lo, hi, wl = lane_vary          # lo / hi in metres at the micro lane (0.05 m), scaled with lane_w
        sc = t.lane_w / MICRO_LANE_W
        seed = vary_seed * 1009 + sum(map(ord, track_id))
        t = Track(t.id, t.lane_w, t.xy, t.psi, t.kappa, t.obstacles, t.holdout,
                  lane_w_s=lane_profile(t.n, t.lane_w, rel_sd, lo * sc, hi * sc, wl * sc, seed))
    return t


def _big_track(track_id: str, lane_w: float) -> Track:
    if track_id in _HALVES:
        t = from_half(track_id, _HALVES[track_id], lane_w)
    elif track_id == "holdout":
        t = polar_track("holdout", HOLDOUT_SEED, lane_w, holdout=True)
    elif track_id.startswith("rand"):
        seed = int(track_id[4:])
        t = polar_track(track_id, seed, lane_w)
        t.obstacles = place_obstacles(t, 2, 2, seed + 1)
        return t
    else:
        raise KeyError(track_id)
    n_occ, n_dec = _OBSTACLES[track_id]
    t.obstacles = place_obstacles(t, n_occ, n_dec, seed=sum(map(ord, track_id)))
    return t


def _micro_track(track_id: str, lane_w: float) -> Track:
    k = lane_w / LANE_W
    if track_id in _MICRO_HALVES:
        t = from_half(track_id, _MICRO_HALVES[track_id], lane_w)
        n_occ, n_dec = _MICRO_OBSTACLES[track_id]
        oseed = sum(map(ord, track_id))
    elif track_id == "m_holdout":
        t = polar_track("m_holdout", HOLDOUT_SEED, lane_w, r0=MICRO_R0, min_radius=MICRO_R_TIGHT, holdout=True)
        (n_occ, n_dec), oseed = _MICRO_OBSTACLES["m_holdout"], sum(map(ord, track_id))
    elif track_id.startswith("mrand"):
        seed = int(track_id[5:])
        t = polar_track(track_id, seed, lane_w, r0=MICRO_R0, min_radius=micro_min_radius(seed))
        n_occ, n_dec, oseed = 1, 1, seed + 1
    else:
        raise KeyError(track_id)
    t.obstacles = place_obstacles(t, n_occ, n_dec, seed=oseed, scale=k)
    return t


# --- top-down texture (S8 renders FPV from it) ------------------------------------------------

# BGR colours matched to the sample videos and to the detector's HSV ranges (real.yaml):
# navy asphalt (H ~111, S ~107, V ~62 is inside the asphalt range), beige floor that is
# neither white, red, yellow nor asphalt, white paint, red/white curbs.
PALETTE = {"floor": (140, 170, 190), "road": (62, 44, 36), "paint": (238, 238, 238),
           "curb_red": (40, 40, 200), "curb_white": (230, 230, 230), "occluder": (30, 30, 30),
           "decoy": (245, 245, 245)}


def render_topdown(track: Track, px_per_m: float = 100.0, margin_m: float = 0.6, palette: dict | None = None,
                   seed: int | None = None) -> tuple[np.ndarray, tuple]:
    """BGR top-down image + (origin_xy, px_per_m). Floor, navy road, red/white curbs,
    white edge lines, dashed white centre line, obstacles (occluder dark, decoy white).
    With `seed`: grain on the mat and a few soft light reflections (plan stage 4)."""
    import cv2

    col = {**PALETTE, **(palette or {})}
    allp = np.vstack([track.left_edge, track.right_edge])
    lo = allp.min(0) - margin_m
    hi = allp.max(0) + margin_m
    wh = np.ceil((hi - lo) * px_per_m).astype(int)
    img = np.full((wh[1], wh[0], 3), col["floor"], np.uint8)

    def to_px(p):
        q = (np.asarray(p) - lo) * px_per_m
        return np.stack([q[..., 0], wh[1] - q[..., 1]], -1).round().astype(np.int32)

    lw = max(int(0.025 * px_per_m), 1)
    # loops run counter-clockwise, so the right edge is the outer boundary; the mat runs
    # a little past the edge lines, under the curbs
    cv2.fillPoly(img, [to_px(track.xy + (track.lane_w + 0.10) * track.right)], col["road"])
    cv2.fillPoly(img, [to_px(track.xy - (track.lane_w + 0.10) * track.right)], col["floor"])
    # inner/outer curbs: alternating red and white blocks outside the edge lines, with a strip
    # of dark mat between (as on the real mat; touching, a white block and the edge line would
    # read as one run twice as wide as a line)
    for edge, sgn in ((track.left_edge, -1), (track.right_edge, 1)):
        curb = edge + sgn * 0.06 * track.right
        block = int(0.10 / DS)
        for i in range(0, track.n - block, block):
            c = col["curb_red"] if (i // block) % 2 == 0 else col["curb_white"]
            cv2.polylines(img, [to_px(curb[i:i + block + 1])], False, c, max(int(0.035 * px_per_m), 1))
        cv2.polylines(img, [to_px(edge)], True, col["paint"], lw)
    dash = int(0.10 / DS)
    for i in range(0, track.n - dash, 2 * dash):
        cv2.polylines(img, [to_px(track.xy[i:i + dash])], False, col["paint"], lw)
    for o in track.obstacles:
        i0 = int(o.s / DS) % track.n
        i1 = int((o.s + o.length) / DS) % track.n
        idx = np.arange(i0, i0 + ((i1 - i0) % track.n) + 1) % track.n
        c = track.xy[idx] + o.lat * track.right[idx]
        cv2.polylines(img, [to_px(c)], False, col[o.kind], max(int(o.width * px_per_m), 1))
    if seed is not None:
        rng = np.random.default_rng(seed)
        f = img.astype(np.float32)
        f += rng.normal(0, 6, img.shape[:2])[..., None]           # mat grain
        light = np.zeros(img.shape[:2], np.float32)
        for _ in range(int(rng.integers(2, 6))):                    # soft reflections of ceiling lights
            cx, cy = rng.uniform(0, wh[0]), rng.uniform(0, wh[1])
            r = rng.uniform(0.2, 0.6) * px_per_m
            cv2.circle(light, (int(cx), int(cy)), int(r), float(rng.uniform(15, 40)), -1)
        light = cv2.GaussianBlur(light, (0, 0), 0.3 * px_per_m)
        img = np.clip(f + light[..., None], 0, 255).astype(np.uint8)
    return img, (lo, px_per_m)


# --- micro paper mat (S14b) ---------------------------------------------------------------------

# Hand-drawn paper track at the real car's scale (S9c look, S13b home board): white paper, black
# marker lines ~3-5 mm with thickness varying along the line, wobble, irregular dashes; the floor
# beyond the paper is warm (wood / beige), which the S13d-b paper guard treats as "not paper".
# The paper is neutral (S < the guard's warm S 6), so the guard keeps its warm test on.
PAPER = {"paper": (220, 221, 221), "ink": (38, 38, 38), "floor": (88, 118, 150),
         "occluder": (120, 124, 128), "decoy": (70, 70, 74)}


def _smooth_noise(n: int, rng: np.random.Generator, wavelength_m: float) -> np.ndarray:
    """Unit-sd smooth periodic noise along a closed line of n samples DS apart."""
    z = rng.standard_normal(n)
    f = np.fft.rfftfreq(n, DS)
    z = np.fft.irfft(np.fft.rfft(z) * np.exp(-0.5 * (f * wavelength_m / 2) ** 2), n)
    return z / (z.std() + 1e-12)


def render_paper(track: Track, px_per_m: float = 2000.0, margin_m: float = 0.12, seed: int | None = 0,
                 line_w: tuple = (0.003, 0.005), wobble_m: float = 0.001, dash: tuple = (0.03, 0.06),
                 gap: tuple = (0.02, 0.05)) -> tuple[np.ndarray, tuple]:
    """BGR top-down micro mat + (origin_xy, px_per_m), the paper counterpart of `render_topdown`.

    Paper sheet = the track's bounding box + `margin_m` (warm floor beyond it), solid black edge
    lines and a dashed centre line drawn by hand: each line has its own thickness profile in
    `line_w` (m, smooth along the line), a lateral wobble of s.d. `wobble_m` (wavelength ~15 cm,
    so the lines stay parallel to the road on the scale the detector fits), marker darkness
    varying along the stroke, dash / gap lengths uniform in `dash` / `gap` (m). With `seed`:
    paper grain and slow shading (a ceiling lamp's falloff), as in the real board frames."""
    import cv2

    rng = np.random.default_rng(0 if seed is None else seed)
    col = PAPER
    allp = np.vstack([track.left_edge, track.right_edge])
    lo = allp.min(0) - margin_m - 0.15
    hi = allp.max(0) + margin_m + 0.15
    wh = np.ceil((hi - lo) * px_per_m).astype(int)
    img = np.full((wh[1], wh[0], 3), col["floor"], np.uint8)

    def to_px(p):
        q = (np.asarray(p) - lo) * px_per_m
        return np.stack([q[..., 0], wh[1] - q[..., 1]], -1)

    p0 = to_px(allp.min(0) - margin_m)
    p1 = to_px(allp.max(0) + margin_m)
    cv2.rectangle(img, (int(p0[0]), int(p1[1])), (int(p1[0]), int(p0[1])), col["paper"], -1)

    n = track.n
    ink = np.zeros(img.shape[:2], np.float32)       # 0..1 ink coverage, composited once at the end
    sh = 16                                          # cv2 sub-pixel shift (4 bits)

    def stroke(line: np.ndarray, keep: np.ndarray) -> None:
        w = line_w[0] + (line_w[1] - line_w[0]) * (0.5 + 0.5 * np.tanh(_smooth_noise(n, rng, 0.10)))
        dark = np.clip(0.85 + 0.12 * _smooth_noise(n, rng, 0.06), 0.6, 1.0)
        c = line + (wobble_m * _smooth_noise(n, rng, 0.15))[:, None] * track.right
        a = to_px(c - (w / 2)[:, None] * track.right) * sh
        b = to_px(c + (w / 2)[:, None] * track.right) * sh
        for lev in np.unique(np.round(dark[keep], 1)):     # one fillPoly per darkness level
            idx = np.nonzero(keep & (np.round(dark, 1) == lev))[0]
            j = (idx + 1) % n
            ok = keep[j]
            idx, j = idx[ok], j[ok]
            quads = np.stack([a[idx], a[j], b[j], b[idx]], 1).round().astype(np.int32)
            cv2.fillPoly(ink, list(quads), float(lev), shift=4)

    solid = np.ones(n, bool)
    stroke(track.left_edge, solid)
    stroke(track.right_edge, solid)
    on = np.zeros(n, bool)
    s, drawing = 0.0, bool(rng.integers(2))
    while s < track.length:                          # irregular dashes
        L = rng.uniform(*(dash if drawing else gap))
        i0, i1 = int(s / DS), min(int((s + L) / DS), n)
        on[i0:i1] = drawing
        s += L
        drawing = not drawing
    stroke(track.xy, on)

    for o in track.obstacles:                        # occluder: an object lying on the mat; decoy: a stray mark
        i0 = int(o.s / DS) % n
        i1 = int((o.s + o.length) / DS) % n
        idx = np.arange(i0, i0 + ((i1 - i0) % n) + 1) % n
        c = to_px(track.xy[idx] + o.lat * track.right[idx]).round().astype(np.int32)
        width = max(int(o.width * px_per_m), 1) if o.kind == "occluder" else max(int(0.003 * px_per_m), 1)
        cv2.polylines(img, [c], False, col[o.kind], width, lineType=cv2.LINE_AA)

    f = img.astype(np.float32)
    inkc = np.array(col["ink"], np.float32)
    f += ink[..., None] * (inkc - f)
    if seed is not None:
        f += rng.normal(0, 4.0, img.shape[:2])[..., None]                 # paper grain
        small = rng.normal(0, 1, (max(wh[1] // 400, 2), max(wh[0] // 400, 2))).astype(np.float32)
        shade = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.0), (wh[0], wh[1]), interpolation=cv2.INTER_CUBIC)
        f *= (1.0 + 0.06 * shade / (shade.std() + 1e-6))[..., None]      # slow shading, +-6 % s.d.
    return np.clip(f, 0, 255).astype(np.uint8), (lo, px_per_m)
