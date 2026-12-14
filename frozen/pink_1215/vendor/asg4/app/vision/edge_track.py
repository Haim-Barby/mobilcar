"""Tracked-edge fallback after the filter (S14p, paper mat only; off by default).

Phone video of the S hairpin (S13s, 2026-12-06): at the apex the road runs across the image,
no line is accepted (the filter holds), the held stale centre steers the wrong way on entry,
and after the hairpin a lone edge is given the wrong side from scratch (the board's inner edge
taken for a LEFT edge, so the car steers off the board). The inner edge itself is seen the whole
time, as one connected line component however it bends.

Priority per frame (decided with the user):
1. trusted frame (the filter accepted a strong detection: the centre line or both edges, and its
   confidence >= `conf_trust`; after a fallback, `trust_frames` of them in a row): pass the
   filter's state through and remember the edge it matched (the side with more matched points)
   and the turn direction;
2. otherwise, for at most `track_s` after the last trusted frame: follow THE SAME line,
   found again as the connected component (detector `_cc`) under last frame's edge pixels. The
   target is that edge moved `offset` lane widths along its ground normal toward the car (the car
   is on the road, so this is the road side; a lone line's side is never re-assigned from the
   type model while tracking);
3. edge not found: hold the turn direction (`hold_e` lane widths toward where the target last
   was) for at most `hold_s`;
4. then stop (confidence 0) until a trusted frame.

The output is a LaneState like the filter's, so PD reads it unchanged (x at its near / far rows).

S14q (drive 224945, both off by default): at a left corner the tracker followed the OUTER edge (more
points) and its target (edge + 0.5 lane widths) was the outer lane, so it steered right into a left
corner. `keep_offset`: the target keeps the trusted centre's ground distance from the remembered edge
(clipped to `offset_min`..`offset_max`), so the target continues the centre line the car was driving on
instead of jumping lanes; `prefer_inner`: remember the edge on the inside of the trusted centre's turn
when it has enough points (the inner edge stays in view through a corner; the outer one leaves it).

S14x hold grace (`hold_grace` frames, 0 = off): one rejected filter frame used to mean a full-lock hold plus
`trust_frames` trusted frames to leave it (most |d wheel| > 30 jumps), and block 164301 lap 3 held full left
on the straight just as the bend came into view (last trusted e_far -0.21): the car turned early and cut
inside. Now, while the last trusted centre's |e_far| < `grace_ef_max` lane widths (the bend not started),
the first `hold_grace` frames of a dropout keep that centre (mode `grace`, tier 2, confidence decaying from
`grace_conf` toward hold_conf), and one trusted frame ends it like a pass. With a larger last |e_far| (inside
the bend) the hold starts at once, as before; past the grace, today's hold.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import yaml

from app.vision.lane_detector import Detection, LaneDetector, polyfit
from app.vision.lane_state import LaneState, describe_poly

TRACK, HOLD, STOP, PASS, GRACE = "track", "hold", "stop", "pass", "grace"


@dataclass(frozen=True)
class EdgeTrackConfig:
    enabled: bool = False
    conf_trust: float = 0.5     # filter confidence of a trusted frame (= PD's conf_full)
    trust_frames: int = 3       # consecutive trusted frames that end a fallback (one bad tier-0 frame at
                                #   the apex flipped the held turn, 192342 f915)
    min_edge_pts: int = 4       # matched scan-row points an edge needs to be remembered
    track_s: float = 2.0        # longest tracking since the last trusted frame
    offset: float = 0.5         # target: lane widths from the edge toward the road
    match_tol: float = 0.15     # component search window around last frame's edge, fraction of w(y)
    min_votes: int = 3          # edge pixels that must land on the component
    min_len: float = 0.6        # a tracked component spans at least this on the ground (lane widths): not a dash
    max_dist: float = 2.0       # nearest edge point at most this far from the camera (lane widths)
    tangent_r: float = 0.3      # neighbourhood radius for the edge tangent (lane widths)
    max_pts: int = 300          # ground points used per frame (subsampled)
    track_conf: float = 0.3     # confidence of a tracked state (PD governor; > conf_stop)
    hold_e: float = 1.5         # held turn: near error, lane widths (PD saturates: full lock)
    hold_s: float = 1.5         # longest hold after the last trusted / tracked frame
    hold_conf: float = 0.2
    keep_offset: bool = False   # S14q: target at the trusted centre's distance from the edge
    offset_min: float = 0.3     # lane widths, clip of that distance
    offset_max: float = 1.5
    prefer_inner: bool = False  # S14q: remember the edge on the inside of the turn
    turn_confirm: int = 1       # S14t: a changed turn side is taken only after this many consecutive
                                #   trusted frames show it (1 = at once, the pre-S14t behaviour)
    hold_grace: int = 0         # S14x: dropout frames that keep the last trusted centre (0 = off)
    grace_ef_max: float = 0.5   # ... only while that centre's |e_far| < this (lane widths at far_row)
    grace_conf: float = 0.45    # confidence of the first grace frame (< conf_trust: PD sees it untrusted)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "EdgeTrackConfig":
        """The `edge_track:` section of a controller file; defaults (off) if absent."""
        data = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("edge_track") or {}
        names = {f.name: f.type for f in fields(cls)}
        unknown = set(data) - set(names)
        if unknown:
            raise ValueError(f"unknown edge_track config keys: {sorted(unknown)}")
        conv = {"bool": bool, "int": int, "float": float}
        return replace(cls(), **{k: conv.get(str(names[k]), float)(v) for k, v in data.items()})


class EdgeTracker:
    def __init__(self, detector: LaneDetector, cfg: EdgeTrackConfig | None = None):
        self.det = detector
        self.dc = detector.cfg
        self.cfg = cfg or EdgeTrackConfig()
        self.reset()

    def reset(self) -> None:
        self.mode = PASS
        self.switched = False
        self.edge: np.ndarray | None = None   # (n, 2) image y, x of the edge last seen
        self.turn = 0.0                        # +1 right / -1 left: where the target last was
        self.t_seen: float | None = None       # last trusted or tracked frame
        self.t_trusted: float | None = None
        self.n_trusted = 0                     # consecutive trusted frames
        self.target: np.ndarray | None = None  # (n, 2) image y, x of the last target (debug)
        self.fwd: np.ndarray | None = None     # ground unit vector: the way along the edge the car drives
        self.offset = self.cfg.offset          # target distance from the edge (lane widths)
        self._new_turn = 0.0                   # S14t: a turn side seen but not yet confirmed
        self._new_turn_n = 0
        self.last_poly: np.ndarray | None = None  # S14x: last trusted centre and its e_far (lane widths)
        self.last_ef = 0.0
        self.n_lost = 0                        # consecutive untrusted frames

    def _set_turn(self, sign: float) -> None:
        """S14t (drive 225805 f514 / f1487): a re-lock after 3 trusted frames read the far leg (centre to
        the right inside a left corner), took turn = right, and the next dropout held full right. A new
        side now has to show on `turn_confirm` consecutive trusted frames; a dropout clears it."""
        if self.turn == 0.0 or sign == self.turn or self.cfg.turn_confirm <= 1:
            self.turn, self._new_turn_n = sign, 0
            return
        self._new_turn_n = self._new_turn_n + 1 if sign == self._new_turn else 1
        self._new_turn = sign
        if self._new_turn_n >= self.cfg.turn_confirm:
            self.turn, self._new_turn_n = sign, 0

    # ---------- public ----------
    def step(self, det: Detection, state: LaneState | None, t: float, width: float) -> LaneState | None:
        """`state`: the filter's output this frame; `width`: the filter's lane width at near_row (px).
        `switched` is set when the mode (pass / track / hold / stop) changed this frame: the error
        jumps there, so the pipeline resets PD's derivative."""
        before = self.mode
        out = self._step(det, state, t, width)
        self.switched = self.mode != before
        return out

    def _step(self, det: Detection, state: LaneState | None, t: float, width: float) -> LaneState | None:
        c = self.cfg
        if not c.enabled or self.det._last_polarity != "dark_on_light" or width <= 0:
            self.mode = PASS
            return state
        self.n_trusted = self.n_trusted + 1 if self._trusted(det, state) else 0
        if self.n_trusted == 0:
            self._new_turn_n = 0                # an unconfirmed new side does not survive a dropout
        self.n_lost = 0 if self.n_trusted else self.n_lost + 1
        if self.n_trusted >= (1 if self.mode in (PASS, GRACE) else c.trust_frames):
            self.t_trusted = self.t_seen = t
            self._remember(det, state, width)
            self.mode = PASS
            return state
        if self.t_trusted is None:              # never trusted yet: nothing to follow
            self.mode = PASS
            return state
        if (self.mode in (PASS, GRACE) and self.n_lost <= c.hold_grace and self.last_poly is not None
                and abs(self.last_ef) < c.grace_ef_max):
            self.mode = GRACE
            k = (self.n_lost - 1) / max(c.hold_grace, 1)
            conf = c.grace_conf + k * (c.hold_conf - c.grace_conf)
            return self._state(t, self.last_poly, width, conf, 2)
        if self.edge is not None and t - self.t_trusted <= c.track_s:
            out = self._track(t, width)
            if out is not None:
                self.t_seen = t
                self.mode = TRACK
                return out
        self.edge = None                        # lost: never pick a line up again from scratch
        if self.turn != 0.0 and t - self.t_seen <= c.hold_s:
            self.mode = HOLD
            return self._const_state(t, self.dc.cam_x + self.turn * c.hold_e * width, width, c.hold_conf, 3)
        self.mode = STOP
        return self._const_state(t, self.dc.cam_x, width, 0.0, 3)

    # ---------- trusted frames ----------
    def _trusted(self, det: Detection, state: LaneState | None) -> bool:
        ds = det.state
        return (state is not None and state.fallback_tier != 3 and state.confidence >= self.cfg.conf_trust
                and ds is not None and (ds.fallback_tier == 0 or (ds.visible[0] and ds.visible[2])))

    def _remember(self, det: Detection, state: LaneState, width: float) -> None:
        c = self.cfg
        left, right = det.line_pts[0], det.line_pts[2]
        pts = left if len(left) >= len(right) else right
        e_far = state.center_x(self.dc.far_row) - self.dc.cam_x
        self.last_poly = np.asarray(state.center_poly, float).copy()
        self.last_ef = e_far / max(width * self._far_scale(), 1.0)
        if c.prefer_inner and abs(e_far) > 0.05 * width:
            inner = right if e_far > 0 else left
            if len(inner) >= c.min_edge_pts:
                pts = inner
        self.edge = self.fwd = None
        self.offset = c.offset
        if len(pts) >= self.cfg.min_edge_pts:
            self.edge = np.asarray(pts, float)
            # travel direction along it: its tangent at the point nearest the car, pointing away
            # from the car (the car drives along the road on a trusted frame)
            cam = self._cam(width)
            X, Z = cam.to_ground(self.edge[:, 1], self.edge[:, 0])
            ok = np.isfinite(X) & np.isfinite(Z) & (Z > 0)
            if ok.sum() >= 2:
                P = np.column_stack([X[ok], Z[ok]])
                i0 = int(np.argmin(np.hypot(P[:, 0], P[:, 1])))
                t0 = self._tangent(P, i0, k_min=2)
                if t0 is not None:
                    self.fwd = t0 if t0[1] >= 0 else -t0
                if c.keep_offset:
                    d = self._centre_dist(cam, state, P[i0])
                    if d is not None:
                        self.offset = float(np.clip(d, c.offset_min, c.offset_max))
        # turn direction: where the trusted centre goes at the far row
        if abs(e_far) > 0.05 * width:
            self._set_turn(float(np.sign(e_far)))
        else:
            self._new_turn_n = 0

    def _centre_dist(self, cam, state: LaneState, p: np.ndarray) -> float | None:
        """Ground distance (lane widths) from point p to the trusted centre line."""
        dc = self.dc
        ys = np.linspace(max(dc.far_row - 40.0, cam.horizon_y + 4.0), dc.proc_h - 1, 40)
        X, Z = cam.to_ground(np.polyval(state.center_poly, ys), ys)
        ok = np.isfinite(X) & np.isfinite(Z) & (Z > 0)
        if ok.sum() < 2:
            return None
        Q = np.column_stack([X[ok], Z[ok]])
        a, b = Q[:-1], Q[1:]
        ab = b - a
        tt = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
        return float(np.min(np.hypot(*(a + tt[:, None] * ab - p).T)))

    def _far_scale(self) -> float:
        dc = self.dc
        return (dc.far_row - dc.vp_y) / max(dc.near_row - dc.vp_y, 1.0)

    # ---------- tracking ----------
    def _cam(self, width: float):
        dc = self.dc
        return self.det.cam0.with_width_model(width / max(dc.near_row - dc.vp_y, 1.0), dc.vp_y)

    def _tangent(self, P: np.ndarray, i: int, k_min: int = 3) -> np.ndarray | None:
        """Unit tangent (unsigned) of the point set P at point i: principal axis of its neighbours
        within `tangent_r`, or of its k_min + 1 nearest points if fewer are that close."""
        d = np.hypot(*(P - P[i]).T)
        sel = d <= self.cfg.tangent_r
        if sel.sum() < k_min + 1:
            sel = np.argsort(d)[:k_min + 1]
        Q = P[sel] - P[sel].mean(axis=0)
        if len(Q) < 2 or not np.any(Q):
            return None
        return np.linalg.svd(Q, full_matrices=False)[2][0]

    def _component(self, a: float) -> int | None:
        """Label of the line component under last frame's edge pixels, None if not found;
        `a`: width slope (px per px below the vanishing row)."""
        c, dc = self.cfg, self.dc
        lab, stats, _cents, y0, _solid = self.det._cc
        h = lab.shape[0]
        votes: dict[int, int] = {}
        for y, x in self.edge:
            r = int(round(y)) - y0
            if r < 0 or r >= h:
                continue
            tol = max(6, int(c.match_tol * a * max(y - dc.vp_y, 1.0)))
            lo, hi = max(0, int(x) - tol), min(lab.shape[1], int(x) + tol + 1)
            if hi <= lo:
                continue
            seg = lab[max(0, r - 2):min(h, r + 3), lo:hi]
            ids = np.unique(seg[seg > 0])
            for i in ids.tolist():
                votes[i] = votes.get(i, 0) + 1
        if not votes:
            return None
        best = max(votes, key=lambda k: (votes[k], stats[k, 4]))
        return best if votes[best] >= c.min_votes else None

    def _track(self, t: float, width: float) -> LaneState | None:
        c, dc = self.cfg, self.dc
        a = width / max(dc.near_row - dc.vp_y, 1.0)
        k = self._component(a)
        if k is None:
            return None
        lab, stats, _cents, y0, _solid = self.det._cc
        bx, by, bw, bh = (int(v) for v in stats[k, :4])
        py, px = np.nonzero(lab[by:by + bh, bx:bx + bw] == k)
        ys, xs = (py + by + y0).astype(float), (px + bx).astype(float)
        cam = self._cam(width)
        keep = ys > cam.horizon_y + 2.0
        ys, xs = ys[keep], xs[keep]
        if len(ys) < c.min_votes:
            return None
        if len(ys) > c.max_pts:
            sel = np.linspace(0, len(ys) - 1, c.max_pts).round().astype(int)
            ys, xs = ys[sel], xs[sel]
        X, Z = cam.to_ground(xs, ys)
        ok = np.isfinite(X) & np.isfinite(Z) & (Z > 0)
        X, Z, ys, xs = X[ok], Z[ok], ys[ok], xs[ok]
        if len(X) < c.min_votes:
            return None
        P = np.column_stack([X, Z])
        if np.hypot(*(P.max(axis=0) - P.min(axis=0))) < c.min_len:
            return None                                    # a dash or a speck, not the edge
        d_car = np.hypot(X, Z)
        if d_car.min() > c.max_dist:
            return None
        # tangent per point from its neighbours, normal toward the car (the road side)
        D = P[:, None, :] - P[None, :, :]
        near = (D ** 2).sum(axis=2) <= c.tangent_r ** 2
        T = np.empty_like(P)
        for i in range(len(P)):
            Q = P[near[i]] - P[near[i]].mean(axis=0)
            if len(Q) < 3:
                T[i] = (np.nan, np.nan)
                continue
            _, _, vt = np.linalg.svd(Q, full_matrices=False)
            T[i] = vt[0]
        good = np.isfinite(T).all(axis=1)
        if good.sum() < c.min_votes:
            return None
        P, T, ys, xs = P[good], T[good], ys[good], xs[good]
        # travel direction: the tangent at the point nearest the car, signed to agree with last
        # frame's (the car turns a few degrees per frame, the two senses are 180 deg apart); only
        # the part of the edge ahead along it is followed (a hairpin's far side folds back)
        i0 = int(np.argmin(np.hypot(P[:, 0], P[:, 1])))
        t0 = T[i0]
        ref = self.fwd if self.fwd is not None else np.array([0.0, 1.0])
        t0 = t0 if float(t0 @ ref) >= 0 else -t0
        self.fwd = t0
        ahead = (P - P[i0]) @ t0 >= 0
        N = np.column_stack([-T[:, 1], T[:, 0]])
        N *= np.sign((N * -P).sum(axis=1))[:, None]        # toward the camera (car) at the origin
        G = P + self.offset * N
        gx, gy = cam.to_image(G[:, 0], G[:, 1])
        okg = ahead & np.isfinite(gx) & np.isfinite(gy) & (gy > cam.horizon_y + 2.0) & (G[:, 1] > 0)
        gx, gy, G = gx[okg], gy[okg], G[okg]
        self.edge = np.column_stack([ys, xs])[:: max(1, len(ys) // 60)]
        if len(gx) == 0:
            return None
        self.target = np.column_stack([gy, gx])
        poly = self._target_poly(gx, gy, G, cam, width)
        e_far = np.polyval(poly, dc.far_row) - dc.cam_x
        if abs(e_far) > 0.05 * width:
            self._set_turn(float(np.sign(e_far)))
        return self._state(t, poly, width, self.cfg.track_conf, 1)

    def _target_poly(self, gx, gy, G, cam, width: float) -> np.ndarray:
        """x(y) through the target points when they run along the image rows' normal direction
        (a function of y over >= 30 px), else a constant x at the pursuit point (the target
        point nearest the mid-row distance): the road turns across the image there."""
        dc = self.dc
        o = np.argsort(gy)
        y_s, x_s = gy[o], gx[o]
        inside = (y_s >= dc.far_row - 40) & (y_s <= dc.proc_h)
        if inside.sum() >= 3 and np.ptp(y_s[inside]) >= 30:
            yy, xx = y_s[inside], x_s[inside]
            deg = 2 if len(yy) >= 6 and np.ptp(yy) >= 60 else 1
            p = polyfit(yy, xx, deg)
            w_y = width * (yy - dc.vp_y) / max(dc.near_row - dc.vp_y, 1.0)
            if np.median(np.abs(np.polyval(p, yy) - xx) / np.maximum(w_y, 1.0)) < 0.15:
                return p
        z_look = float(cam.z_of_row(np.array([dc.mid_row]))[0])
        i = int(np.argmin(np.abs(np.hypot(G[:, 0], G[:, 1]) - z_look)))
        x = float(np.clip(gx[i], dc.cam_x - 1.5 * width, dc.cam_x + 1.5 * width))
        return np.array([x])

    # ---------- states ----------
    def _const_state(self, t: float, x: float, width: float, conf: float, tier: int) -> LaneState:
        return self._state(t, np.array([x]), width, conf, tier)

    def _state(self, t: float, poly: np.ndarray, width: float, conf: float, tier: int) -> LaneState:
        dc = self.dc
        poly = np.concatenate([np.zeros(3 - len(poly)), poly]) if len(poly) < 3 else poly
        a = width / max(dc.near_row - dc.vp_y, 1.0)
        w_at = lambda y: a * (np.asarray(y, float) - dc.vp_y)  # noqa: E731
        lat, head, kap = describe_poly(poly, dc.near_row, dc.mid_row, dc.far_row, dc.cam_x, width, w_at)
        return LaneState(t=t, center_poly=poly, left_poly=None, right_poly=None, lane_width=width,
                         lateral_err=lat, heading_err=head, curvature_ahead=kap,
                         visible=(False, False, False), fallback_tier=tier, confidence=float(conf))
