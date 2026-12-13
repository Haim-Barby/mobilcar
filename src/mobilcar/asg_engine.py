"""v3.0 engine: ASG4_OOP's perception + control (vendor/asg4) behind this project's pipeline interface.

Why: on the same car model ASG4_OOP drives this board's layout (S14o: first lap clean) and its home
board (3 laps in 51 s, 16-17 s laps), while our trapezoid / bird's-eye detector + pure-pursuit
family never finished the corner after the S. Their stack is used unchanged; this file only adapts
it to run.py / run_live / the recorder (the same interface as LanePipeline: crop, step,
render_result, redraw, last, y0) and draws our overlay (Wheel / Speed text, centre and edge lines).

Frames: the full 640x360 picture (no crop, no trapezoid): the detector scans its own bands from
the horizon down. Commands: Wheel / Speed in ASG4 units (car.command_map must be "asg4").
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
from collections import deque
import numpy as np

from .config import Config
from .curve_lane import CurveLane, CurveLaneConfig, CurveResult, _arc, _at_arc
from .udp_video import use_vendor

ROOT = Path(__file__).resolve().parents[2]
_LAST = object()


@dataclass
class AsgCommand:
    wheel: float
    speed: float
    state: str                      # TRACKING (lane trusted), HOLD (edge tracker holds), LOST (stopped)
    e_near: float = 0.0
    e_far: float = 0.0
    plan: object = None             # (our controller's field; the sim tools read it)
    lookahead: object = None
    target_poly: object = None
    target_pts: object = None
    avoid_state: str = "NONE"
    outside: float = 0.0            # outside-line shift in force (lane widths, + = right)
    pd_wheel: float = 50.0          # v4: the wheel before the turn clamp (item 2)


@dataclass
class AsgDetection:
    source: str                     # "tier0".."tier3" (+ "/hold" etc. from the edge tracker)
    found: bool
    state: object = None            # ASG4 LaneState (image space)


@dataclass
class AsgResult:
    frame: np.ndarray
    overlay: np.ndarray
    detection: AsgDetection
    command: AsgCommand
    y0: int = 0
    mode: str = ""
    tier: int = 3
    confidence: float = 0.0
    obstacles: list = field(default_factory=list)
    curve: CurveResult | None = None   # v4 curve lane (None = off)
    vet: str = ""                      # v4 item 3: "", "drop:solid", "replace:solid", "replace:chain", "fill"
    far_x: float | None = None         # v4 item 1: the far point the PD got (image x at its far row)
    lane_points: np.ndarray | None = None  # raw center measurements (y, x, evidence weight)


@dataclass
class AsgCropped:
    frame: np.ndarray
    y0: int = 0


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def build_vendor_pipeline(cfg: Config):
    """The vendored app.pipeline.Pipeline with the config file + this config's overrides."""
    use_vendor()
    from app.control.pd_image import PDImageConfig
    from app.control.selector import SelectorConfig
    from app.pipeline import Pipeline
    from app.vision.edge_track import EdgeTrackConfig
    from app.vision.lane_detector import DetectorConfig

    a = cfg.asg
    path = _resolve(a.config)
    pd = PDImageConfig.from_yaml(path)
    if a.pd:
        pd = replace(pd, **{k: float(v) for k, v in a.pd.items()})
    edge = EdgeTrackConfig.from_yaml(path)
    if a.edge_track:
        edge = replace(edge, **a.edge_track)
    sel = SelectorConfig.from_yaml(path, "pd")
    if a.selector:
        sel = replace(sel, **a.selector)
    det_over = dict(DetectorConfig.overrides(path) or {})
    det_over.update(a.detector or {})
    det = replace(DetectorConfig.from_yaml(), **det_over) if det_over else None
    pipe = Pipeline(det_cfg=det, pd_cfg=pd, controller="pd", sel_cfg=sel, comp_car=a.comp_car, edge_cfg=edge)
    return pipe


def surface_view(frame: np.ndarray, view: str, gains: np.ndarray | None = None) -> np.ndarray:
    """The picture the detector sees (AsgConfig.view): "" as is, "invert" 255 - BGR, "red" the R channel as grey,
    "wb" each channel times `gains` (BoardBalance: the board colour becomes white)."""
    if not view:
        return frame
    if view == "invert":
        return cv2.bitwise_not(frame)
    if view == "red":
        return cv2.merge([frame[..., 2]] * 3)
    if view == "wb":
        if gains is None:
            return frame
        return cv2.convertScaleAbs(frame.astype(np.float32) * gains.astype(np.float32).reshape(1, 1, 3))
    raise ValueError(f"asg.view must be '', 'invert', 'red' or 'wb', not {view!r}")


class BoardBalance:
    """asg.view "wb": white balance on the BOARD. The car starts on the board, so the bright part of the lowest
    quarter of the picture is board. Its median B, G, R over the first `frames` frames gives fixed gains that make
    the board grey (max channel kept): a pink board reads as white paper, black ink stays black, blue ink stays
    saturated blue, and the floor keeps a colour of its own (wood stays warm, so the paper guard still sees it).
    Measured through the car's own camera, so the camera's auto white balance is included."""

    def __init__(self, frames: int = 8, band: float = 0.25, max_gain: float = 3.0):
        self.frames, self.band, self.max_gain = int(frames), float(band), float(max_gain)
        self.reset()

    def reset(self) -> None:
        self._samples: list[np.ndarray] = []
        self.gains: np.ndarray | None = None

    @staticmethod
    def board_colour(frame: np.ndarray, band: float = 0.25) -> np.ndarray:
        low = frame[int((1.0 - band) * frame.shape[0]):].reshape(-1, 3)
        v = low.max(axis=1)
        sel = low[v >= np.percentile(v, 50)]           # paper, not ink or shadow
        return np.median(sel, axis=0).astype(np.float64)

    def update(self, frame: np.ndarray) -> np.ndarray:
        if self.gains is not None:
            return self.gains
        m = np.maximum(self.board_colour(frame, self.band), 1.0)
        self._samples.append(m)
        m = np.median(np.array(self._samples), axis=0)
        g = np.clip(m.max() / m, 1.0, self.max_gain)
        if len(self._samples) >= self.frames:
            self.gains = g
        return g


class OutsideLine:
    """The outside-line shift (AsgConfig.outside_*): a LaneState -> the same state with its centre line moved
    sideways by o lane widths at every row (o > 0 = to the right; image lane width grows linearly below the
    horizon, so the shift is linear in y and the polynomial stays a polynomial)."""

    def __init__(self, cfg, near_row: float, far_row: float, vp_y: float, cam_x: float):
        self.cfg, self.near_row, self.far_row, self.vp_y, self.cam_x = cfg, near_row, far_row, vp_y, cam_x
        self.far_scale = (far_row - vp_y) / max(near_row - vp_y, 1.0)
        self.o = 0.0
        self.extra = 0.0                     # v7.0: extra target shift (lane widths, + = right), set by the pipeline
        self._t: float | None = None

    def reset(self) -> None:
        self.o, self._t, self.extra = 0.0, None, 0.0

    def target(self, s) -> float:
        c = self.cfg
        w_far = max(s.lane_width * self.far_scale, 1.0)
        e_far = (s.center_x(self.far_row) - self.cam_x) / w_far
        a = abs(e_far)
        g = float(np.clip((a - c.outside_ef_lo) / max(c.outside_ef_hi - c.outside_ef_lo, 1e-6), 0.0, 1.0))
        # e_far < 0: the line goes left ahead (a left bend) -> outside = right (+)
        right_max = c.outside_max if c.outside_max_right < 0.0 else c.outside_max_right
        return c.outside_max * g if e_far < 0.0 else -right_max * g

    def apply(self, s, t: float):
        if s is None or (max(self.cfg.outside_max, self.cfg.outside_max_right) <= 0.0
                         and self.extra == 0.0 and self.o == 0.0):
            return s
        tgt = self.target(s) + self.extra
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        step = self.cfg.outside_rate * dt
        self.o += float(np.clip(tgt - self.o, -step, step))
        if self.o == 0.0:
            return s
        # x'(y) = x(y) + o * w(y), w(y) = lane_width * (y - vp) / (near - vp)
        k = self.o * s.lane_width / max(self.near_row - self.vp_y, 1.0)
        poly = np.asarray(s.center_poly, float).copy()
        add = np.zeros_like(poly)
        add[-2:] = (k, -k * self.vp_y)
        return replace(s, center_poly=poly + add, lateral_err=float(s.lateral_err + self.o))


def _step_with_outside(inner, outside: OutsideLine, frame: np.ndarray, t: float):
    """app.pipeline.Pipeline.step (vendored, PD only) with the outside-line shift between the edge tracker
    and the controller; everything else as upstream."""
    import time as _time
    from app.pipeline import StepResult
    t0 = _time.perf_counter()
    det = inner.detector.detect(frame, t, inner.filter.prior(t), inner.filter.width if inner.filter.ready else None)
    t1 = _time.perf_counter()
    fstate = inner.filter.update(det, t)
    state = inner.edge_track.step(det, fstate, t, inner.filter.width)
    if inner.edge_track.switched:
        inner.controller.reset_derivative()
    ctrl_state = outside.apply(state, t)
    t2 = _time.perf_counter()
    sel = inner.selector.step(ctrl_state, None, None, t)
    t4 = _time.perf_counter()
    ms = {"det": (t1 - t0) * 1e3, "filt": (t2 - t1) * 1e3, "bev": 0.0, "ctrl": (t4 - t2) * 1e3,
          "total": (t4 - t0) * 1e3}
    return StepResult(state, det, sel.cmd, ms, None, None, sel.active, sel.trust, None)


class CurveAdapter:
    """v4.0: the curve lane (curve_lane.py) between ASG4's detector and its filter / PD. Items (run 08:20 review):
    3 vet: ASG4's centre is dropped when most of its centre-line points lie on a solid line, and replaced by
      the curve lane's centre when that one is confident (a chain of >= min_dashes dashes) and disagrees by more
      than vet_disagree lane widths at the mid row; with no ASG4 centre a confident chain fills in (fill);
    1 far_override: the PD's mid and far points are read on the curve lane's centre path at the ARC LENGTH of
      those rows ahead of the near row, put back as image x at the PD's own rows (so on a straight or gentle bend
      it reads as before, and a path that turns sideways moves the far point sideways instead of being cut off);
    2 turn_clamp: while the curve lane sees a sharp turn ahead (turn cue), the wheel may not go more than
      clamp_allow % the other way (the right bursts at the left U after the S), unless the car is already
      clamp_e_max lane widths on the inside."""

    def __init__(self, cfg: CurveLaneConfig, inner):
        self.cfg = cfg
        self.inner = inner
        m = inner.selector.history.m if getattr(inner.selector, "history", None) is not None else None
        dc = inner.det_cfg
        if m is None:
            from app.control.latency_comp import PredictModel
            m = PredictModel()
        self.m = m
        self.cl = CurveLane(cfg, vp_y=m.vp_y, f_px=m.f_px(float(dc.proc_w)), cam_h_m=m.cam_height_m,
                            cam_forward_m=m.cam_forward_m, lane_w_m=m.lane_w_m, cam_x=dc.cam_x)
        pc = inner.controller
        self.rows = (float(dc.near_row), float(dc.mid_row), float(pc.far_row))
        self.z = tuple(self.cl.z_of_row(y) for y in self.rows)
        self._g = 0.0                 # v4.2 clamp strength
        self._g_side = 0
        self._g_t: float | None = None
        self._far_prev: float | None = None   # v4.2 smoothed far point (image x)

    def reset(self) -> None:
        self.cl.reset()
        self._g, self._g_side, self._g_t, self._far_prev = 0.0, 0, None, None

    # ---- geometry ----
    def lateral_at_row(self, path: np.ndarray, row: float) -> float | None:
        """Ground X (m) of the path at the forward distance of `row`, on its first stretch that reaches it."""
        z = self.cl.z_of_row(row)
        Z = path[:, 1]
        if len(path) < 2 or z < Z[0] - 0.02:
            return None
        if z <= Z[0]:
            return float(path[0, 0])
        for i in range(len(path) - 1):
            if (Z[i] - z) * (Z[i + 1] - z) <= 0.0 and Z[i + 1] != Z[i]:
                a = (z - Z[i]) / (Z[i + 1] - Z[i])
                return float(path[i, 0] + a * (path[i + 1, 0] - path[i, 0]))
        return None

    def x_px(self, X: float, row: float) -> float:
        """Image x at `row` of a point X metres to the side (the flat-ground scale of that row)."""
        return float(self.cl.cx + X * (row - self.cl.vp) / self.cl.h)

    def arc_point(self, cr: CurveResult, z_from: float, z_to: float) -> np.ndarray | None:
        path = cr.centre
        if len(path) < 2:
            return None
        need = max(z_to - z_from, 0.0)
        gap = max(path[0, 1] - z_from, 0.0)
        s = need - gap
        if s <= 0.0:
            a = need / max(gap, 1e-6)
            return np.array([path[0, 0] * a, z_from + (path[0, 1] - z_from) * a])
        if s <= _arc(path)[-1]:
            return _at_arc(path, s)
        return None

    def state_from_curve(self, cr: CurveResult, t: float, conf: float):
        """A LaneState (image space, ASG4's) from the curve lane's centre path, near part only."""
        from app.vision.lane_state import LaneState, describe_poly
        dc = self.inner.det_cfg
        P = cr.centre
        P = P[P[:, 1] <= self.z[2] + 0.04]
        if len(P) < 2:
            return None
        x, y = self.cl.to_image(P[:, 0], P[:, 1])
        if y.max() < dc.near_row - 5:                 # straight on to the near row
            d = np.array([x[1] - x[0], y[1] - y[0]])
            if abs(d[1]) > 1e-3:
                k = (dc.near_row - y[0]) / d[1]
                x = np.concatenate([[x[0] + k * d[0]], x])
                y = np.concatenate([[float(dc.near_row)], y])
        deg = 2 if len(y) >= 4 and np.ptp(y) > 30 else 1
        poly = np.polyfit(y, x, deg)
        if deg == 1:
            poly = np.concatenate([[0.0], poly])
        f = self.inner.filter
        width = f.width if f.ready and f.width > 0 else self.m.lane_w_m * (dc.near_row - self.cl.vp) / self.cl.h
        a = width / max(dc.near_row - dc.vp_y, 1.0)
        w_at = lambda yy: a * (np.asarray(yy, float) - dc.vp_y)  # noqa: E731
        lat, head, kap = describe_poly(poly, dc.near_row, dc.mid_row, dc.far_row, dc.cam_x, width, w_at)
        return LaneState(t=t, center_poly=poly, left_poly=None, right_poly=None, lane_width=float(width),
                         lateral_err=lat, heading_err=head, curvature_ahead=kap, visible=(False, True, False),
                         fallback_tier=0, confidence=conf)

    # ---- item 3 ----
    def vet(self, det, cr: CurveResult, t: float) -> str:
        c = self.cfg
        chain_ok = (cr.source == "center" and len(cr.chain) >= c.min_dashes
                    and float(cr.chain[0, 1]) <= c.vet_start_z)
        # what can stand in for ASG4's centre, in the cue order: dashes, both edges, one sure edge
        has_cue = cr.source in ("center", "edges", "one_edge") and len(cr.centre) >= 2
        st = det.state
        bad = ""
        if st is not None and c.vet:
            pts = det.line_pts[1] if len(det.line_pts) > 1 else np.empty((0, 2))
            if len(pts) >= 2 and cr.solid_mask is not None:
                yy = np.clip(pts[:, 0].astype(int), 0, cr.solid_mask.shape[0] - 1)
                xx = np.clip(pts[:, 1].astype(int), 0, cr.solid_mask.shape[1] - 1)
                if len(pts) >= 3 and cr.solid_mask[yy, xx].mean() >= 0.6:
                    bad = "solid"
            if not bad and chain_ok:
                X = self.lateral_at_row(cr.centre, self.rows[1])
                if X is not None:
                    x_ours = self.x_px(X, self.rows[1])
                    w_mid = max(st.lane_width * (self.rows[1] - self.inner.det_cfg.vp_y)
                                / max(self.rows[0] - self.inner.det_cfg.vp_y, 1.0), 1.0)
                    if abs(st.center_x(self.rows[1]) - x_ours) / w_mid > c.vet_disagree:
                        bad = "chain"
        if not bad and c.prefer_chain and chain_ok:
            new = self.state_from_curve(cr, t, cr.conf)
            if new is not None:
                det.state = new
                return "chain"
        if bad:
            new = self.state_from_curve(cr, t, cr.conf) if has_cue else None
            det.state = new
            return (f"replace:{bad}>{cr.source}" if new is not None else "drop:") + ("" if new is not None else bad)
        if st is None and c.fill and has_cue:
            det.state = self.state_from_curve(cr, t, cr.conf)
            return f"fill>{cr.source}" if det.state is not None else ""
        return ""

    def relock_needed(self, cr: CurveResult, inner) -> bool:
        c = self.cfg
        if not c.relock or inner.edge_track.mode not in ("hold", "stop"):
            return False
        chain_ok = (cr.source == "center" and len(cr.chain) >= c.min_dashes
                    and float(cr.chain[0, 1]) <= c.vet_start_z)
        return (chain_ok or cr.source == "edges") and len(cr.centre) >= 2

    # ---- item 1 ----
    def far_override(self, state, cr: CurveResult):
        if state is None or not self.cfg.far_override or not cr.confident:
            self._far_prev = None
            return state, None
        zn, zm, zf = self.z
        pf = self.arc_point(cr, zn, zf)
        if pf is None:
            return state, None
        pm = self.arc_point(cr, zn, zm)
        yn, ym, yf = self.rows
        xn = state.center_x(yn)
        xm = self.x_px(pm[0], ym) if pm is not None else state.center_x(ym)
        xf = self.x_px(pf[0], yf)
        a = self.cfg.far_smooth
        if a > 0.0 and self._far_prev is not None:
            xf = a * self._far_prev + (1.0 - a) * xf
        self._far_prev = xf
        poly = np.polyfit([yn, ym, yf], [xn, xm, xf], 2)
        return replace(state, center_poly=poly), xf

    # ---- item 2 ----
    def clamp(self, wheel: float, e_near: float, cr: CurveResult, t: float = 0.0) -> float:
        c = self.cfg
        if c.turn_clamp and c.clamp_ramp:
            return self.clamp_ramp(wheel, e_near, cr, t)
        if not c.turn_clamp or cr.turn == 0:
            return wheel
        if cr.turn < 0 and wheel > 50.0 + c.clamp_allow and e_near < c.clamp_e_max:
            return 50.0 + c.clamp_allow
        if cr.turn > 0 and wheel < 50.0 - c.clamp_allow and e_near > -c.clamp_e_max:
            return 50.0 - c.clamp_allow
        return wheel


    def clamp_ramp(self, wheel: float, e_near: float, cr: CurveResult, t: float) -> float:
        """v4.2: the clamp with a strength g. The target g comes from the cue (1) or the chain's own bend
        (clamp_deg0 .. turn_deg); g rises to its target at once and falls at 1 / clamp_release_s per second, so
        the wheel is let go over ~0.3 s instead of in one step. Near clamp_e_max (car on the inside) g fades
        over clamp_e_max .. + clamp_e_band instead of a hard cut (full strength below clamp_e_max, as before)."""
        c = self.cfg
        side, tg = 0, 0.0
        if cr.turn != 0:
            side, tg = cr.turn, 1.0
        elif abs(cr.path_turn_deg) > c.clamp_deg0:
            side = int(np.sign(cr.path_turn_deg))
            tg = float(np.clip((abs(cr.path_turn_deg) - c.clamp_deg0) / max(c.turn_deg - c.clamp_deg0, 1e-6), 0.0, 1.0))
        dt = 0.0 if self._g_t is None else max(t - self._g_t, 0.0)
        self._g_t = t
        fall = dt / max(c.clamp_release_s, 1e-6)
        if side != 0 and side != self._g_side and self._g > 0.0:
            self._g = max(self._g - fall, 0.0)          # the other side: let the old one go first
            if self._g == 0.0:
                self._g_side = side
                self._g = tg
        else:
            if side != 0:
                self._g_side = side
            self._g = tg if tg >= self._g else max(self._g - fall, tg)
        if self._g <= 0.0 or self._g_side == 0:
            return wheel
        inside = e_near if self._g_side < 0 else -e_near        # + = toward the outside of the turn ... see clamp()
        fade = float(np.clip((c.clamp_e_max + c.clamp_e_band - inside) / max(c.clamp_e_band, 1e-6), 0.0, 1.0))
        g = self._g * fade
        lim = c.clamp_allow + (1.0 - g) * (50.0 - c.clamp_allow)
        if self._g_side < 0:
            return min(wheel, 50.0 + lim)
        return max(wheel, 50.0 - lim)


def _step_v4(inner, outside: OutsideLine, cad: CurveAdapter, frame: np.ndarray, t: float):
    """_step_with_outside plus the curve lane (CurveAdapter): vet before the filter, far point before the PD."""
    import time as _time
    from app.pipeline import StepResult
    t0 = _time.perf_counter()
    det = inner.detector.detect(frame, t, inner.filter.prior(t), inner.filter.width if inner.filter.ready else None)
    zn, _, zf = cad.z
    cr = cad.cl.step(frame, t, zn, zf)
    vet = cad.vet(det, cr, t)
    if cad.relock_needed(cr, inner):
        new = cad.state_from_curve(cr, t, cr.conf)
        if new is not None:
            det.state = new
            inner.filter.reset()                       # lock now (not after max_rejects rejected frames)
            vet = (vet + " " if vet else "") + f"relock>{cr.source}"
    t1 = _time.perf_counter()
    fstate = inner.filter.update(det, t)
    state = inner.edge_track.step(det, fstate, t, inner.filter.width)
    if inner.edge_track.switched:
        inner.controller.reset_derivative()
    ctrl_state = outside.apply(state, t)
    far_x = None
    if inner.edge_track.mode != "hold":
        ctrl_state, far_x = cad.far_override(ctrl_state, cr)
    t2 = _time.perf_counter()
    sel = inner.selector.step(ctrl_state, None, None, t)
    t4 = _time.perf_counter()
    ms = {"det": (t1 - t0) * 1e3, "filt": (t2 - t1) * 1e3, "bev": 0.0, "ctrl": (t4 - t2) * 1e3,
          "total": (t4 - t0) * 1e3, "curve": cr.ms}
    return StepResult(state, det, sel.cmd, ms, None, None, sel.active, sel.trust, None), cr, vet, far_x


class StraightSpeed:
    """AsgConfig.straight_*: Speed straight_speed on a road that reads straight, the PD's speed elsewhere."""

    def __init__(self, cfg, far_scale: float, far_row: float, cam_x: float):
        self.cfg, self.far_scale, self.far_row, self.cam_x = cfg, far_scale, far_row, cam_x
        self.reset()

    def reset(self) -> None:
        self.since: float | None = None      # straight since
        self.v = 0.0                         # straight-mode speed in force (ramped)
        self.brake_until = -1.0
        self.last_t: float | None = None
        self.active = False

    def is_straight(self, s, conf_full: float) -> bool:
        c = self.cfg
        if s is None or s.confidence < conf_full:
            return False
        w_far = max(s.lane_width * self.far_scale, 1.0)
        e_far = (s.center_x(self.far_row) - self.cam_x) / w_far
        # near / mid rows only: the far-row curvature of the image quadratic is noise (sim straights: p50 1.2)
        kap = float(np.max(np.abs(s.curvature_ahead[:2]))) if len(s.curvature_ahead) else 0.0
        return abs(e_far) < c.straight_ef and abs(s.lateral_err) < c.straight_e and kap < c.straight_kappa

    def apply(self, s, t: float, pd_speed: float, conf_full: float) -> float:
        c = self.cfg
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        if c.straight_speed <= 0.0 or pd_speed <= 0.0:
            self.since, self.active = None, False
            return pd_speed
        if t < self.brake_until:
            return 0.0
        if self.is_straight(s, conf_full):
            if self.since is None:
                self.since = t
            if t - self.since >= c.straight_confirm_s:
                if not self.active:
                    self.v = max(pd_speed, 0.0)
                    self.active = True
                self.v = min(c.straight_speed, self.v + c.straight_ramp_per_s * dt)
                return max(pd_speed, self.v)
            return pd_speed
        was, v_was = self.active, self.v
        self.since, self.active, self.v = None, False, 0.0
        if was and c.brake_s > 0.0 and v_was - pd_speed > c.brake_drop:
            self.brake_until = t + c.brake_s
            return 0.0
        return pd_speed


class AsgPipeline:
    """One object = one run (same use as LanePipeline)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.size = (cfg.video.work_width, cfg.video.work_height)
        self.y0 = 0
        self.inner = build_vendor_pipeline(cfg)
        dc, pc = self.inner.det_cfg, self.inner.controller
        self.outside = OutsideLine(cfg.asg, dc.near_row, pc.far_row, dc.vp_y, dc.cam_x)
        self.straight = StraightSpeed(cfg.asg, pc.far_scale, pc.far_row, dc.cam_x)
        if cfg.asg.latency_s > 0.0:
            self.set_latency(cfg.asg.latency_s)
        ccfg = CurveLaneConfig(**cfg.asg.curve) if cfg.asg.curve else CurveLaneConfig()
        self.curve = CurveAdapter(ccfg, self.inner) if ccfg.enabled else None
        self.last: AsgResult | None = None
        self._t0: float | None = None
        self._guard_side = 0                 # spin guard: side of the current lock (+1 right, -1 left, 0 none)
        self._guard_t0 = 0.0
        self._guard_last = 0.0               # v7.0: last frame on the lock's side (lock_guard_gap_s)
        self.guard_active = False
        self._trk: tuple | None = None       # v7.0 HOLD flip guard: (side, wheel, t) of the last tracked turn
        self.flip_active = False
        self._flip_wheel = 50.0
        self._ef_prev: float | None = None
        self._last_road = 0
        self._r_t0: float | None = None      # v7.0 U entry: start / last frame of the current right lock
        self._r_last = 0.0
        self._u_arm_t: float | None = None   # end of the last long right lock
        self._u_left = False                 # a left turn that started inside the window
        self._u_left_last = 0.0
        self.u_active = False
        self._u_start: float | None = None   # v8.0 U turn-in: start of the left episode
        self._u_good_t0: float | None = None # first frame of the current run of exit-looking frames
        self._u_exit_ok = False
        self._u_lockable = False             # the episode began on a clean, tracked turn-in
        self._u_right_n = 0                  # tracked frames in a row that show a clear RIGHT turn
        self._u_seen = False                 # the U itself (e_far <= u_left_ef) was seen in this episode
        self._u_ef_prev: float | None = None # e_far of the previous frame if it was tracked (for the turn-in)
        self._u_prev_gray: np.ndarray | None = None
        self._u_still_t0: float | None = None
        self.u_stalled = False
        self.u_lock = False
        self._u_end_t: float | None = None   # v9.0: end of the last U episode
        self._u_inside = False               # v9.0: car inside the line during the U hold
        self._u_inside_t0 = 0.0
        self._u_inside_ready = True
        self.u_inside = False
        self._u_post_t0: float | None = None # v9.0: start of the right turn after the U
        self._u_post_w = 100.0
        self._u_post_done = False
        self._u_exit_real = False            # v9.0: the U itself was seen in the episode that just ended
        self.u_post = False
        self._xg_side = 0                    # v10.0 cross-line guard: side of the last lock (+1 right, -1 left)
        self._xg_wheel = 50.0
        self._xg_lock_t = -1e9
        self._xg_seen_t = -1e9
        self._xg_t0: float | None = None
        self.x_active = False
        self.x_across = False
        self._last_wheel = 50.0
        self._last_hold = False
        self._g_prev: np.ndarray | None = None   # v11.0 visual gyro: previous top band
        self._g_win: np.ndarray | None = None
        self._u_gyro_t: float | None = None
        self.u_rot = 0.0                     # v11.0: left rotation (deg) since the U hold started
        self._u_cap_t: float | None = None   # v11.0: end of the last U (post cap)
        self.u_capped = False
        self._gdx = 0.0
        self._rot_hist: deque = deque()      # v11.0: (t, right rotation deg) over the last 2.5 s
        self.sharp_side = 0                  # universal sharp rule: +1 right / -1 left lock in force, 0 none
        self._sharp_t0 = 0.0
        self._sharp_straight = 0
        self._sharp_other = 0
        self.sharp_last: tuple | None = None # (turn deg, radius m, start m) of the last frame's bend, for the log
        self.balance = BoardBalance(cfg.asg.wb_frames) if cfg.asg.view == "wb" else None   # surface: pink board

    # ---- delay model ----
    def latency_s(self) -> float | None:
        h = getattr(self.inner.selector, "history", None)
        return None if h is None else h.m.latency_s

    def set_latency(self, latency_s: float) -> None:
        """The delay the command-history compensation replays (e.g. after a fallback to RTSP)."""
        h = getattr(self.inner.selector, "history", None)
        if h is not None:
            h.m = replace(h.m, latency_s=float(latency_s))

    # ---- frames ----
    def resize(self, frame: np.ndarray) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame

    def crop(self, frame: np.ndarray) -> AsgCropped:
        return AsgCropped(self.resize(frame), 0)

    def step(self, frame, t: float, *, render: bool = True) -> AsgResult:
        if isinstance(frame, AsgCropped):
            c = frame
        else:
            c = self.crop(frame.frame if hasattr(frame, "frame") else frame)
        cr, vet, far_x = None, "", None
        a0 = self.cfg.asg
        lazy_skip = (a0.x_lazy and not self._last_hold and abs(self._last_wheel - 50.0) < a0.x_lazy_w
                     and not self.x_active)
        det_frame = surface_view(c.frame, a0.view, self.balance.update(c.frame) if self.balance else None)
        if self.curve is not None and not lazy_skip:
            r, cr, vet, far_x = _step_v4(self.inner, self.outside, self.curve, det_frame, t)
        else:
            r = _step_with_outside(self.inner, self.outside, det_frame, t)
        s = r.state
        mode = self.inner.edge_track.mode if self.inner.edge_track.cfg.enabled else ""
        wheel, speed = float(r.cmd.wheel), float(r.cmd.speed)
        pd_wheel = wheel
        if cr is not None and s is not None and speed > 0.0:
            wheel = self.curve.clamp(wheel, float(r.cmd.e_near), cr, t)
            h = getattr(self.inner.selector, "history", None)
            if wheel != pd_wheel and h is not None and h._q and h._q[-1][0] == t:
                h._q[-1] = (t, wheel, h._q[-1][2])     # the delay model replays what is sent
        a = self.cfg.asg
        tracked = s is not None and int(s.fallback_tier) < 3 and mode != "hold"
        wheel = self.hold_flip(wheel, t, mode, tracked, float(r.cmd.e_far))
        wheel = self.lock_guard(wheel, t, speed > 0.0)
        speed = self.straight.apply(s, t, speed, self.inner.controller.cfg.conf_full)
        if a.start_speed_s > 0.0 and speed > 0.0:
            if self._t0 is None:
                self._t0 = t
            k = min(1.0, max(0.0, (t - self._t0) / a.start_speed_s))
            v_min = self.inner.controller.cfg.v_min
            speed = min(speed, v_min + k * max(speed - v_min, 0.0))
        speed = self.left_cap(speed, float(r.cmd.e_far), t)
        wheel_in = wheel
        self._gdx = self.gyro_dx(c.frame) if (a.u_gyro_deg > 0.0 or a.u_arm_gyro_deg > 0.0 or a.u_start_right_dps > 0.0) else 0.0
        if a.u_arm_gyro_deg > 0.0 or a.u_start_right_dps > 0.0:
            self._rot_hist.append((t, -a.u_gyro_k * self._gdx))     # + = right
            while self._rot_hist and t - self._rot_hist[0][0] > 2.5:
                self._rot_hist.popleft()
        speed = self.u_entry(wheel, speed, float(r.cmd.e_far), t)
        tier_now = int(s.fallback_tier) if s is not None else 3
        wheel, speed = self.u_turn(wheel_in, speed, float(r.cmd.e_far), t,
                                   s is not None and tier_now <= 1 and mode != "hold", c.frame,
                                   e_near=float(r.cmd.e_near))
        wheel = self.x_guard(wheel, t, cr, speed > 0.0)
        wheel, speed = self.sharp_turn(wheel, speed, cr, t, mode == "hold")
        self._last_wheel, self._last_hold = wheel, mode == "hold"
        if s is None or speed <= 0.0:
            state = "LOST"
        elif mode == "hold":
            state = "HOLD"
        else:
            state = "TRACKING"
        tier = int(s.fallback_tier) if s is not None else 3
        src = f"tier{tier}" + (f"/{mode}" if mode and mode != "pass" else "") + ("/guard" if self.guard_active else "")
        src += ("/flip" if self.flip_active else "") + ("/u" if self.u_active else "")
        src += ("/lock" if self.u_lock else "") + ("/in" if self.u_inside else "") + ("/post" if self.u_post else "")
        src += ("/stall" if self.u_stalled else "") + ("/xg" if self.x_active else "")
        src += ("/sharpR" if self.sharp_side > 0 else "/sharpL" if self.sharp_side < 0 else "")
        src += ("/cap" if self.u_capped else "") + (f"/r{self.u_rot:.0f}" if self.u_lock and self.cfg.asg.u_gyro_deg > 0.0 else "")
        cmd = AsgCommand(wheel, speed, state, float(r.cmd.e_near), float(r.cmd.e_far), outside=self.outside.o,
                         pd_wheel=pd_wheel)
        det = AsgDetection(src, s is not None and tier < 3, s)
        res = AsgResult(c.frame, c.frame, det, cmd, 0, mode, tier, float(s.confidence) if s is not None else 0.0,
                        curve=cr, vet=vet, far_x=far_x, lane_points=r.det.center_pts)
        if render:
            res.overlay = self._draw(c.frame, res)
        self.last = res
        return res

    def _set_history(self, t: float, wheel: float | None = None, speed: float | None = None) -> None:
        """The delay model replays what is sent: rewrite this frame's entry."""
        h = getattr(self.inner.selector, "history", None)
        if h is not None and h._q and h._q[-1][0] == t:
            q = h._q[-1]
            h._q[-1] = (t, q[1] if wheel is None else wheel, q[2] if speed is None else speed)

    def hold_flip(self, wheel: float, t: float, mode: str, tracked: bool, e_far: float = 0.0) -> float:
        """v7.0 (asg.hold_flip_s): the turn being tracked = the last tracked frame whose far point is clearly to
        one side (|e_far| >= hold_flip_ef) and whose wheel steers to that same side. A tracked frame whose far
        point jumps more than hold_flip_jump lane widths from the previous one (a folded fit: run 20:58 36.21 s,
        e_far +0.99 -> -2.42 in 33 ms) is ignored. If the last good tracked frame still showed that turn and a
        HOLD within hold_flip_s steers to the OTHER side, the tracked wheel is kept until the HOLD ends. (At the
        S waist the last frames before a legit side change already show the old turn ending, |e_far| < ef.)"""
        a = self.cfg.asg
        if a.hold_flip_s <= 0.0:
            return wheel
        d = wheel - 50.0
        side = 1 if d >= a.hold_flip_min else (-1 if d <= -a.hold_flip_min else 0)
        if mode != "hold":
            self.flip_active = False
            if not tracked:
                return wheel
            jump = self._ef_prev is not None and abs(e_far - self._ef_prev) > a.hold_flip_jump
            self._ef_prev = e_far
            if jump:
                return wheel
            road = (1 if e_far > 0.0 else -1) if abs(e_far) >= a.hold_flip_ef else 0
            self._last_road = road
            if road and side == road:
                self._trk = (side, wheel, t)
            elif road and self._trk is not None and self._trk[0] != road:
                self._trk = None
            return wheel
        self._ef_prev = None
        if not self.flip_active and self._trk is not None and side and side != self._trk[0] \
                and self._last_road == self._trk[0] and t - self._trk[2] <= a.hold_flip_s:
            self.flip_active, self._flip_wheel = True, self._trk[1]
            if a.hold_flip_lock:                   # the HOLD's own design is full lock: keep the side, not the partial wheel
                self._flip_wheel = 100.0 if self._trk[0] > 0 else 0.0
        if not self.flip_active:
            return wheel
        self._set_history(t, wheel=self._flip_wheel)
        return self._flip_wheel

    def u_entry(self, wheel: float, speed: float, e_far: float, t: float) -> float:
        """v7.0 (asg.u_after_right_s): after a long right lock, slow down (u_speed) and, until the left turn
        starts, aim u_offset lane widths right of the line (self.outside.extra, used from the next frame)."""
        a = self.cfg.asg
        if a.u_after_right_s <= 0.0:
            return speed
        if speed <= 0.0:
            self._r_t0, self._u_arm_t, self._u_left, self.u_active = None, None, False, False
            self.outside.extra = 0.0
            self._u_end_t = None
            return speed
        if a.u_arm_sent and self._u_left:
            self._r_t0 = None                              # v9.0: the PD under the U hold is not a hump
        elif wheel >= a.u_right_lock:
            if self._r_t0 is None:
                self._r_t0 = t
            self._r_last = t
        else:
            cool = a.u_rearm_s > 0.0 and self._u_end_t is not None and t - self._u_end_t < a.u_rearm_s
            turned = a.u_arm_gyro_deg <= 0.0 or self._right_rot(t) >= a.u_arm_gyro_deg
            if self._r_t0 is not None and self._r_last - self._r_t0 >= a.u_right_min_s and not cool and turned:
                self._u_arm_t = self._r_last
            self._r_t0 = None
        window = self._u_arm_t is not None and t - self._u_arm_t <= a.u_after_right_s
        still_right = (a.u_start_right_dps > 0.0 and not self._u_left
                       and self._right_rate(t) > a.u_start_right_dps)
        if e_far <= a.u_left_ef and (window or self._u_left) and not still_right:
            self._u_left, self._u_left_last = True, t
        elif self._u_left and t - self._u_left_last > a.u_left_hold_s and self._u_may_end(t):
            self._u_left, self._u_arm_t, window = False, None, False
            self._u_start, self._u_good_t0, self._u_exit_ok = None, None, False
            self._u_end_t, self._u_post_t0 = t, None
            self._u_post_done = not self._u_exit_real              # only after a U that was really seen
            self._u_inside, self._u_inside_ready = False, True
        self.u_active = window or self._u_left
        pre = window and not self._u_left and e_far > a.u_offset_ef
        if self.outside.extra != 0.0 and not pre:
            self.outside.o = 0.0                           # the left turn shows: let the shift go at once
        self.outside.extra = a.u_offset if pre else 0.0
        if self.u_active and a.u_speed > 0.0 and speed > a.u_speed:
            speed = float(a.u_speed)
            self._set_history(t, speed=speed)
        return speed

    def _right_rot(self, t: float) -> float:
        """v11.0: right rotation (deg, gyro) over the last 2.5 s - the hump turns ~115-165, a corner <= ~100."""
        return float(sum(r for _, r in self._rot_hist))

    def _right_rate(self, t: float, span: float = 0.2) -> float:
        """v11.0: right turn rate (deg/s, gyro) over the last `span` s."""
        r = sum(v for tt, v in self._rot_hist if t - tt < span)
        return float(r / span)

    def gyro_dx(self, frame: np.ndarray | None) -> float:
        """v11.0: horizontal shift (px at 320 wide) of the picture's top band (walls, above the board) since the
        previous frame; + = the car turns left. Phase correlation, ~0.5 ms."""
        if frame is None:
            return 0.0
        g = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        top = g[10:80].astype(np.float32)
        if self._g_win is None:
            self._g_win = cv2.createHanningWindow(top.shape[::-1], cv2.CV_32F)
        prev, self._g_prev = self._g_prev, top
        if prev is None:
            return 0.0
        (dx, _), _ = cv2.phaseCorrelate(prev, top, self._g_win)
        return float(np.clip(dx, -20.0, 20.0))

    def _u_may_end(self, t: float) -> bool:
        a = self.cfg.asg
        if not a.u_turn_in or self._u_start is None:
            return True
        return self._u_exit_ok or t - self._u_start > a.u_lock_max_s

    def u_turn(self, wheel: float, speed: float, e_far: float, t: float, tracked: bool,
               frame: np.ndarray | None = None, e_near: float | None = None) -> tuple[float, float]:
        """v8.0 (demo13), on top of u_entry (needs u_after_right_s > 0):
        u_turn_in: in the window after the hump's right lock, the left U starts as soon as the far point is
          at most u_early_ef and falling over two tracked frames in a row (not when it reads a sharp left, ~0.1-0.15 s and one wrong-way frame later), and
          from then the wheel is held at u_lock_wheel (full left) until, after the U itself was seen
          (e_far <= u_left_ef), the line is tracked (tier 0/1, no HOLD) with e_far > u_left_ef for u_exit_s, or u_lock_max_s has passed. Why: run 22:45 the car reached the
          U's bottom on the outer line 4/4 (late turn-in; one frame of 87-100 % RIGHT at turn-in 3/4; at the
          exit a false relock let the wheel go to 54-76 %).
        u_right_speed: speed cap while the wheel is at a right lock (the hump) - the turn-in lateness is
          speed x camera delay, so slow before the U, not only in it.
        u_stall_motion: while a u cap is in force, a camera picture that has not changed (mean |diff| of an
          80x45 grey picture < u_stall_motion) for u_stall_s means the car stalled -> speed u_stall_speed until
          the caps end (run 22:45 lap 1: stalled at byte 147).
        v9.0 (demo14), after run 23:03 (the held full left cut the U inside 4/4: e_near +1.5..+2.4 under the hold):
        u_inside_en: in the hold, a tracked frame with e_near >= u_inside_en (line well right of the car = inside)
          lets go: the wheel is the PD's, but at most u_inside_wheel (straight, never out to the right), until a
          tracked e_near <= u_inside_back or u_inside_max_s; then the hold comes back. HOLD frames keep the state.
        u_post_min_s: lap 4 after the U the right turn that follows (0.57 s) was ended by a false left reading and
          a HOLD at full left took the car over the board's edge. For u_post_window_s after a U ends, once the
          wheel goes to a right lock, a left wheel (< 50) is replaced by the strongest right wheel of that turn until
          it has lasted u_post_min_s. Only after a U that was really seen (e_far <= u_left_ef). While the car is inside,
          a far point to the right does not count toward the u_abort_ef let-go."""
        a = self.cfg.asg
        self.u_lock = False
        self.u_inside = False
        self.u_post = False
        if a.u_after_right_s <= 0.0:
            return wheel, speed
        if speed <= 0.0:
            self._u_start, self._u_good_t0, self._u_exit_ok, self._u_ef_prev = None, None, False, None
            self._u_still_t0, self.u_stalled, self._u_prev_gray = None, False, None
            self._u_end_t, self._u_post_t0, self._u_inside = None, None, False
            return wheel, speed
        window = self._u_arm_t is not None and t - self._u_arm_t <= a.u_after_right_s
        right_lock = wheel >= a.u_right_lock
        if a.u_turn_in:
            falling = tracked and self._u_ef_prev is not None and e_far < self._u_ef_prev
            self._u_ef_prev = e_far if tracked else None
            still_right = a.u_start_right_dps > 0.0 and self._right_rate(t) > a.u_start_right_dps
            if window and not self._u_left and not right_lock and falling and e_far <= a.u_early_ef and not still_right:
                self._u_left, self._u_left_last = True, t
                self.u_active, self.outside.extra = True, 0.0
            gdx = self._gdx
            if self._u_left:
                if self._u_start is None:
                    self._u_start, self._u_good_t0, self._u_exit_ok, self._u_seen = t, None, False, False
                    self._u_lockable, self._u_right_n, self._u_exit_real = falling, 0, False
                    self.u_rot, self._u_gyro_t = 0.0, None
                elif a.u_gyro_deg > 0.0:
                    self.u_rot += a.u_gyro_k * gdx
                inside = a.u_inside_en > 0.0 and self._u_inside   # inside: a far point to the right is expected
                early = a.u_gyro_deg <= 0.0 or self.u_rot < a.u_gyro_abort_deg
                self._u_right_n = self._u_right_n + 1 if (tracked and e_far >= a.u_abort_ef and not inside and early) else 0
                if self._u_right_n >= 2:
                    self._u_exit_ok = True                     # the road clearly goes right: wrong guess, let go
                if e_far <= a.u_left_ef:
                    self._u_seen = self._u_exit_real = True
                if a.u_gyro_deg > 0.0:
                    if self.u_rot >= a.u_gyro_deg and not self._u_exit_ok:
                        self._u_exit_ok, self._u_gyro_t = True, t   # turned the U's angle: let go (line not seen here)
                elif self._u_seen and tracked and e_far > a.u_left_ef:
                    if self._u_good_t0 is None:
                        self._u_good_t0 = t
                    if t - self._u_good_t0 >= a.u_exit_s:
                        self._u_exit_ok = True
                else:
                    self._u_good_t0 = None
                if self._u_lockable and not self._u_exit_ok and t - self._u_start <= a.u_lock_max_s:
                    if a.u_inside_en > 0.0:
                        if tracked and e_near is not None:
                            if e_near <= a.u_inside_back:
                                self._u_inside, self._u_inside_ready = False, True
                            elif e_near >= a.u_inside_en and self._u_inside_ready and not self._u_inside:
                                self._u_inside, self._u_inside_t0 = True, t
                        if self._u_inside and t - self._u_inside_t0 > a.u_inside_max_s:
                            self._u_inside, self._u_inside_ready = False, False
                    if self._u_inside:
                        if wheel > a.u_inside_wheel:
                            wheel = float(a.u_inside_wheel)
                            self._set_history(t, wheel=wheel)
                        self.u_inside = True
                    else:
                        if wheel > a.u_lock_wheel:
                            wheel = float(a.u_lock_wheel)
                            self._set_history(t, wheel=wheel)
                        self.u_lock = True
                elif (a.u_gyro_deg > 0.0 and self._u_exit_ok and self._u_gyro_t is not None and not tracked
                      and t - self._u_gyro_t <= 0.8 and wheel < 50.0):
                    wheel = 50.0                               # released and still blind: straight, not the HOLD's left
                    self._set_history(t, wheel=wheel)
        if a.u_post_min_s > 0.0 and not self._u_left and self._u_end_t is not None and not self._u_post_done:
            if self._u_post_t0 is None:
                if t - self._u_end_t > a.u_post_window_s:
                    self._u_post_done = True
                elif wheel >= a.u_right_lock:
                    self._u_post_t0, self._u_post_w = t, wheel
            if self._u_post_t0 is not None:
                if t - self._u_post_t0 > a.u_post_min_s:
                    self._u_post_done = True
                elif wheel >= 50.0:
                    self._u_post_w = max(self._u_post_w, wheel)
                else:
                    wheel = float(self._u_post_w)
                    self._set_history(t, wheel=wheel)
                    self.u_post = True
        self.u_capped = False
        if a.u_post_cap > 0.0:
            if self._u_left:
                self._u_cap_t = None
            elif self._u_end_t is not None and self._u_cap_t != self._u_end_t and t - self._u_end_t < 0.05:
                self._u_cap_t = self._u_end_t
            if self._u_cap_t is not None and not self._u_left and t - self._u_cap_t <= a.u_post_cap_s:
                w2 = float(np.clip(wheel, 50.0 - a.u_post_cap, 50.0 + a.u_post_cap))
                if w2 != wheel:
                    wheel = w2
                    self._set_history(t, wheel=wheel)
                    self.u_capped = True
        if self._u_left and a.u_speed > 0.0 and speed > a.u_speed:      # the U started on this frame
            speed = float(a.u_speed)
            self._set_history(t, speed=speed)
        capped = self.u_active
        if a.u_right_speed > 0.0 and right_lock and not self._u_left:
            capped = True
            if speed > a.u_right_speed:
                speed = float(a.u_right_speed)
                self._set_history(t, speed=speed)
        if a.u_stall_motion > 0.0 and frame is not None:
            g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 45),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
            motion = None if self._u_prev_gray is None else float(np.mean(np.abs(g - self._u_prev_gray)))
            self._u_prev_gray = g
            if not capped:
                self._u_still_t0, self.u_stalled = None, False
            elif motion is not None and motion < a.u_stall_motion:
                if self._u_still_t0 is None:
                    self._u_still_t0 = t
                if t - self._u_still_t0 >= a.u_stall_s:
                    self.u_stalled = True
            else:
                self._u_still_t0 = None
            if self.u_stalled and speed < a.u_stall_speed:
                speed = float(a.u_stall_speed)
                self._set_history(t, speed=speed)
        return wheel, speed

    def chain_dir_deg(self, cr) -> float | None:
        """Angle of the dash chain (first to last dash, on the ground) from straight ahead, 0..90 deg; None = no
        usable chain (fewer than x_min_dashes, or it starts farther than x_start_z)."""
        a = self.cfg.asg
        if cr is None or len(cr.chain) < a.x_min_dashes or float(cr.chain[0, 1]) > a.x_start_z:
            return None
        d = cr.chain[-1] - cr.chain[0]
        return float(np.degrees(np.arctan2(abs(d[0]), abs(d[1]) + 1e-9)))

    def x_guard(self, wheel: float, t: float, cr, moving: bool = True) -> float:
        """v10.0 (asg.x_guard_s, demo15): the cross-line guard. A line seen ACROSS the picture (the dash chain
        at least x_side_deg from straight ahead) means the car is in the middle of a sharp turn, pointing at the
        side of the road. Such a line can be followed either way; the way to go is the way the car is already
        turning. So if the wheel was at a lock on one side within x_guard_s and the line was across within
        x_seen_s, a wheel to the OTHER side is replaced by that lock (run 23:03 lap 4, the right turn after the U:
        a chain read the wrong way -> full left -> off the board). The guard ends at once when the chain points
        ahead again (<= x_ahead_deg: the turn is over, normal steering), and after x_max_s. It never steers
        more than the lock it keeps, and does nothing to a wheel on the turn's side.
        x_after_u_s > 0: only within that long after a U episode in which the U was seen ended. Anywhere else a
        line across also shows at every legit change of side (the S waist, the U turn-in: replay 23:03), so the
        guard alone cannot tell them apart."""
        a = self.cfg.asg
        self.x_active = False
        if a.x_guard_s <= 0.0:
            return wheel
        if not moving:
            self._xg_side, self._xg_t0, self._xg_seen_t = 0, None, -1e9
            return wheel
        ang = self.chain_dir_deg(cr)
        self.x_across = ang is not None and ang >= a.x_side_deg
        ahead = ang is not None and ang <= a.x_ahead_deg
        if self.x_across:
            self._xg_seen_t = t
        if ahead:
            self._xg_seen_t, self._xg_t0 = -1e9, None
        on = self._xg_side != 0 and t - self._xg_lock_t <= a.x_guard_s and t - self._xg_seen_t <= a.x_seen_s
        if a.x_after_u_s > 0.0:      # only the turn right after a U that was seen (not the S waist / U turn-in)
            on = on and not self._u_left and self._u_exit_real and self._u_end_t is not None \
                and t - self._u_end_t <= a.x_after_u_s
        if on:
            if self._xg_t0 is None:
                self._xg_t0 = t
            if t - self._xg_t0 > a.x_max_s:
                on = False
        else:
            self._xg_t0 = None
        if on and (wheel - 50.0) * self._xg_side < 0.0:
            wheel = self._xg_wheel
            self._set_history(t, wheel=wheel)
            self.x_active = True
        d = wheel - 50.0
        if abs(d) >= a.x_lock:
            side = 1 if d > 0 else -1
            if side != self._xg_side:
                self._xg_side, self._xg_wheel, self._xg_t0 = side, wheel, None
            elif abs(d) >= abs(self._xg_wheel - 50.0):
                self._xg_wheel = wheel
            self._xg_lock_t = t
        return wheel

    @staticmethod
    def bend_ahead(cr, view: float = 0.30, max_res: float = 0.01):
        """(turn deg, + = right; radius m; nearest point's distance m; path length m) of the curve lane's centre path
        on the ground (dash chain or edge midpoints), or None. Radius = least-squares circle through the points within
        `view` m of arc (a straight run before the bend keeps it large until the bend fills the view, which times the
        turn-in); turn = heading of the last 2 points vs the first 2. None if the circle misses a point by > max_res."""
        if cr is None or cr.source not in ("center", "edges") or len(cr.centre) < 4:
            return None
        P = np.asarray(cr.centre, float)
        arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        P = P[arc <= view]
        if len(P) < 4:
            return None
        h0 = np.arctan2(*(P[1] - P[0]))                  # heading from +Z, + = toward +X (right)
        h1 = np.arctan2(*(P[-1] - P[-2]))
        turn = float(np.degrees((h1 - h0 + np.pi) % (2 * np.pi) - np.pi))
        length = float(arc[len(P) - 1])
        if abs(turn) < 5.0:                              # straight (a circle fit through a line is ill-posed)
            return turn, float("inf"), float(P[0, 1]), length
        x, z = P[:, 0], P[:, 1]
        A = np.c_[2 * x, 2 * z, np.ones(len(x))]
        (cx, cz, c), *_ = np.linalg.lstsq(A, x * x + z * z, rcond=None)
        radius = float(np.sqrt(max(c + cx * cx + cz * cz, 0.0)))
        if np.abs(np.hypot(x - cx, z - cz) - radius).max() > max_res:
            return None
        if np.sign(cx - x[0]) != np.sign(turn):          # the circle's centre must lie on the side the path turns to
            radius = float("inf")
        return turn, radius, float(z[0]), length

    def sharp_turn(self, wheel: float, speed: float, cr, t: float, hold: bool) -> tuple[float, float]:
        """Universal sharp rule (AsgConfig.sharp_*): full lock into a bend tighter than the car's lock radius."""
        a = self.cfg.asg
        if a.sharp_k <= 0.0:
            return wheel, speed
        if speed <= 0.0:
            self.sharp_side = 0
            return wheel, speed
        b = None if hold else self.bend_ahead(cr, a.sharp_view)
        self.sharp_last = b
        side = 0
        if b is not None and abs(b[0]) >= a.sharp_min_deg:
            r_lock = a.sharp_r_right if b[0] > 0 else a.sharp_r_left
            if b[1] <= a.sharp_k * r_lock:
                side = 1 if b[0] > 0 else -1
                speed = min(speed, a.sharp_speed)             # a sharp bend in view: slow down already
        if not a.sharp_lock:
            return wheel, speed
        if self.sharp_side == 0:
            if side != 0 and b[2] <= a.sharp_lead:
                self.sharp_side, self._sharp_t0, self._sharp_straight, self._sharp_other = side, t, 0, 0
        else:
            straight = (b is not None and abs(b[0]) < a.sharp_release_deg and b[3] >= a.sharp_release_len)
            self._sharp_straight = self._sharp_straight + 1 if straight else 0
            other = side == -self.sharp_side and b[2] <= a.sharp_lead
            self._sharp_other = self._sharp_other + 1 if other else 0
            if self._sharp_other >= 2:
                self.sharp_side, self._sharp_t0, self._sharp_other = -self.sharp_side, t, 0
            elif self._sharp_straight >= a.sharp_release_n or t - self._sharp_t0 > a.sharp_max_s:
                self.sharp_side = 0
        if self.sharp_side != 0:
            wheel = 100.0 if self.sharp_side > 0 else 0.0
            speed = min(speed, a.sharp_speed)
            self._set_history(t, wheel=wheel, speed=speed)    # the delay model replays what is sent
        return wheel, speed

    def lock_guard(self, wheel: float, t: float, moving: bool = True) -> float:
        """v6.1 (asg.lock_guard_s): ease a one-sided lock that has lasted longer than any real turn (spin).
        v7.0: dips of at most lock_guard_gap_s under the threshold keep the count going."""
        a = self.cfg.asg
        if a.lock_guard_s <= 0.0:
            return wheel
        d = wheel - 50.0
        side = 1 if d >= a.lock_guard_release else (-1 if d <= -a.lock_guard_release else 0)
        if side == 0 and moving and self._guard_side and a.lock_guard_gap_s > 0.0 \
                and t - self._guard_last <= a.lock_guard_gap_s:
            return wheel                                   # a short dip: the lock's count goes on
        if side == 0 or side != self._guard_side or not moving:
            self._guard_side, self._guard_t0, self._guard_last, self.guard_active = side, t, t, False
            return wheel
        self._guard_last = t
        if t - self._guard_t0 <= a.lock_guard_s:
            return wheel
        self.guard_active = True
        eased = 50.0 + side * min(abs(d), a.lock_guard_wheel)
        h = getattr(self.inner.selector, "history", None)
        if h is not None and h._q and h._q[-1][0] == t:
            h._q[-1] = (t, eased, h._q[-1][2])     # the delay model replays what is sent
        return eased

    def left_cap(self, speed: float, e_far: float, t: float) -> float:
        """v5.0 (asg.left_cap_speed): speed <= the cap while e_far <= asg.left_cap_ef (far point into a left
        turn) and the car moves; the delay model's last entry (this frame's command) gets the capped speed."""
        a = self.cfg.asg
        if a.left_cap_speed <= 0.0 or speed <= 0.0 or e_far > a.left_cap_ef or speed <= a.left_cap_speed:
            return speed
        h = getattr(self.inner.selector, "history", None)
        if h is not None and h._q and h._q[-1][0] == t:
            h._q[-1] = (t, h._q[-1][1], float(a.left_cap_speed))
        return float(a.left_cap_speed)

    def render_result(self, result: AsgResult) -> np.ndarray:
        result.overlay = self._draw(result.frame, result)
        return result.overlay

    def redraw(self, frame, result=_LAST) -> np.ndarray:
        """Overlay of a result (default: the LAST one) on an unprocessed frame; None = plain frame."""
        img = frame.frame if hasattr(frame, "frame") else self.resize(frame)
        if result is _LAST:
            result = self.last
        if result is None:
            return img.copy()
        return self._draw(img, result)

    # ---- overlay ----
    def _draw(self, img: np.ndarray, res: AsgResult) -> np.ndarray:
        out = img.copy()
        s = res.detection.state
        det_cfg = self.inner.det_cfg
        h, w = out.shape[:2]
        top = int(max(det_cfg.vp_y + 8, 0))
        if s is not None:
            ys = np.arange(top, h, 4, dtype=float)
            for poly, col, th in ((s.left_poly, (255, 0, 255), 2), (s.right_poly, (255, 0, 255), 2),
                                  (s.center_poly, (0, 255, 255), 3)):
                if poly is None:
                    continue
                xs = np.polyval(poly, ys)
                ok = (xs > -w) & (xs < 2 * w)
                if ok.sum() >= 2:
                    pts = np.column_stack([xs[ok], ys[ok]]).astype(np.int32)
                    cv2.polylines(out, [pts], False, col, th, cv2.LINE_AA)
            for row, col in ((det_cfg.near_row, (0, 0, 255)), (self.inner.controller.far_row, (255, 128, 0))):
                x = int(np.clip(s.center_x(row), -1000, 2000))
                cv2.circle(out, (x, int(row)), 6, col, -1, cv2.LINE_AA)
        if res.curve is not None:
            self._draw_curve(out, res)
        cv2.line(out, (w // 2, h - 30), (w // 2, h), (255, 255, 255), 1)
        c = res.command
        cv2.putText(out, f"Wheel: {c.wheel:.0f}%", (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, f"Wheel: {c.wheel:.0f}%", (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 255, 60), 2, cv2.LINE_AA)
        cv2.putText(out, f"Speed: {c.speed:.0f}%", (w - 200, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, f"Speed: {c.speed:.0f}%", (w - 200, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 255, 60), 2, cv2.LINE_AA)
        txt = (f"asg4 {res.detection.source} conf {res.confidence:.2f} e {c.e_near:+.2f} far {c.e_far:+.2f} "
               f"out {c.outside:+.2f} {c.state}")
        cv2.putText(out, txt, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        # wheel bar: 0 = full left .. 100 = full right
        bx, by, bw = 20, 20, 200
        cv2.rectangle(out, (bx, by), (bx + bw, by + 10), (255, 255, 255), 1)
        cx = int(bx + bw * np.clip(c.wheel, 0, 100) / 100.0)
        cv2.rectangle(out, (min(cx, bx + bw // 2), by), (max(cx, bx + bw // 2), by + 10), (60, 255, 60), -1)
        return out


    def _draw_curve(self, out: np.ndarray, res: AsgResult) -> None:
        """v4 curve lane: dashes green, solid-line pieces dark green, solid lines by side (left red, right blue,
        unknown orange), the centre path and chain yellow, the PD's far point from it (item 1) as a cyan ring,
        the turn cue (item 2) as an arrow, the vet (item 3) and the clamp as text."""
        cr, cl = res.curve, self.curve.cl
        h, w = out.shape[:2]
        if cr.ink is not None:
            tint = out[cr.ink == 1]
            out[cr.ink == 1] = (0.4 * tint + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
        for sd in cr.solids:
            col = {-1: (0, 0, 255), 1: (255, 80, 0), 0: (0, 150, 255)}[sd.side]
            x, y = cl.to_image(sd.pts[:, 0], sd.pts[:, 1])
            cv2.polylines(out, [np.column_stack([x, y]).astype(np.int32)], False, col, 2, cv2.LINE_AA)
        if len(cr.centre) >= 2:
            x, y = cl.to_image(cr.centre[:, 0], cr.centre[:, 1])
            ok = (x > -w) & (x < 2 * w)
            col, th = {"center": ((0, 230, 230), 3), "edges": ((0, 160, 255), 2),
                       "one_edge": ((255, 255, 255), 2)}.get(cr.source, ((0, 230, 230), 2))
            cv2.polylines(out, [np.column_stack([x[ok], y[ok]]).astype(np.int32)], False, col, th, cv2.LINE_AA)
        for X, Z in cr.chain:
            x, y = cl.to_image(X, Z)
            cv2.circle(out, (int(x), int(y)), 4, (0, 230, 230), -1, cv2.LINE_AA)
        if res.far_x is not None:
            fy = int(self.inner.controller.far_row)
            cv2.circle(out, (int(np.clip(res.far_x, -20, w + 20)), fy), 9, (255, 255, 0), 2, cv2.LINE_AA)
        if cr.turn:
            cx0, cy0 = w // 2, 110
            tip = (cx0 + 60 * cr.turn, cy0)
            cv2.arrowedLine(out, (cx0 - 20 * cr.turn, cy0), tip, (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.4)
            cv2.arrowedLine(out, (cx0 - 20 * cr.turn, cy0), tip, (0, 200, 255), 3, cv2.LINE_AA, tipLength=0.4)
        c = res.command
        cue = {"center": "DASHES", "edges": "EDGES", "one_edge": "ONE EDGE", "none": "NONE"}.get(cr.source, cr.source)
        cv2.putText(out, f"cue: {cue}", (6, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, f"cue: {cue}", (6, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 230), 2, cv2.LINE_AA)
        txt = (f"v4.1 {cr.source} chain {len(cr.chain)} e_far {'-' if cr.e_far is None else f'{cr.e_far:+.2f}'} "
               f"turn {'L' if cr.turn < 0 else 'R' if cr.turn > 0 else '-'}{abs(cr.turn_deg):.0f} {res.vet}")
        if abs(c.pd_wheel - c.wheel) > 0.5:
            txt += f" clamp {c.pd_wheel:.0f}->{c.wheel:.0f}"
        cv2.putText(out, txt, (6, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (6, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)


def make_pipeline(cfg: Config):
    """The run's pipeline: the ASG4 engine when cfg.asg.enabled, else ours (LanePipeline)."""
    if cfg.asg.enabled:
        if cfg.car.command_map != "asg4":
            raise ValueError("asg.enabled needs car.command_map \"asg4\" (its Wheel / Speed are ASG4 units)")
        return AsgPipeline(cfg)
    from .pipeline import LanePipeline
    return LanePipeline(cfg)
