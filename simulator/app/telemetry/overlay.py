"""Overlay drawing (stage 3a): yellow road-centre line + Wheel % / Speed % HUD.

Drawn on the frame at its own resolution; LaneState polynomials are in proc px
(DetectorConfig.proc_w x proc_h) and are scaled up here. Edge lines are drawn
thin and grey so the required yellow centre line stays the main mark.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.vision.lane_state import LaneState

YELLOW = (0, 255, 255)   # BGR
GREY = (170, 170, 170)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GREEN = (80, 220, 80)
BLUE = (255, 160, 60)
ORANGE = (0, 165, 255)
TIER_NAMES = ("centre", "edges", "one row", "held")


def _poly_points(poly, y_top: float, y_bot: float, sx: float, sy: float, n: int = 24) -> np.ndarray:
    ys = np.linspace(y_top, y_bot, n)
    xs = np.polyval(poly, ys)
    return np.column_stack([xs * sx, ys * sy]).round().astype(np.int32)


def _draw_points(out, line_pts, center_pts, sx, sy, r):
    """Detector evidence: matched edge runs (left green, right blue), centre-line runs (yellow
    rings) and the centre points the fit used (white dots; built from edges = small grey)."""
    for pts, col in ((line_pts[0], GREEN), (line_pts[2], BLUE)):
        for y, x in pts:
            cv2.circle(out, (round(x * sx), round(y * sy)), r, col, -1, cv2.LINE_AA)
    for y, x in line_pts[1]:
        cv2.circle(out, (round(x * sx), round(y * sy)), r + 1, YELLOW, 1, cv2.LINE_AA)
    for y, x, wt in center_pts:
        cv2.circle(out, (round(x * sx), round(y * sy)), max(1, r - 1), WHITE if wt >= 0.8 else GREY, -1, cv2.LINE_AA)


def _info_panel(out, info: dict, scale: float, pad: int) -> None:
    """Top-right panel: active controller + trust bar, BEV sanity, telemetry lines."""
    h, w = out.shape[:2]
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, max(1, round(1.5 * scale))
    lines = info.get("lines", [])
    line_h = round(24 * scale)
    box_w, box_h = round(300 * scale), round(70 * scale) + line_h * len(lines)
    x0 = w - pad - box_w
    roi = out[pad:pad + box_h, x0:x0 + box_w]
    roi[:] = (roi * 0.35).astype(out.dtype)
    tx, y = x0 + pad, pad + round(24 * scale)
    active = info.get("active")
    if active is not None:
        col = GREEN if active == "pp" else ORANGE
        cv2.putText(out, active.upper(), (tx, y), font, 0.8 * scale, col, th + 1, cv2.LINE_AA)
        trust = float(info.get("trust", 0.0))
        bx0, bx1 = tx + round(60 * scale), x0 + box_w - pad
        by0, by1 = y - round(14 * scale), y - round(2 * scale)
        cv2.rectangle(out, (bx0, by0), (bx1, by1), GREY, 1)
        cv2.rectangle(out, (bx0, by0), (round(bx0 + (bx1 - bx0) * np.clip(trust, 0, 1)), by1), col, -1)
        cv2.putText(out, f"trust {trust:.2f}", (bx0 + 4, by1 - 1), font, 0.45 * scale, WHITE, 1, cv2.LINE_AA)
    san = info.get("sanity")
    y += round(28 * scale)
    if san is not None:
        if san.ok is None:
            txt, col = "BEV sanity: untestable", GREY
        else:
            txt = f"BEV sanity: {'ok' if san.ok else 'FAIL'}  ang {san.angle:.2f} dw {san.width_change:.2f}"
            col = GREEN if san.ok else RED
        cv2.putText(out, txt, (tx, y), font, fs, col, th, cv2.LINE_AA)
    for k, line in enumerate(lines):
        cv2.putText(out, line, (tx, y + line_h * (k + 1)), font, fs, WHITE, th, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, state: LaneState | None, wheel: float, speed: float,
                 proc_size: tuple[int, int], y_top: float, ms: dict[str, float] | None = None,
                 copy: bool = True, info: dict | None = None) -> np.ndarray:
    """`proc_size` = (w, h) of the space the polynomials are in; `y_top` = farthest row to draw (proc px).
    `info` (optional, the demo overlay, S8c): "det" (Detection: raw edge / centre points),
    "active" ("pd" / "pp"), "trust" (0..1), "sanity" (bev.Sanity) and "lines" (telemetry text)."""
    out = frame.copy() if copy else frame
    h, w = out.shape[:2]
    sx, sy = w / proc_size[0], h / proc_size[1]
    lw = max(2, round(4 * h / 720))

    det = info.get("det") if info else None
    if det is not None:
        _draw_points(out, det.line_pts, det.center_pts, sx, sy, max(2, round(4 * h / 720)))

    if state is not None:
        for poly in (state.left_poly, state.right_poly):
            if poly is not None:
                cv2.polylines(out, [_poly_points(poly, y_top, proc_size[1] - 1, sx, sy)], False, GREY,
                              max(1, lw // 2), cv2.LINE_AA)
        colour = YELLOW if state.fallback_tier < 3 else RED
        cv2.polylines(out, [_poly_points(state.center_poly, y_top, proc_size[1] - 1, sx, sy)], False,
                      colour, lw, cv2.LINE_AA)

    # HUD: a dark box with wheel / speed, a wheel bar, and the status line
    scale = h / 720
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, max(1, round(2 * scale))
    pad = round(10 * scale)
    box_w, box_h = round(330 * scale), round(118 * scale)
    roi = out[pad:pad + box_h, pad:pad + box_w]
    roi[:] = (roi * 0.35).astype(out.dtype)
    x0, y = pad * 2, pad + round(32 * scale)
    cv2.putText(out, f"Wheel {wheel:5.1f}%", (x0, y), font, fs, WHITE, th, cv2.LINE_AA)
    cv2.putText(out, f"Speed {speed:5.1f}%", (x0, y + round(34 * scale)), font, fs, WHITE, th, cv2.LINE_AA)
    # wheel bar: centre tick = 50 (straight)
    bx0, bx1, by = x0, x0 + round(290 * scale), y + round(52 * scale)
    cv2.line(out, (bx0, by), (bx1, by), GREY, 1, cv2.LINE_AA)
    cv2.line(out, ((bx0 + bx1) // 2, by - 6), ((bx0 + bx1) // 2, by + 6), GREY, 1, cv2.LINE_AA)
    bx = round(bx0 + (bx1 - bx0) * np.clip(wheel, 0, 100) / 100)
    cv2.circle(out, (bx, by), max(3, round(6 * scale)), YELLOW, -1, cv2.LINE_AA)

    status = "no lane" if state is None else (
        f"conf {state.confidence:.2f}  {TIER_NAMES[state.fallback_tier]}")
    if ms:
        status += "  " + " ".join(f"{k} {v:.1f}" for k, v in ms.items()) + " ms"
    cv2.putText(out, status, (pad, h - pad), font, 0.6 * scale, WHITE, max(1, th - 1), cv2.LINE_AA)
    if info:
        _info_panel(out, info, scale, pad)
    return out
