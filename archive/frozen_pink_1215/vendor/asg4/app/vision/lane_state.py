"""LaneState: the detector/filter output consumed by every controller (PLAN §4).

Stage 3a works in image space: polynomials are x(y) = a*y^2 + b*y + c in proc
pixels (640x360). Stage 3b (S7) fills the same fields in BEV units and sets
`space="bev"`, so controllers can tell which one they got.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LaneState:
    t: float                          # capture timestamp (s)
    center_poly: np.ndarray           # road centre (dashed middle line), x(y) = a*y^2 + b*y + c (np.polyval order)
    left_poly: np.ndarray | None      # left edge line
    right_poly: np.ndarray | None     # right edge line
    lane_width: float                 # one lane (centre line to edge) in px at the near row (image space)
    lateral_err: float                # (road centre - camera centre) / lane width at the near row; + = centre is to the right
    heading_err: float                # rad, image-plane angle of the centre line at the near row; + = bends right going up
    curvature_ahead: np.ndarray       # curvature * lane width at the near, mid and far rows (dimensionless)
    visible: tuple[bool, bool, bool]  # left edge, centre line, right edge
    fallback_tier: int                # 0 centre line seen, 1 centre from edges + width model, 2 one row only, 3 nothing (held)
    confidence: float                 # 0..1
    space: str = "image"

    def center_x(self, y: float) -> float:
        return float(np.polyval(self.center_poly, y))


def describe_poly(poly: np.ndarray, y_near: float, y_mid: float, y_far: float,
                  cam_x: float, width_near: float, width_at) -> tuple[float, float, np.ndarray]:
    """Lateral error, heading and curvature samples of a centre polynomial x(y)."""
    p = np.asarray(poly, float)
    lat = (np.polyval(p, y_near) - cam_x) / width_near
    d1 = np.polyder(p)
    # going up the image is -y, so a centre that moves right going up has dx/dy < 0
    heading = float(np.arctan(-np.polyval(d1, y_near)))
    d2 = np.polyder(d1)
    ks = []
    for y in (y_near, y_mid, y_far):
        s = np.polyval(d1, y)
        k = np.polyval(d2, y) / (1.0 + s * s) ** 1.5 if len(d2) else 0.0
        ks.append(float(k) * width_at(y))
    return float(lat), heading, np.array(ks)
