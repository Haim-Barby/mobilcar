"""Trace the pink board (2026-12-13 photo, 70 x 100 cm, black marker) into simulator tracks.

Uses ASG4's app.tools.trace_track steps (ink_dark, chain, smooth_loop) but takes the SCALE from the board size
the user gave (70 cm wide), not from an assumed lane width. Writes, every 1 cm (x_m, y_m, lane_w_m):
  sim/ASG4_OOP/app/sim/tracks/pink_a.csv  route A (counter-clockwise seen from above)
  sim/ASG4_OOP/app/sim/tracks/pink_b.csv  route B (clockwise: start bottom-left heading up, top straight to the right)
  sim/ASG4_OOP/app/sim/tracks/x_home_rev.csv  the old home board driven the other way (x_home reversed)
Both pink files start on the left straight beside the car's spot in the photo.

usage: .venv/bin/python tools/trace_pink_board.py PHOTO [--plot OUT.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "sim/ASG4_OOP"
sys.path.insert(0, str(UP))
from app.tools.trace_track import _tf, chain, homography_corners, smooth_loop  # noqa: E402

TRACKS = UP / "app/sim/tracks"
# photo 2 (1200 x 1600): board corners TL, TR, BR, BL (pink mask, approxPolyDP)
CORNERS = ((109, 315), (707, 257), (731, 1201), (76, 1191))
BOARD_W_M, ASPECT = 0.70, 100.0 / 70.0
MASKS = (((90, 950), (175, 950), (175, 1040), (90, 1040)),        # the car
         ((578, 768), (705, 768), (705, 848), (578, 848)),        # the blue sign and its post
         ((640, 258), (712, 258), (712, 310), (640, 310)),        # writing, top-right corner
         ((680, 1150), (735, 1150), (735, 1200), (680, 1200)))    # signature, bottom-right corner
START_PX = (150, 900)       # left straight, just above the car (photo px): sample 0


def ink_pink(img, masks=MASKS, board=CORNERS, contrast: int = 30):
    """ASG4 ink_dark with this photo's sizes: the dashes here are 10-25 px long (area 15-300), lines >= 400 px."""
    g = img[..., 2]                                            # red channel: pink paper bright, black ink dark
    m = ((cv2.medianBlur(g, 41).astype(int) - g) > contrast).astype(np.uint8)
    keep = np.zeros_like(m)
    cv2.fillPoly(keep, [np.int32(board)], 1)
    m &= cv2.erode(keep, np.ones((15, 15), np.uint8))
    for poly in masks:
        cv2.fillPoly(m, [np.int32(poly)], 0)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    dash = np.array([cen[i] for i in range(1, n) if 12 < st[i, 4] < 400 and max(st[i, 2], st[i, 3]) < 45])
    solid = np.isin(lab, [i for i in range(1, n) if st[i, 4] >= 400 and max(st[i, 2], st[i, 3]) >= 45]).astype(np.uint8)
    return dash, solid


def trace(photo: Path, plot: Path | None = None, ds: float = 0.01, sigma_m: float = 0.02) -> dict:
    img = cv2.imread(str(photo))
    dash, solid = ink_pink(img)
    H, size = homography_corners(CORNERS, ASPECT)
    ppm = 1000.0 / BOARD_W_M                                   # homography_corners: board width = 1000 px
    pd = _tf(H, dash)
    seq = chain(pd)
    sm = cv2.warpPerspective(solid * 255, H, size, flags=cv2.INTER_NEAREST)
    free = cv2.distanceTransform((sm == 0).astype(np.uint8), cv2.DIST_L2, 5)
    thick = 2 * float(np.percentile(cv2.distanceTransform((sm > 0).astype(np.uint8), cv2.DIST_L2, 5)[sm > 0], 90))
    c = smooth_loop(pd[seq], ds * ppm, sigma_m * ppm)
    xi = np.clip(c.round().astype(int), 0, np.array(size) - 1)
    lw = (free[xi[:, 1], xi[:, 0]] + thick / 2) / ppm
    k = int(round(0.05 / ds))
    lw = np.convolve(np.r_[lw[-k:], lw, lw[:k]], np.ones(2 * k + 1) / (2 * k + 1), "valid")
    xy = np.c_[c[:, 0], -c[:, 1]] / ppm
    origin = xy.mean(0)
    xy -= origin
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    if area < 0:
        xy, lw = xy[::-1].copy(), lw[::-1].copy()
    p0 = _tf(H, np.array([START_PX], float))[0]
    st = np.array([p0[0], -p0[1]]) / ppm - origin
    k0 = int(np.argmin(np.hypot(*(xy - st).T)))
    xy, lw = np.roll(xy, -k0, 0), np.roll(lw, -k0)
    if plot is not None:
        w = cv2.warpPerspective(img, H, size)
        cv2.polylines(w, [c.astype(np.int32)], True, (255, 0, 255), 3)
        for p in pd[seq]:
            cv2.circle(w, tuple(int(v) for v in p), 6, (0, 200, 0), -1)
        q = (xy[:40:10] + origin) * ppm
        for p in q:
            cv2.circle(w, (int(p[0]), int(-p[1])), 12, (255, 0, 0), -1)   # first 40 cm (direction of A)
        cv2.imwrite(str(plot), cv2.resize(w, None, fx=0.45, fy=0.45))
    return {"xy": xy, "lane_w": lw, "dashes": len(dash), "chained": len(seq), "ppm": ppm}


def curvature_radii(xy: np.ndarray) -> np.ndarray:
    d1 = (np.roll(xy, -3, 0) - np.roll(xy, 3, 0)) / 6.0
    d2 = (np.roll(xy, -3, 0) - 2 * xy + np.roll(xy, 3, 0)) / 9.0
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(*d1.T) ** 3, 1e-9)
    return k                                                   # 1/m, + = left turn


def write(path: Path, head: str, xy: np.ndarray, lw: np.ndarray) -> None:
    rows = "".join(f"{x:.4f},{y:.4f},{w:.4f}\n" for (x, y), w in zip(xy, lw))
    path.write_text(head + "\nx_m,y_m,lane_w_m\n" + rows, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()
    r = trace(a.photo, a.plot)
    xy, lw = r["xy"], r["lane_w"]
    note = (f"# pink board photo 2026-12-13 ({a.photo.name}) traced by tools/trace_pink_board.py: "
            f"{r['chained']}/{r['dashes']} dashes chained, {r['ppm']:.0f} px/m from the board width {BOARD_W_M} m")
    write(TRACKS / "pink_a.csv", note + ", route A (counter-clockwise)", xy, lw)
    xb, lb = xy[::-1].copy(), lw[::-1].copy()                  # route B: the same loop the other way, same start
    xb, lb = np.roll(xb, 1, 0), np.roll(lb, 1)
    write(TRACKS / "pink_b.csv", note + ", route B (clockwise)", xb, lb)
    h = np.loadtxt(TRACKS / "x_home.csv", delimiter=",", comments="#", skiprows=2)
    hx = np.roll(h[::-1], 1, 0)
    write(TRACKS / "x_home_rev.csv", "# x_home.csv driven the other way (clockwise), written by tools/trace_pink_board.py",
          hx[:, :2], hx[:, 2])
    k = curvature_radii(xb)
    print(f"route length {len(xy) * 0.01:.2f} m, chained {r['chained']}/{r['dashes']}, lane median {np.median(lw):.3f} m "
          f"[{lw.min():.3f}, {lw.max():.3f}]")
    for name, sgn in (("right (B)", -1), ("left (B)", 1)):
        kk = np.clip(sgn * k, 0, None)
        print(f"  tightest {name} centre radius {1 / max(kk.max(), 1e-6) * 100:.1f} cm")


if __name__ == "__main__":
    main()
