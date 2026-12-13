"""Surface trials: does the detector see the track on other board colours?

Takes a REAL recording of the white board (original.mp4 + commands.csv of one run), repaints the board in every
frame (paper -> new board colour, marker ink -> new line colour, floor/room untouched) and runs the full ASG
engine on each repainted copy, open loop (same as tools/replay_run.py). The camera geometry, motion blur, lighting
gradient and noise are the real ones, so the only change is the colour of board and lines. The detection on the
original video is the reference: on a well-seen copy e_near / e_far follow it frame by frame.

Writes OUT/side_by_side.mp4 (all surfaces in one grid, each with its own detector overlay) and OUT/summary.json.

usage: .venv/bin/python tools/surface_trials.py outputs/run_20261209_201707 OUT_DIR [--seconds 60] [--start 0]
           [--current]   (every surface with today's config instead of its own surface config)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar.asg_engine import make_pipeline  # noqa: E402
from mobilcar.config import load_config  # noqa: E402

BASE_CONFIG = "config/real_car_v12_mirror.json"   # demo 17 = "our regular" driving config

# name, title on the video, board BGR, dash ink BGR, edge ink BGR, surface config (None = today's config)
SURFACES = [
    ("regular", "regular: white board, black marker", None, None, None, BASE_CONFIG),
    ("pink_black", "pink board, black marker", (140, 128, 205), (32, 30, 38), (32, 30, 38), "config/surface_pink_board.json"),
    ("pink_blue", "pink board, light blue marker", (140, 128, 205), (200, 120, 80), (200, 120, 80), "config/surface_pink_board.json"),
    # stress copies (not in the video unless --only names them): stronger pink, lighter / thinner blue ink
    ("pink_sat_black", "saturated pink, black marker", (150, 118, 232), (32, 30, 38), (32, 30, 38), "config/surface_pink_board.json"),
    ("pink_sat_blue_light", "saturated pink, light blue marker", (150, 118, 232), (200, 120, 80), (200, 120, 80), "config/surface_pink_board.json"),
    ("pink_blue_light", "pink, light blue marker", (140, 128, 205), (200, 120, 80), (200, 120, 80), "config/surface_pink_board.json"),
    ("black_white", "black road, white lines", (38, 38, 40), (235, 235, 235), (235, 235, 235), "config/surface_black_white.json"),
    ("black_yellow", "black road, yellow dashes, white edges", (38, 38, 40), (40, 205, 235), (235, 235, 235), "config/surface_black_yellow.json"),
    ("black_orange", "black road, orange dashes, white edges", (38, 38, 40), (30, 130, 240), (235, 235, 235), "config/surface_black_yellow.json"),
]


STRESS = {"pink_sat_black", "pink_sat_blue_light", "pink_blue_light"}

# Floor around the board: a name after "@" in --only (e.g. pink_blue@wood) repaints the floor too. Texture floors are
# photos of real floors (tools/surface_floors/: wood = the user's pink-track photo 2026-12-13, tile = grey tiles of
# photo 1); plain floors are a colour with the original floor's light. A ":view" suffix (pink_blue@wood:red) runs that
# surface with another asg.view, to compare views.
FLOORS = {
    "beige": None,                              # the original recording's floor
    "wood": "tools/surface_floors/wood.jpg",
    "tile": "tools/surface_floors/tile.jpg",
    "white": (226, 228, 228),
    "grey": (128, 130, 130),
    "dark": (52, 52, 56),
    "red_rug": (60, 50, 170),
    "pinkish": (150, 140, 200),                 # a floor close to the board colour: the hard case
}
_TEX: dict = {}


def floor_texture(name: str, shape) -> np.ndarray | None:
    src = FLOORS[name]
    if src is None:
        return None
    key = (name, shape[:2])
    if key not in _TEX:
        if isinstance(src, str):
            t = cv2.imread(str(ROOT / src))
            t = cv2.resize(t, (shape[1], shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            t = np.empty((shape[0], shape[1], 3), np.float32)
            t[:] = src
        _TEX[key] = t                    # the floor's own colour and brightness (photo or plain colour)
    return _TEX[key]


def repaint_floor(img: np.ndarray, frame: np.ndarray, masks, floor: str) -> np.ndarray:
    tex = floor_texture(floor, frame.shape)
    if tex is None:
        return img
    fm = masks[4]
    if not fm.any():
        return img
    V = masks[2]
    ref = float(np.median(V[fm]))
    new = tex * np.clip(V / ref, 0.5, 1.5)[..., None]      # the room's light on it (lamp gradient, shadows)
    b = cv2.GaussianBlur(fm.astype(np.float32), (5, 5), 0)[..., None]
    return np.clip(b * new + (1 - b) * img.astype(np.float32), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- repaint
def board_masks(frame: np.ndarray):
    """(alpha ink 0..1, board mask bool, V float, shade float) of a white-board frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[..., i].astype(np.float32) for i in range(3))
    h = frame.shape[0]
    rows = np.arange(h)[:, None] >= int(0.45 * h)
    warm = (H >= 8) & (H <= 32) & (S >= 32)                 # beige floor / wood (lamp-tinted paper is S < 38)
    bluish = (H >= 95) & (H <= 140) & (S <= 120)            # the camera's blue/purple vignette on the paper
    paper = ((S <= 50) | bluish) & (V >= 105) & ~warm & rows
    paper_u8 = paper.astype(np.uint8) * 255
    # board pieces: paper joined over thin ink; keep the pieces that reach the lower fifth of the picture
    # (the white wall at the horizon is paper-coloured but never comes down that far)
    small = cv2.morphologyEx(paper_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(small)
    keep = np.zeros(n, bool)
    keep[1:] = ((st[1:, cv2.CC_STAT_TOP] + st[1:, cv2.CC_STAT_HEIGHT]) >= 0.8 * h) & (st[1:, cv2.CC_STAT_AREA] >= 1500)
    kept = (keep[lab]).astype(np.uint8) * 255
    board = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))) > 0
    board &= rows
    # holes enclosed by the board (glare spots) belong to it
    inv = (~board).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    x0, y0, ww, hh = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
    touches = (x0 == 0) | (y0 == 0) | (x0 + ww >= frame.shape[1]) | (y0 + hh >= h) | (y0 <= int(0.45 * h))
    hole = ~touches
    hole[0] = False
    board |= hole[lab] & (inv > 0)
    # local paper brightness (normalised blur over paper pixels only)
    pf = paper.astype(np.float32)
    num = cv2.blur(V * pf, (41, 41))
    den = cv2.blur(pf, (41, 41))
    shade = np.where(den > 0.02, num / np.maximum(den, 1e-3), 0.0)
    shade = np.where(shade > 0, shade, np.median(V[paper]) if paper.any() else 200.0)
    ratio = V / np.maximum(shade, 1.0)
    alpha = np.clip((0.82 - ratio) / 0.45, 0.0, 1.0) * board
    # floor: below the horizon, not board, beige / warm (the walls are near white, furniture is above the floor line)
    floor = rows & ~board & (H >= 5) & (H <= 35) & (S >= 15) & (V >= 50)
    floor = cv2.morphologyEx(floor.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    floor &= rows & ~board
    return alpha.astype(np.float32), board, V, shade.astype(np.float32), floor


def dash_or_edge(alpha: np.ndarray) -> np.ndarray:
    """1.0 where the ink belongs to a solid edge line, 0.0 on a dash (connected components of the ink)."""
    ink = (alpha > 0.25).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    ext = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    solid = (ext >= 75) | (st[:, cv2.CC_STAT_AREA] >= 1100)
    solid[0] = False
    m = solid[lab].astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))           # cover the soft ink border too
    return (m > 0).astype(np.float32)


def repaint(frame, masks, board_bgr, dash_bgr, edge_bgr) -> np.ndarray:
    alpha, board, V, shade = masks[:4]
    ref = float(np.percentile(shade[board], 60)) if board.any() else 200.0
    lum_paper = (V / ref)[..., None]                       # keeps the real texture / noise of the paper
    lum_ink = (shade / ref)[..., None]                     # lighting at that spot
    solid = dash_or_edge(alpha)[..., None] if dash_bgr != edge_bgr else np.zeros_like(alpha)[..., None]
    ink_col = solid * np.float32(edge_bgr) + (1 - solid) * np.float32(dash_bgr)
    # paper colour: the original paper luminance carries the texture; ink: the new ink colour at the local light
    paper_px = np.float32(board_bgr) * np.clip(lum_paper / np.maximum(1 - 0.0, 1e-3), 0, 1.25)
    ink_px = ink_col * np.clip(lum_ink, 0, 1.25)
    a = alpha[..., None]
    new = (1 - a) * paper_px + a * ink_px
    if np.mean(board_bgr) < 80:        # dark board: the paper's bright texture would look like glare; damp it
        new = (1 - a) * (np.float32(board_bgr) * np.clip(0.7 + 0.3 * lum_paper, 0, 1.2)) + a * ink_px
    b = cv2.GaussianBlur(board.astype(np.float32), (7, 7), 0)[..., None]    # soft board border
    out = b * new + (1 - b) * frame.astype(np.float32)
    noise = np.random.default_rng(0).normal(0, 2.0, out.shape).astype(np.float32) * b
    return np.clip(out + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- run
def label(img, text, sub=""):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (img.shape[1] - 8 - 9 * len(sub), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                    cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--current", action="store_true", help="every surface with today's config (what breaks now)")
    ap.add_argument("--only", default="", help="comma list of surface names")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(run / "commands.csv")))
    names = a.only.split(",") if a.only else [s[0] for s in SURFACES if s[0] not in STRESS]
    by = {s[0]: s for s in SURFACES}
    surfaces, floors, views = [SURFACES[0]], {"regular": "beige"}, {}
    for n in names:
        if n == "regular":
            continue
        base, _, rest = n.partition("@")
        fl, _, view = rest.partition(":")
        s0 = by[base]
        title = s0[1] + (f" | floor {fl}" if fl else "") + (f" | view {view}" if view else "")
        surfaces.append((n, title) + tuple(s0[2:]))
        floors[n] = fl or "beige"
        if view:
            views[n] = view
    pipes = {}
    for name, _t, _b, _d, _e, cfgp in surfaces:
        cfg = load_config(ROOT / (BASE_CONFIG if a.current or not (ROOT / cfgp).exists() else cfgp))
        if name in views:
            cfg.asg.view = "" if views[name] == "none" else views[name]
        pipes[name] = make_pipeline(cfg)
    cap = cv2.VideoCapture(str(run / "original.mp4"))
    t0 = float(rows[0]["time"])
    stats = {s[0]: dict(frames=0, tracked=0, hold=0, lost=0, extra=0, d_near=[], d_far=[], d_wheel=[]) for s in surfaces}
    writer = None
    cols = 3 if len(surfaces) > 4 else 2
    for i, r in enumerate(rows):
        ok, f = cap.read()
        if not ok:
            break
        t = float(r["time"])
        if t - t0 < a.start:
            continue
        if t - t0 > a.start + a.seconds:
            break
        masks = board_masks(f)
        tiles, ref = [], None
        for name, title, bb, dd, ee, _c in surfaces:
            img = f if bb is None else repaint_floor(repaint(f, masks, bb, dd, ee), f, masks, floors[name])
            res = pipes[name].step(img, t, render=not a.no_video)
            c, st = res.command, stats[name]
            st["frames"] += 1
            st["tracked"] += res.command.state == "TRACKING"
            st["hold"] += res.command.state == "HOLD"
            st["lost"] += res.command.state == "LOST"
            if name == "regular":
                ref = c
            elif ref is not None and ref.state == "TRACKING" and c.state == "TRACKING":
                st["d_near"].append(abs(c.e_near - ref.e_near))
                st["d_far"].append(abs(c.e_far - ref.e_far))
            if ref is not None and name != "regular" and ref.state != "TRACKING" and c.state == "TRACKING":
                st["extra"] += 1
            if ref is not None and name != "regular":
                st["d_wheel"].append(abs(c.wheel - ref.wheel))
            if not a.no_video:
                pol = pipes[name].inner.detector._last_polarity if hasattr(pipes[name].inner, "detector") else ""
                tiles.append(label(res.overlay.copy(), title, c.state))
        if not a.no_video:
            while len(tiles) % cols:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])
            if writer is None:
                writer = cv2.VideoWriter(str(out / "side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                                         (grid.shape[1], grid.shape[0]))
            writer.write(grid)
    if writer is not None:
        writer.release()
    summ = {}
    for name, st in stats.items():
        n = max(st["frames"], 1)
        e = {k: st[k] for k in ("frames",)}
        e["tracked_pct"] = round(100 * st["tracked"] / n, 1)
        e["hold_pct"] = round(100 * st["hold"] / n, 1)
        e["lost_pct"] = round(100 * st["lost"] / n, 1)
        e["extra_track_pct"] = round(100 * st["extra"] / n, 1)   # tracking while the white board was not
        for k in ("d_near", "d_far", "d_wheel"):
            v = np.array(st[k]) if st[k] else np.array([np.nan])
            e[k + "_median"] = round(float(np.nanmedian(v)), 3)
            e[k + "_p90"] = round(float(np.nanpercentile(v, 90)), 3) if st[k] else None
        if st["d_far"]:
            e["far_off_gt_0.3_pct"] = round(100 * float(np.mean(np.array(st["d_far"]) > 0.3)), 1)
        if st["d_wheel"]:
            e["wheel_off_gt_15_pct"] = round(100 * float(np.mean(np.array(st["d_wheel"]) > 15)), 1)
        summ[name] = e
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    for name, e in summ.items():
        print(f"{name:13s} {e}")


if __name__ == "__main__":
    main()
