"""Labels for the S13b home-board recordings (S13d): white foam board, black marker lines,
filmed live through RealCar (1280x720 car stream, re-encoded by the recorder).

Usage:
    python -m app.tools.label_board            # extract PNGs + (re)snap labels.json from ROUGH
    python -m app.tools.label_board --sheet    # also write label check sheets (sheet_*.png)

Same method as app/tools/label_paper.py (S9c): rough hand values read off zoomed proc frames
with the dark runs of each label row marked, then snapped to the marker (`snap`). Only the
clips, the horizon and the hold-out differ:
- VP_Y = 192: the S13b horizon (0.533 H, findings §10), used for the per-frame width a * (y - VP_Y).
- Hold-out clip: web_manual_20261203_204940 (flat, feet and wood blocks in view).
- 203512 is flat (weighted), 213331 is the warped board as found (robustness).
Frame index = sequential decode index of original.mp4 (= the `frame` column of debug.csv;
203512 is the recovered .m4v, 13 frames longer than its debug.csv, so its IDR flags do not align).
PNGs go to data/frames_board/ (gitignored: the room is in view); labels.json there is tracked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.tools.label_paper import snap

OUT = Path("data/frames_board")
LABELS = OUT / "labels.json"
ROWS = (335, 290, 245)
VP_Y = 192.0
CLIPS = {
    "203512": {"path": "races/web_manual_20261203_203512/original.m4v", "board": "flat"},
    "204940": {"path": "races/web_manual_20261203_204940/original.mp4", "board": "flat"},
    "213331": {"path": "races/web_manual_20261203_213331/original.mp4", "board": "warped"},
}
HOLDOUT_CLIP = "204940"
# rough centre kept as typed (extrapolated across a dash gap on a bend: the snap would grab the dash)
NO_SNAP = {("203512_1250", 290), ("213331_2000", 335), ("204940_1250", 335), ("204940_2125", 290),
           ("204940_2125", 245), ("204940_0250", 290), ("213331_0400", 290)}
# S13d-b false-lock set: every 25th frame of the hold-out clip (103 frames) was judged by eye;
# these show no road centre in the scan band (car facing the floor beyond the board edge, or
# lifted by hand), so any ACCEPTED measurement there (tier 0-2) is a false lock and a hold is
# right. The other 86 sampled frames show the road. Baseline (S13d detector): 10 false locks.
OFFBOARD = {"204940": {"step": 25, "frames": [450, 475, 500, 525, 900, 975, 1000, 1025, 1050, 1075,
                                              1925, 1950, 2425, 2450, 2475, 2500, 2525]}}
# S13d-b objects set: frames with an object in the scan band (feet, shoes, hands, wood weights),
# judged by eye. "none" = no road centre in view (car at the board edge facing the object / floor):
# an accepted measurement there is a wrong lock. "road" = the road centre is visible past or beside
# the object: a hold there is a lost frame. 213331: every 10th frame around its shoe episodes
# (ambiguous ones left out: 610, 1280, 2380, 2510, 3580, 4100, 4110); 204940: the sampled frames
# with a foot or hand in view.
OBJECTS = {
    "213331": {
        "none": [560, 570, 580, 590, 600, 1240, 1250, 1260, 1270, 1840, 1850, 2440, 2450, 2460, 2470,
                 2480, 2490, 2500, 3520, 3530, 3540, 3550, 3560, 3570, 4120, 4130, 4140, 4150, 4160,
                 4170, 4680, 4690, 4700, 4710, 4720, 4730, 4740, 4750, 4760],
        "road": [620, 630, 640, 1220, 1230, 1820, 1830, 1860, 1870, 1880, 2390, 2400, 2410, 2420, 2430,
                 2520, 4080, 4090],
    },
    "204940": {
        "none": [450, 475, 500, 525, 975, 1000, 1025, 1050, 1075, 1925, 1950, 2425, 2450],
        "road": [550, 1100, 1125, 1575, 1650, 2550],
    },
}
# car standing across the lane (|dx/dy| > 3 at the label rows): not scored, as in label_paper
ACROSS = {"204940_1625"}

ROUGH: dict[str, dict[str, list]] = {
    # flat, calibration
    "203512_0500": {"c": [282, 284, 286], "l": [51, 124, 196], "r": [474, 413, 354]},
    "203512_0750": {"c": [141, 134, 131], "l": [None, None, 28], "r": [393, 304, 224]},
    "203512_1125": {"c": [218, 210, 160], "l": [44, 87, 38], "r": [438, 369, 280]},
    "203512_1250": {"c": [None, 167, None], "l": [None, None, None], "r": [None, None, None]},
    "203512_1750": {"c": [228, 252, 275], "l": [None, 66, 168], "r": [477, 416, 358]},
    "203512_2750": {"c": [294, 266, 250], "l": [32, 93, 152], "r": [537, 430, 334]},
    # warped, calibration
    "213331_0000": {"c": [314, 312, 310], "l": [36, 134, 223], "r": [532, 458, 386]},
    "213331_0400": {"c": [158, 198, None], "l": [None, 38, 202], "r": [None, None, None]},
    "213331_0800": {"c": [288, 289, 290], "l": [24, 110, 198], "r": [528, 449, 373]},
    "213331_1400": {"c": [408, 319, 240], "l": [133, 140, 152], "r": [None, 506, 327]},
    "213331_2000": {"c": [188, 219, 251], "l": [None, 36, 156], "r": [426, 381, 337]},
    "213331_3200": {"c": [302, 302, 301], "l": [40, 132, 210], "r": [542, 460, 384]},
    # flat, hold-out
    "204940_0000": {"c": [308, 307, 306], "l": [32, 119, 211], "r": [528, 458, 388]},
    "204940_0125": {"c": [325, 340, 343], "l": [None, 124, 246], "r": [537, 484, 431]},
    "204940_0250": {"c": [None, 292, None], "l": [167, 162, None], "r": [None, 523, None]},
    "204940_0625": {"c": [219, 208, None], "l": [None, None, None], "r": [456, 410, None]},
    "204940_1125": {"c": [272, 259, 255], "l": [52, 110, 168], "r": [473, 395, 324]},
    "204940_1250": {"c": [110, 161, 201], "l": [None, None, 93], "r": [350, 315, 282]},
    "204940_1625": {"c": [494, None, None], "l": [101, 62, 40], "r": [None, None, None]},
    "204940_1750": {"c": [284, 282, 278], "l": [42, 121, 188], "r": [511, 434, 362]},
    "204940_2125": {"c": [None, 37, 64], "l": [None, None, None], "r": [251, 199, 154]},
}


def read_frames(clip: str, idxs: set[int]) -> dict[int, np.ndarray]:
    """Sequential decode (seeking is not frame-exact on these files)."""
    cap = cv2.VideoCapture(CLIPS[clip]["path"])
    out, i, want = {}, 0, set(idxs)
    while want:
        ok, f = cap.read()
        if not ok:
            raise FileNotFoundError(f"{CLIPS[clip]['path']}: frames {sorted(want)} missing")
        if i in want:
            out[i] = f
            want.discard(i)
        i += 1
    return out


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    by_clip: dict[str, set[int]] = {}
    for name in ROUGH:
        clip, idx = name.split("_")
        by_clip.setdefault(clip, set()).add(int(idx))
    procs = {}
    for clip, idxs in by_clip.items():
        for i, f in read_frames(clip, idxs).items():
            procs[f"{clip}_{i:04d}"] = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
    frames, a_clip = {}, {}
    for name, rough in ROUGH.items():
        proc = procs[name]
        cv2.imwrite(str(OUT / f"{name}.png"), proc)
        clip = name.split("_")[0]
        lab = {"split": "holdout" if clip == HOLDOUT_CLIP else "calibration",
               "board": CLIPS[clip]["board"], "unusable": name in ACROSS,
               "rows": {}, "edges": {}, "rough": rough}
        ratios = []
        for j, y in enumerate(ROWS):
            c, l, r = (rough[k][j] for k in "clr")
            if c is not None:
                x, ok = (float(c), True) if (name, y) in NO_SNAP else snap(proc, y, c)
                lab["rows"][str(y)] = x
                if not ok:
                    print(f"  {name} y={y}: centre kept rough ({c})")
            el = snap(proc, y, l)[0] if l is not None else None
            er = snap(proc, y, r)[0] if r is not None else None
            lab["edges"][str(y)] = [el, er]
            if el is not None and er is not None:
                ratios.append((er - el) / 2 / (y - VP_Y))
        lab["width_a"] = float(np.median(ratios)) if ratios else None
        frames[name] = lab
        a_clip.setdefault(clip, []).extend(ratios)
    for name, lab in frames.items():
        if lab["width_a"] is None:
            lab["width_a"] = float(np.median(a_clip[name.split("_")[0]]))
            lab["width_from"] = "clip median"
        lab["width_a"] = round(lab["width_a"], 4)
    return {
        "proc_size": [640, 360], "rows": list(ROWS), "vp_y": VP_Y,
        "target": "road centre = centre of the dashed middle line",
        "convention": ("rows[y] = x of the road centre at proc row y (px); edges[y] = [left, right] edge x; "
                       "lane width at row y = width_a * (y - vp_y) px (one lane, centre to edge)"),
        "source": "races/web_manual_<clip>/original.mp4, sequential frame index after the underscore; S13d",
        "clips": CLIPS,
        "offboard": OFFBOARD,
        "objects": OBJECTS,
        "frames": frames,
    }


def sheets(labels: dict) -> None:
    names = list(labels["frames"])
    for s in range(0, len(names), 4):
        tiles = []
        for name in names[s:s + 4]:
            lab = labels["frames"][name]
            p = cv2.imread(str(OUT / f"{name}.png"))[200:360]
            big = cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            for y_s, x in lab["rows"].items():
                cv2.circle(big, (int(round(2 * x)), 2 * (int(y_s) - 200)), 6, (0, 0, 255), 2)
            for y_s, (el, er) in lab["edges"].items():
                for e in (el, er):
                    if e is not None:
                        cv2.circle(big, (int(round(2 * e)), 2 * (int(y_s) - 200)), 5, (0, 200, 0), 2)
            cv2.putText(big, name, (5, 25), 0, 0.7, (255, 0, 255), 2)
            tiles.append(big)
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(OUT / f"sheet_{s // 4}.png"), np.vstack(tiles))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    labels = build()
    LABELS.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    n = sum(len(f["rows"]) for f in labels["frames"].values())
    print(f"wrote {LABELS}: {len(labels['frames'])} frames, {n} labelled rows")
    if a.sheet:
        sheets(labels)


if __name__ == "__main__":
    main()
