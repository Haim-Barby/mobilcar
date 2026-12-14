"""Labels for the paper-mat clips (S9c): white paper, black hand-drawn lines.

Usage:
    python -m app.tools.label_paper            # extract PNGs + (re)snap labels.json from ROUGH
    python -m app.tools.label_paper --sheet    # also write label check sheets (sheet_*.png)

Hand labels were read off zoomed proc-size frames (rows 335 / 290 / 245 with an x ruler);
`ROUGH` keeps them as typed. Each rough point is then snapped to the black marker: the dark
runs (V < 0.55 * the row's 75th-percentile V) whose centres lie within SNAP_PX of the rough
point in the rows y +- SNAP_ROWS are fitted with a line x(y) and evaluated at y. A dash gap
on the row is bridged by the dashes above and below it. A snap that moves the point more than
MAX_MOVE px keeps the rough value (logged). The centre target is the dashed middle line, as
for data/frames/labels.json.

Lane width for scoring: the mat is hand-drawn (width varies) and was filmed with a different
camera height than the dark mat, so the real.yaml width model does not apply. Per frame
w(y) = a * (y - VP_Y), a = median of (right - left) / 2 / (y - VP_Y) over rows with both
snapped edges; frames with fewer use the clip median.

Frames come from data/newData/<clip>.mp4 (local, gitignored) and are written to
data/frames_paper/<clip>_<frame>.png (gitignored); labels.json there is tracked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

VIDEOS = Path("data/newData")
OUT = Path("data/frames_paper")
LABELS = OUT / "labels.json"
ROWS = (335, 290, 245)
VP_Y = 179.0                 # horizon row on these clips (S9c scratch run: 177-179 px)
SNAP_ROWS, SNAP_PX, MAX_MOVE = 14, 14, 10.0
HOLDOUT_CLIP = "8"           # clip 8 also has the dark mat in view (8_0600)
# rows whose rough value is kept as typed: the snap fitted one dash only, off the dash-to-dash line
NO_SNAP = {("5_0750", 290)}
# car standing across the lane: the centre line runs nearly along the scan rows (|dx/dy| > 3),
# so an x per row is ill-defined (one px of row error is many px of x). Kept with
# unusable = true (as the S4 labeller's "b"), not scored.
ACROSS = {"6_0050", "6_0150", "6_0350", "6_0550", "7_0650", "8_0600"}

# frame -> {"c": centre x per row, "l"/"r": left / right edge x per row}; rows near, mid, far
# (335, 290, 245); None = not labelled (line not visible, or ambiguous on a sharp bend).
ROUGH: dict[str, dict[str, list]] = {
    "4_0040": {"c": [395, 374, 371], "l": [156, 213, 265], "r": [628, 553, 478]},
    "4_0150": {"c": [292, 297, 301], "l": [94, 152, 210], "r": [518, 456, 398]},
    "4_0250": {"c": [283, 372, 522], "l": [80, 188, 358], "r": [None, None, None]},
    "4_0330": {"c": [None, 378, None], "l": [166, None, None], "r": [None, 595, None]},
    "4_0500": {"c": [344, 342, 340], "l": [109, 177, 238], "r": [586, 516, 449]},
    "4_0650": {"c": [None, None, 605], "l": [432, 459, 482], "r": [None, None, None]},
    "5_0100": {"c": [328, 314, 304], "l": [110, 166, 220], "r": [522, 459, 396]},
    "5_0350": {"c": [399, 487, 624], "l": [138, 261, 434], "r": [None, None, None]},
    "5_0750": {"c": [260, 296, 327], "l": [64, 150, 230], "r": [None, None, 428]},
    "5_0850": {"c": [269, 287, 306], "l": [42, 126, 206], "r": [490, 444, 398]},
    "5_1100": {"c": [210, 164, None], "l": [None, None, None], "r": [527, 402, 198]},
    "5_1400": {"c": [425, 405, 383], "l": [195, 242, 284], "r": [622, 546, 470]},
    "6_0050": {"c": [None, 200, None], "l": [None, None, None], "r": [None, None, None]},
    "6_0150": {"c": [250, None, None], "l": [None, None, None], "r": [None, None, None]},
    "6_0250": {"c": [548, 585, None], "l": [296, 370, 494], "r": [None, None, None]},
    "6_0350": {"c": [256, None, None], "l": [None, None, None], "r": [None, None, None]},
    "6_0450": {"c": [436, 424, 408], "l": [189, 250, 302], "r": [None, 602, 522]},
    "6_0550": {"c": [None, 556, None], "l": [None, None, None], "r": [None, None, None]},
    "7_0060": {"c": [402, 385, 381], "l": [152, 208, 266], "r": [632, 556, 478]},
    "7_0200": {"c": [388, 382, 376], "l": [148, 202, 263], "r": [632, 552, 474]},
    "7_0350": {"c": [None, 473, 415], "l": [302, 306, 312], "r": [None, None, 522]},
    "7_0500": {"c": [123, 140, None], "l": [None, None, None], "r": [None, None, None]},
    "7_0650": {"c": [None, 376, None], "l": [None, None, None], "r": [None, None, None]},
    "7_0850": {"c": [318, 288, 260], "l": [84, 120, 161], "r": [610, 482, 371]},
    "8_0100": {"c": [618, 566, 505], "l": [336, 373, 403], "r": [None, None, None]},
    "8_0350": {"c": [None, 487, 580], "l": [265, 319, 422], "r": [None, None, None]},
    "8_0600": {"c": [362, None, None], "l": [None, None, None], "r": [None, None, None]},
    "8_0850": {"c": [None, 366, 293], "l": [178, 186, 190], "r": [None, 600, 411]},
    "8_1100": {"c": [296, 282, 268], "l": [97, 137, 180], "r": [540, 448, 366]},
    "8_1350": {"c": [273, 262, 188], "l": [108, 129, None], "r": [566, 470, 324]},
}


def frame_of(name: str) -> np.ndarray:
    clip, idx = name.split("_")
    cap = cv2.VideoCapture(str(VIDEOS / f"{clip}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    if not ok:
        raise FileNotFoundError(f"{VIDEOS / clip}.mp4 frame {idx}")
    return f


def dark_runs(proc: np.ndarray, y: int) -> np.ndarray:
    """Centres of the dark runs on proc row y."""
    v = cv2.cvtColor(proc[y:y + 1], cv2.COLOR_BGR2HSV)[0, :, 2].astype(float)
    dark = v < 0.55 * np.percentile(v, 75)
    d = np.diff(np.r_[0, dark.astype(int), 0])
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    keep = (e - s) >= 2
    return (s[keep] + e[keep] - 1) / 2.0


def snap(proc: np.ndarray, y: int, x0: float) -> tuple[float, bool]:
    ys, xs = [], []
    for yy in range(max(0, y - SNAP_ROWS), min(proc.shape[0], y + SNAP_ROWS + 1)):
        r = dark_runs(proc, yy)
        r = r[np.abs(r - x0) <= SNAP_PX]
        if len(r):
            ys.append(yy), xs.append(float(r[np.argmin(np.abs(r - x0))]))
    if len(ys) < 3:
        return float(x0), False
    p = np.polyfit(ys, xs, 1)
    x = float(np.polyval(p, y))
    if abs(x - x0) > MAX_MOVE:
        return float(x0), False
    return round(x, 1), True


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    frames, a_clip = {}, {}
    for name, rough in ROUGH.items():
        f = frame_of(name)
        proc = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"{name}.png"), proc)
        lab = {"split": "holdout" if name.split("_")[0] == HOLDOUT_CLIP else "calibration",
               "unusable": name in ACROSS, "rows": {}, "edges": {}, "rough": rough}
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
        a_clip.setdefault(name.split("_")[0], []).extend(ratios)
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
        "source": "data/newData/<clip>.mp4, frame index after the underscore; S9c",
        "frames": frames,
    }


def sheets(labels: dict) -> None:
    names = list(labels["frames"])
    for s in range(0, len(names), 4):
        tiles = []
        for name in names[s:s + 4]:
            lab = labels["frames"][name]
            p = cv2.imread(str(OUT / f"{name}.png"))[170:360]
            big = cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            for y_s, x in lab["rows"].items():
                cv2.circle(big, (int(round(2 * x)), 2 * (int(y_s) - 170)), 6, (0, 0, 255), 2)
            for y_s, (el, er) in lab["edges"].items():
                for e in (el, er):
                    if e is not None:
                        cv2.circle(big, (int(round(2 * e)), 2 * (int(y_s) - 170)), 5, (0, 200, 0), 2)
            cv2.putText(big, name, (5, 370), 0, 0.7, (255, 0, 255), 2)
            tiles.append(big)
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
