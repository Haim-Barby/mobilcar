"""Hand-label lane ground truth on the frames extracted by inspect_video (S1).

Usage:
    python -m app.tools.label_frames [--redo FILE ...]

The target line is the ROAD CENTRE: the dashed middle line (the whole road
between the two edge lines is drivable). For every frame in data/frames/index.csv,
and at each of the fixed rows (blue guide lines, near to far), click the centre
of the dashed middle line. A row often falls in a GAP between dashes: then
click where the line would be (on the imaginary line joining the dashes above
and below), or right-click to leave that row unlabelled. The grey margin lets
you click a centre line that has just left the image when its position is obvious.

Mouse (enough for the whole job):
    left click   label the current row; once all rows are done, a click saves
                 the frame and goes to the next
    right click  no label for the current row (cannot tell where the line is)

Keys (work with the Hebrew layout too):
    x / ס        same as right click
    u / ו        undo the last click
    r / ר        restart this frame
    b / נ        mark the whole frame unusable (car off track, no road in view)
    SPACE/ENTER  save the frame and go to the next
    q / ESC      save and quit; run again to resume where you stopped

Labels are stored in proc pixels (640x360, the detector's working size) in
data/frames/labels.json, which is committed. Frames already labelled are
skipped unless named with --redo.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

FRAMES = Path("data/frames")
LABELS = FRAMES / "labels.json"
PROC_W, PROC_H = 640, 360
ROWS = [335, 290, 245]  # proc rows: near, mid, far (ROI top is ~185)
SCALE = 2               # display = 2x proc
MARGIN = 160            # grey margin each side, display px
ZOOM_SRC, ZOOM = 40, 5  # magnifier: 40x40 full-res px shown 5x

WIN = "label road centre (right-click skip row, u undo, r restart, b unusable, SPACE next, q quit)"
# key codes -> actions, English and Hebrew layouts
KEYS = {}
for _act, _chars in {"skip": "xXס", "undo": "uUו", "restart": "rRר", "bad": "bBנ",
                     "quit": "qQ/", "next": " "}.items():
    for _ch in _chars:
        KEYS[ord(_ch)] = _act
KEYS.update({13: "next", 27: "quit"})


def load_labels() -> dict:
    if LABELS.exists():
        return json.loads(LABELS.read_text(encoding="utf-8"))
    return {
        "proc_size": [PROC_W, PROC_H],
        "rows": ROWS,
        "target": "road centre = centre of the dashed middle line",
        "convention": "rows[y] = x of the road centre at proc row y (px), null = not labelled; "
                      "unusable = true means the frame has no ground truth",
        "frames": {},
    }


def save_labels(labels: dict) -> None:
    LABELS.write_text(json.dumps(labels, indent=1), encoding="utf-8")


class Labeller:
    def __init__(self, full: np.ndarray, meta: dict):
        self.full = full
        self.meta = meta
        disp = cv2.resize(full, (PROC_W * SCALE, PROC_H * SCALE), interpolation=cv2.INTER_AREA)
        self.base = cv2.copyMakeBorder(disp, 0, 0, MARGIN, MARGIN, cv2.BORDER_CONSTANT,
                                       value=(90, 90, 90))
        self.fx = full.shape[1] / PROC_W
        self.fy = full.shape[0] / PROC_H
        self.clicks: list[float | None] = []  # one per row, near to far (None = skipped)
        self.mouse = (0, 0)
        self.confirmed = False

    @property
    def done(self) -> bool:
        return len(self.clicks) >= len(ROWS)

    def on_mouse(self, event, x, y, *_):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.done:
                self.confirmed = True
            else:
                self.clicks.append(round((x - MARGIN) / SCALE, 1))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.skip_row()

    def skip_row(self):
        if not self.done:
            self.clicks.append(None)

    def result(self) -> dict:
        return {str(y): x for y, x in zip(ROWS, self.clicks)}

    def render(self) -> np.ndarray:
        img = self.base.copy()
        cur = len(self.clicks)
        for i, y in enumerate(ROWS):
            yd = y * SCALE
            active = cur == i
            cv2.line(img, (0, yd), (img.shape[1], yd), (255, 200, 0) if active else (160, 90, 0),
                     2 if active else 1)
            if i < cur and self.clicks[i] is not None:
                xd = int(round(self.clicks[i] * SCALE + MARGIN))
                cv2.line(img, (xd, yd - 16), (xd, yd + 16), (0, 0, 255), 2)
                cv2.circle(img, (xd, yd), 5, (0, 255, 255), -1)
        if not self.done:
            msg = (f"row {cur + 1}/{len(ROWS)}: click the centre line (in a gap: where it would be;"
                   f" right-click = skip)")
        else:
            msg = "all rows done: click (or SPACE) to save and go on, u to undo"
        head = f"{self.meta['file']}  [{self.meta['split']}, {self.meta['category']}]"
        for k, t in enumerate((head, msg)):
            org = (MARGIN + 10, 30 + 30 * k)
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        self.draw_zoom(img)
        return img

    def draw_zoom(self, img: np.ndarray) -> None:
        """Magnifier from the full-resolution frame around the cursor."""
        mx, my = self.mouse
        h, w = self.full.shape[:2]
        cx = int(np.clip(((mx - MARGIN) / SCALE) * self.fx, 0, w - 1))
        cy = int(np.clip((my / SCALE) * self.fy, 0, h - 1))
        half = ZOOM_SRC // 2
        pad = cv2.copyMakeBorder(self.full, half, half, half, half, cv2.BORDER_CONSTANT,
                                 value=(90, 90, 90))
        crop = pad[cy:cy + ZOOM_SRC, cx:cx + ZOOM_SRC]  # centred on (cx, cy) in frame coords
        big = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        s = big.shape[0]
        cv2.line(big, (s // 2, 0), (s // 2, s), (0, 255, 0), 1)
        cv2.line(big, (0, s // 2), (s, s // 2), (0, 255, 0), 1)
        ox = 0 if mx > img.shape[1] // 2 else img.shape[1] - s
        img[img.shape[0] - s:, ox:ox + s] = big


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redo", nargs="*", default=[], help="frame files to label again")
    args = ap.parse_args()

    labels = load_labels()
    with open(FRAMES / "index.csv", newline="", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    todo = [m for m in index if m["file"] not in labels["frames"] or m["file"] in args.redo]
    print(f"{len(todo)} frames to label ({len(index) - len(todo)} already done)")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    for n, meta in enumerate(todo, 1):
        full = cv2.imread(str(FRAMES / meta["file"]))
        if full is None:
            print(f"missing {meta['file']}, skipped")
            continue
        lab = Labeller(full, meta)
        cv2.setMouseCallback(WIN, lab.on_mouse)
        print(f"[{n}/{len(todo)}] {meta['file']}", flush=True)
        while True:
            cv2.imshow(WIN, lab.render())
            key = KEYS.get(cv2.waitKeyEx(20), "")
            if lab.confirmed:
                key = "next"
            if key == "quit":
                save_labels(labels)
                print(f"saved {len(labels['frames'])} frames to {LABELS}")
                cv2.destroyAllWindows()
                return
            if key == "skip":
                lab.skip_row()
            elif key == "undo" and lab.clicks:
                lab.clicks.pop()
            elif key == "restart":
                lab.clicks.clear()
            elif key == "bad":
                labels["frames"][meta["file"]] = {"split": meta["split"], "unusable": True, "rows": {}}
                break
            elif key == "next" and lab.done:
                labels["frames"][meta["file"]] = {"split": meta["split"], "unusable": False,
                                                  "rows": lab.result()}
                break
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                save_labels(labels)
                print("window closed; progress saved")
                return
        save_labels(labels)
    cv2.destroyAllWindows()
    print(f"done: {len(labels['frames'])} frames in {LABELS}")


if __name__ == "__main__":
    main()
