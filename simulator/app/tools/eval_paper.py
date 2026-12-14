"""Score the detector on the paper-mat clips (S9c: white paper, black hand-drawn lines).

Usage:
    python -m app.tools.eval_paper [--config real.yaml] [--set key=value ...] [--worst 8]
        [--no-clips] [--dark] [--board]

Three measures, each with ONE detector config for every clip (no per-mat constants):
1. single frame: the detector alone (no prior) on each labelled frame
   (data/frames_paper/labels.json, see app/tools/label_paper.py);
2. filtered: each clip run from its first frame through detector + LaneFilter (the prior fed
   back, as in the pipeline); the filtered centre is scored at the labelled frames;
3. per clip: tier counts, held = frames where the filter had no accepted measurement
   (tier 3), and the polarity `auto` settled on.
Error = |centre x - label| / lane width at that row, lane width from the label file
(per-frame a * (y - vp_y), measured from the hand-drawn edges). A miss scores 1.0.
--dark also runs `auto` on the three dark-mat videos (data/raw) and prints its decision.
--board (S13d) scores the S13b home-board recordings instead: data/frames_board/labels.json
(app/tools/label_board.py), clips from its "clips" map; the split is per clip (hold-out 204940).
With --board each clip that has an "offboard" set (S13d-b) also gets a false-lock count: sampled
frames (every `step`-th) judged to show no road centre where the filter still ACCEPTED a
measurement (tier 0-2); a hold (tier 3) or no state is right there. --clip limits the clip runs.
Clips with an "objects" set (objects in the scan band) also get wrong locks on its "none" frames
and holds on its "road" frames.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.vision.lane_detector import DEFAULT_CONFIG, DetectorConfig, LaneDetector
from app.vision.lane_filter import FilterConfig, LaneFilter

LABELS = Path("data/frames_paper/labels.json")
BOARD_LABELS = Path("data/frames_board/labels.json")
VIDEOS = Path("data/newData")
DARK = [Path("data/raw/2026110811243200.mp4"), Path("data/raw/2026110811270800.mp4"),
        Path("data/raw/sample_fpv.mp4")]
MISS = 1.0
MATCH_WIN = 5          # frames searched around a label index for its PNG (seek offset, S9d)


def parse_set(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
        if isinstance(out[k], list):
            out[k] = tuple(out[k])
    return out


def _err(state, y: float, x: float, w: float) -> float:
    return MISS if state is None else abs(state.center_x(y) - x) / w


def _stats(e: list[float]) -> str:
    if not e:
        return "n=0"
    a = np.array(e)
    return f"n={len(a):3d} median {100 * np.median(a):5.1f}%  p95 {100 * np.percentile(a, 95):6.1f}%  max {100 * a.max():6.1f}%"


def single_frame(cfg: DetectorConfig, labels: dict, root: Path = LABELS.parent) -> dict[str, list]:
    out = {"calibration": [], "holdout": [], "rows": []}
    det = LaneDetector(cfg)
    vp = labels["vp_y"]
    for name, lab in labels["frames"].items():
        if lab.get("unusable"):
            continue
        det.reset()
        img = cv2.imread(str(root / f"{name}.png"))
        d = det.detect(img)
        for y_s, x in lab["rows"].items():
            y = float(y_s)
            e = _err(d.state, y, x, lab["width_a"] * (y - vp))
            out[lab["split"]].append(e)
            out["rows"].append((name, int(y), e))
    return out


def false_locks(tiers: np.ndarray, off: dict) -> tuple[int, int, int]:
    """(false locks, off-board frames, sampled frames) for one clip's offboard set."""
    n = len(tiers)
    frames = [f for f in off["frames"] if f < n]
    bad = int(sum(0 <= tiers[f] <= 2 for f in frames))
    return bad, len(frames), len(range(0, n, off["step"]))


def run_clip(cfg: DetectorConfig, video: Path, want: dict[int, np.ndarray] | None = None,
             fcfg: FilterConfig | None = None) -> dict:
    """Detector + filter over the whole clip. Returns per-frame tier, the filtered state at
    the labelled frames, the polarity auto settled on and the detector time.

    `want` maps a label index to its PNG (proc size). S9d: the PNGs were grabbed with
    CAP_PROP_POS_FRAMES seeks, which land 1-3 frames off sequential decoding on these VFR
    clips, so the labelled frame is found by content: the decoded frame within +-MATCH_WIN
    of the index that is closest to the PNG (an exact match on every label)."""
    det, filt = LaneDetector(cfg), LaneFilter(cfg, fcfg)
    want = want or {}
    cap = cv2.VideoCapture(str(video))
    tiers, ms = [], []
    best: dict[int, tuple[float, object]] = {}
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        d = det.detect(f, t, filt.prior(t), filt.width if filt.ready else None)
        s = filt.update(d, t)
        ms.append(d.ms)
        tiers.append(-1 if s is None else s.fallback_tier)
        for k, png in want.items():
            if abs(i - k) <= MATCH_WIN:
                diff = float(cv2.absdiff(det.preprocess(f), png).mean())
                if k not in best or diff < best[k][0]:
                    best[k] = (diff, s)
        i += 1
    states = {k: v[1] for k, v in best.items()}
    return {"tiers": np.array(tiers), "states": states, "polarity": det.polarity, "ms": np.array(ms)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", nargs="*", default=[], help="DetectorConfig overrides, key=value (YAML values)")
    ap.add_argument("--worst", type=int, default=8)
    ap.add_argument("--no-clips", action="store_true", help="single-frame scores only (fast)")
    ap.add_argument("--dark", action="store_true", help="also check auto polarity on the dark-mat videos")
    ap.add_argument("--board", action="store_true", help="S13d: the S13b home-board recordings")
    ap.add_argument("--clip", nargs="*", default=None, help="run only these clips (stems)")
    a = ap.parse_args()
    cfg = replace(DetectorConfig.from_yaml(a.config), **parse_set(a.set))
    lab_path = BOARD_LABELS if a.board else LABELS
    root = lab_path.parent
    labels = json.loads(lab_path.read_text(encoding="utf-8"))
    if a.board:
        videos = [(c, Path(v["path"])) for c, v in labels["clips"].items()]
    else:
        videos = [(v.stem, v) for v in sorted(VIDEOS.glob("*.mp4"))]
    vp = labels["vp_y"]
    print(f"polarity={cfg.polarity}  k_width={cfg.k_width}")

    sf = single_frame(cfg, labels, root)
    print("single frame (no prior):")
    for split in ("calibration", "holdout"):
        print(f"  {split:12s} {_stats(sf[split])}")
    print(f"  {'all':12s} {_stats(sf['calibration'] + sf['holdout'])}")
    worst = sorted(sf["rows"], key=lambda r: -r[2])[: a.worst]
    print("  worst: " + ", ".join(f"{n}@{y} {100 * e:.0f}%" for n, y, e in worst))

    if not a.no_clips:
        by_clip: dict[str, dict[int, str]] = {}
        for name, lab in labels["frames"].items():
            if lab.get("unusable"):
                continue
            clip, idx = name.split("_")
            by_clip.setdefault(clip, {})[int(idx)] = name
        filt = {"calibration": [], "holdout": []}
        rows = []
        print("clips (detector + filter, whole clip):")
        locks = [0, 0]
        for stem, video in videos:
            if a.clip and stem not in a.clip:
                continue
            want = by_clip.get(stem, {})
            pngs = {idx: cv2.imread(str(root / f"{name}.png")) for idx, name in want.items()}
            r = run_clip(cfg, video, pngs)
            tiers = r["tiers"]
            counts = {k: int((tiers == k).sum()) for k in (-1, 0, 1, 2, 3)}
            print(f"  {stem} ({video.name}): n={len(tiers)} held {100 * counts[3] / len(tiers):4.1f}%  "
                  f"tier0 {100 * counts[0] / len(tiers):4.1f}%  tiers {counts}  auto -> {r['polarity']}  "
                  f"ms med {np.median(r['ms']):.1f}")
            off = labels.get("offboard", {}).get(stem) if a.board else None
            if off:
                bad, n_off, n_samp = false_locks(tiers, off)
                locks[0] += bad
                locks[1] += n_samp
                print(f"    false locks: {bad} of {n_off} off-board frames = {100 * bad / n_samp:.1f}% of "
                      f"{n_samp} sampled (every {off['step']}th)")
            obj = labels.get("objects", {}).get(stem) if a.board else None
            if obj:
                n = len(tiers)
                wrong = sum(0 <= tiers[f] <= 2 for f in obj["none"] if f < n)
                held = sum(tiers[f] == 3 or tiers[f] < 0 for f in obj["road"] if f < n)
                print(f"    objects in band: wrong locks {wrong} of {len(obj['none'])} no-road frames, "
                      f"held {held} of {len(obj['road'])} road frames")
            for idx, name in want.items():
                lab = labels["frames"][name]
                for y_s, x in lab["rows"].items():
                    y = float(y_s)
                    e = _err(r["states"].get(idx), y, x, lab["width_a"] * (y - vp))
                    filt[lab["split"]].append(e)
                    rows.append((name, int(y), e))
        print("filtered at labelled frames:")
        for split in ("calibration", "holdout"):
            print(f"  {split:12s} {_stats(filt[split])}")
        print(f"  {'all':12s} {_stats(filt['calibration'] + filt['holdout'])}")
        worst = sorted(rows, key=lambda r: -r[2])[: a.worst]
        print("  worst: " + ", ".join(f"{n}@{y} {100 * e:.0f}%" for n, y, e in worst))

    if a.dark:
        for v in DARK:
            if not v.exists():
                print(f"  {v}: missing")
                continue
            det = LaneDetector(cfg)
            cap = cv2.VideoCapture(str(v))
            for _ in range(cfg.auto_frames + 5):
                ok, f = cap.read()
                if not ok:
                    break
                det.detect(f)
            print(f"  {v.name}: auto -> {det.polarity}")


if __name__ == "__main__":
    main()
