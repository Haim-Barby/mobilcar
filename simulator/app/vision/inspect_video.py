"""Analyse the sample FPV video and produce calibration data for the lane detector.

Usage:
    python -m app.vision.inspect_video [--videos a.mp4 b.mp4] [--holdout STEM ...]

By default every data/raw/*.mp4 is analysed. Hold-out videos are measured and
get frames extracted (for the S4 ground-truth test) but do not feed real.yaml.

Outputs:
    data/frames/<video>_NNNN.png + data/frames/index.csv  representative frames (PNGs gitignored)
    docs/assets/video/*.jpg                               annotated frames (people blurred)
    docs/assets/video_stats.json                          per-video and pooled numbers
    app/vision/config/real.yaml                           initial detector config (calibration videos)

All image geometry is measured on a frame resized to PROC_W x PROC_H and reported
as fractions of width/height, so it holds for any capture resolution.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

PROC_W, PROC_H = 640, 360

# Seed HSV ranges (OpenCV: H 0-179, S/V 0-255). The script measures the real
# distribution inside these masks and reports percentiles, which go to real.yaml.
SEED = {
    "white": ((0, 0, 150), (179, 60, 255)),
    "asphalt": ((90, 20, 20), (130, 140, 110)),
    "red": [((0, 110, 90), (8, 255, 255)), ((170, 110, 90), (179, 255, 255))],
    "yellow": ((18, 90, 120), (35, 255, 255)),
}


def hsv_mask(hsv: np.ndarray, name: str) -> np.ndarray:
    ranges = SEED[name]
    if isinstance(ranges, tuple):
        ranges = [ranges]
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return m


def mat_top_row(asphalt: np.ndarray, min_frac: float = 0.12, run: int = 6) -> int:
    """Top row of the track mat: scan upward from the bottom until `run` rows
    in a row have less than `min_frac` asphalt pixels."""
    frac = asphalt.mean(axis=1) / 255.0
    below = 0
    for y in range(len(frac) - 1, -1, -1):
        below = below + 1 if frac[y] < min_frac else 0
        if below >= run:
            return y + run
    return 0


def white_segments(white: np.ndarray, top: int) -> np.ndarray:
    roi = white.copy()
    roi[:top] = 0
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    segs = cv2.HoughLinesP(roi, 1, np.pi / 180, 25, minLineLength=15, maxLineGap=12)
    return np.empty((0, 4), int) if segs is None else segs.reshape(-1, 4)


def split_segments(segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left lane lines lean right going up (dy/dx<0), right lines the other way."""
    left, right = [], []
    for x1, y1, x2, y2 in segs:
        if x1 == x2:
            continue
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        ang = (ang + 180) % 180  # 0..180
        if 15 <= ang <= 80 and (x1 + x2) / 2 > PROC_W * 0.4:
            right.append((x1, y1, x2, y2))
        elif 100 <= ang <= 165 and (x1 + x2) / 2 < PROC_W * 0.6:
            left.append((x1, y1, x2, y2))
    return np.array(left, int).reshape(-1, 4), np.array(right, int).reshape(-1, 4)


def longest(segs: np.ndarray):
    if len(segs) == 0:
        return None
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[int(np.argmax(lens))]


def intersect(a, b):
    x1, y1, x2, y2 = map(float, a)
    x3, y3, x4, y4 = map(float, b)
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-6:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d
    return x1 + t * (x2 - x1), y1 + t * (y2 - y1)


def lane_gap_at_rows(white: np.ndarray, rows: list[int]) -> dict[int, float]:
    """Width of the white-to-white gap that contains the image centre, per row."""
    out = {}
    cx = PROC_W // 2
    for y in rows:
        cols = np.flatnonzero(white[y] > 0)
        if len(cols) == 0:
            continue
        lefts, rights = cols[cols < cx], cols[cols > cx]
        if len(lefts) and len(rights):
            out[y] = float(rights.min() - lefts.max())
    return out


@dataclass
class FrameStat:
    idx: int
    t_ms: float
    blur: float
    glare: float
    brightness: float
    mat_top: int
    left_line: bool
    right_line: bool
    red: float
    yellow: float
    vp: tuple[float, float] | None
    gaps: dict[int, float] = field(default_factory=dict)
    category: str = ""


def analyse_frame(idx: int, t_ms: float, frame: np.ndarray, rows: list[int]):
    small = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    masks = {k: hsv_mask(hsv, k) for k in SEED}
    top = mat_top_row(masks["asphalt"])
    below = np.zeros_like(gray, bool)
    below[top:] = True
    white = masks["white"] * below
    segs = white_segments(white, top)
    left, right = split_segments(segs)
    vp = None
    l, r = longest(left), longest(right)
    if l is not None and r is not None:
        p = intersect(l, r)
        if p and 0.15 * PROC_W < p[0] < 0.85 * PROC_W and -0.2 * PROC_H < p[1] < 0.8 * PROC_H:
            vp = p
    n_below = max(below.sum(), 1)
    st = FrameStat(
        idx=idx,
        t_ms=t_ms,
        blur=float(cv2.Laplacian(gray[top:], cv2.CV_64F).var()) if top < PROC_H - 5 else 0.0,
        glare=float((hsv[..., 2] >= 250).mean()),
        brightness=float(gray[top:].mean()) if top < PROC_H else 0.0,
        mat_top=top,
        left_line=len(left) > 0,
        right_line=len(right) > 0,
        red=float((masks["red"] * below).sum() / 255 / n_below),
        yellow=float((masks["yellow"] * below).sum() / 255 / n_below),
        vp=vp,
        gaps=lane_gap_at_rows(white, [y for y in rows if y > top]),
    )
    return st, small, hsv, masks, below, segs


def pct(a, qs=(5, 50, 95)):
    a = np.asarray(a)
    return [int(round(v)) for v in np.percentile(a, qs)] if a.size else None


def classify(stats: list[FrameStat], vp_x: float) -> None:
    blur_cut = np.percentile([s.blur for s in stats], 10)
    glare_cut = max(np.percentile([s.glare for s in stats], 90), 0.02)
    for s in stats:
        if s.blur <= blur_cut:
            s.category = "blur"
        elif s.glare >= glare_cut:
            s.category = "glare"
        elif s.vp is not None and abs(s.vp[0] - vp_x) < 0.08 * PROC_W:
            s.category = "straight"
        elif s.left_line != s.right_line or (s.vp is not None):
            s.category = "turn"
        else:
            s.category = "other"


def pick_frames(stats: list[FrameStat], total: int = 40, min_gap: int = 8) -> list[FrameStat]:
    shares = {"straight": 0.3, "turn": 0.3, "glare": 0.15, "blur": 0.15}
    quota = {cat: max(1, round(total * f)) for cat, f in shares.items()}
    chosen: list[FrameStat] = []

    def far(s):
        return all(abs(s.idx - c.idx) >= min_gap for c in chosen)

    for cat, n in quota.items():
        pool = [s for s in stats if s.category == cat]
        for s in pool[:: max(1, len(pool) // n)] if pool else []:
            if sum(c.category == cat for c in chosen) < n and far(s):
                chosen.append(s)
    for s in stats[:: max(1, len(stats) // total)]:
        if len(chosen) >= total:
            break
        if far(s):
            chosen.append(s)
    return sorted(chosen, key=lambda s: s.idx)


def privacy_blur(img: np.ndarray, top: int) -> np.ndarray:
    """Blur everything above the mat so no person in the room is identifiable."""
    out = img.copy()
    cut = max(top - 4, 0)
    if cut > 0:
        out[:cut] = cv2.GaussianBlur(out[:cut], (0, 0), 12)
    return out


def annotate(small, st: FrameStat, segs, vp_med, mat_top_med) -> np.ndarray:
    img = privacy_blur(small, st.mat_top)
    cv2.line(img, (0, st.mat_top), (PROC_W, st.mat_top), (0, 255, 255), 1)
    cv2.line(img, (0, int(mat_top_med)), (PROC_W, int(mat_top_med)), (255, 0, 255), 1)
    for x1, y1, x2, y2 in segs:
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.drawMarker(img, (int(vp_med[0]), int(vp_med[1])), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    if st.vp:
        cv2.circle(img, (int(st.vp[0]), int(st.vp[1])), 5, (255, 128, 0), 2)
    cv2.putText(img, f"#{st.idx} {st.category}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


COLOR_CLASSES = ("white", "asphalt", "red", "yellow")
ROWS = list(range(PROC_H // 2, PROC_H, 10))
DEFAULT_HOLDOUT = ("2026110811270800",)


@dataclass
class VideoScan:
    path: Path
    meta: dict
    stats: list[FrameStat]
    hsv_px: dict[str, list]
    lab_px: dict[str, list]


def scan_video(video: Path) -> VideoScan:
    """One pass over every frame: per-frame stats plus colour samples."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    meta = {
        "file": video.name,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps_nominal": round(cap.get(cv2.CAP_PROP_FPS), 3),
        "frame_count_header": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec": "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)),
    }
    stats: list[FrameStat] = []
    hsv_px = {k: [] for k in COLOR_CLASSES}
    lab_px = {k: [] for k in COLOR_CLASSES}
    prev_gray, dup, idx = None, 0, 0
    while True:
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        ok, frame = cap.read()
        if not ok:
            break
        st, small, hsv, masks, below, _ = analyse_frame(idx, t_ms, frame, ROWS)
        stats.append(st)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and cv2.absdiff(g, prev_gray).mean() < 0.5:
            dup += 1
        prev_gray = g
        if idx % 5 == 0:  # colour samples from every 5th frame
            lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
            for k in COLOR_CLASSES:
                sel = (masks[k] > 0) & below
                hsv_px[k].append(hsv[sel][::7])
                lab_px[k].append(lab[sel][::7])
        idx += 1
    cap.release()

    ts = np.array([s.t_ms for s in stats])
    dts = np.diff(ts)
    duration = float(ts[-1] + np.median(dts)) / 1000
    meta.update(
        frames_decoded=len(stats),
        duration_s=round(duration, 2),
        fps_from_timestamps=round(1000 / float(np.median(dts)), 3),
        fps_mean=round(len(stats) / duration, 3),
        dt_ms_p50_p95=[round(float(v), 2) for v in np.percentile(dts, (50, 95))],
        dt_ms_min_max=[round(float(dts.min()), 2), round(float(dts.max()), 2)],
        duplicate_frames=dup,
    )
    return VideoScan(video, meta, stats, hsv_px, lab_px)


def geometry(stats: list[FrameStat], classify_frames: bool) -> tuple[dict, np.ndarray, float]:
    vps = np.array([s.vp for s in stats if s.vp is not None])
    vp_med = np.median(vps, axis=0)
    # Keep VPs close to the median (straights); a turn shifts the VP sideways.
    straight_vps = vps[np.abs(vps[:, 0] - vp_med[0]) < 0.08 * PROC_W]
    vp_straight = np.median(straight_vps, axis=0)
    if classify_frames:
        classify(stats, vp_straight[0])
    mat_tops = np.array([s.mat_top for s in stats])

    # Lane width on flat ground: w(y) = k * (y - y_vp). For every centre gap on a
    # straight frame, ratio = gap / (y - y_vp). The ratio histogram has a peak for
    # one lane (k) and one at ~2k (whole road, a centre dash missing); keep the
    # window around the main peak.
    vp_y = float(vp_straight[1])
    ratios = [(y, g / (y - vp_y)) for s in stats if s.category == "straight"
              for y, g in s.gaps.items() if y - vp_y > 10]
    r_all = np.array([r for _, r in ratios])
    hist, edges = np.histogram(r_all, bins=40, range=(0.5, 8.5))
    peak = float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2)
    in_peak = [(y, r) for y, r in ratios if 0.6 * peak <= r <= 1.5 * peak]
    k = float(np.median([r for _, r in in_peak]))
    width_rows = {}
    for y in ROWS:
        vals = [r * (y - vp_y) for yy, r in in_peak if yy == y]
        if len(vals) >= 10:
            width_rows[y] = {"measured_px": round(float(np.median(vals)), 1),
                             "model_px": round(k * (y - vp_y), 1), "n": len(vals)}
    road_share = float(np.mean((r_all > 1.6 * peak) & (r_all < 2.4 * peak)))
    g = {
        "proc_size": [PROC_W, PROC_H],
        "mat_top_row_frac_p5_p50_p95": [round(float(v) / PROC_H, 3) for v in np.percentile(mat_tops, (5, 50, 95))],
        "vanishing_point_found": round(len(vps) / len(stats), 3),
        "vanishing_point_frac_all": [round(float(vp_med[0]) / PROC_W, 3), round(float(vp_med[1]) / PROC_H, 3)],
        "vanishing_point_frac_straight": [round(float(vp_straight[0]) / PROC_W, 3),
                                          round(float(vp_straight[1]) / PROC_H, 3)],
        "vanishing_point_straight_spread_px": [round(float(v), 1) for v in straight_vps.std(axis=0)],
        "n_vp_straight": int(len(straight_vps)),
        "lane_width_per_row": {int(y): v for y, v in width_rows.items()},
        "lane_width_model": {"k": round(k, 3), "y_vp_row": round(vp_y, 1), "ratio_peak": round(peak, 2),
                             "n_gaps": len(ratios), "n_in_peak": len(in_peak),
                             "share_two_lane_gaps": round(road_share, 3),
                             "bottom_row_width_frac_of_W": round(k * (PROC_H - vp_y) / PROC_W, 3)},
    }
    return g, vp_straight, float(np.median(mat_tops))


def colour_summary(store: dict[str, list], names: tuple[str, str, str]) -> dict:
    out = {}
    for cls, chunks in store.items():
        px = np.concatenate(chunks) if chunks else np.empty((0, 3))
        out[cls] = {"n_samples": int(len(px)), **{ch: pct(px[:, i]) for i, ch in enumerate(names)}}
    return out


def summarise(stats, hsv_px, lab_px, classify_frames: bool):
    geo, vp_straight, mat_top_med = geometry(stats, classify_frames)
    n = len(stats)
    share = lambda cond: round(sum(1 for s in stats if cond(s)) / n, 3)  # noqa: E731
    summary = {
        "categories": {c: sum(s.category == c for s in stats)
                       for c in ("straight", "turn", "glare", "blur", "other")},
        "visibility": {
            "white_line_left_of_centre": share(lambda s: s.left_line),
            "white_line_right_of_centre": share(lambda s: s.right_line),
            "both_sides": share(lambda s: s.left_line and s.right_line),
            "neither_side": share(lambda s: not s.left_line and not s.right_line),
            "red_curb_over_1pct": share(lambda s: s.red > 0.01),
            "yellow_over_1pct": share(lambda s: s.yellow > 0.01),
        },
        "quality": {
            "blur_laplacian_var_p5_p10_p50_p95": pct([s.blur for s in stats], (5, 10, 50, 95)),
            "glare_fraction_V250_p50_p90_p99": [round(float(v), 4) for v in
                                                np.percentile([s.glare for s in stats], (50, 90, 99))],
            "brightness_below_mat_top": pct([s.brightness for s in stats]),
        },
        "geometry": geo,
        "colour_hsv": colour_summary(hsv_px, ("H", "S", "V")),
        "colour_lab": colour_summary(lab_px, ("L", "a", "b")),
    }
    return summary, vp_straight, mat_top_med


def save_frames(scan: VideoScan, picks, vp, mat_top_med, frames_dir: Path, assets_dir: Path,
                writer, split: str) -> list[str]:
    """Full-resolution PNGs for labelling; one annotated, privacy-blurred JPG per category for docs."""
    cap = cv2.VideoCapture(str(scan.path))
    stem, names, shown = scan.path.stem, [], set()
    for s in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, s.idx)
        ok, frame = cap.read()
        if not ok:
            continue
        name = f"{stem}_{s.idx:04d}.png"
        cv2.imwrite(str(frames_dir / name), frame)
        names.append(name)
        writer.writerow([name, scan.path.name, split, s.idx, round(s.t_ms, 1), s.category,
                         round(s.blur, 1), round(s.glare, 4), round(s.mat_top / PROC_H, 3)])
        if s.category not in shown and s.category != "other":
            shown.add(s.category)
            st, small, *_, segs = analyse_frame(s.idx, s.t_ms, frame, ROWS)
            st.category = s.category
            cv2.imwrite(str(assets_dir / "video" / f"{stem}_{s.category}_{s.idx:04d}.jpg"),
                        annotate(small, st, segs, vp, mat_top_med), [cv2.IMWRITE_JPEG_QUALITY, 85])
    cap.release()
    return names


def merge(scans: list[VideoScan], attr: str) -> dict[str, list]:
    return {k: [c for sc in scans for c in getattr(sc, attr)[k]] for k in COLOR_CLASSES}


def run(videos: list[Path], holdout: set[str], frames_dir: Path, assets_dir: Path,
        config_path: Path, frames_per_video: int) -> dict:
    frames_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "video").mkdir(parents=True, exist_ok=True)
    for old in [*frames_dir.glob("*.png"), *(assets_dir / "video").glob("*.*")]:
        old.unlink()

    scans = [scan_video(v) for v in videos]
    per_video, frames = {}, []
    with open(frames_dir / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "video", "split", "frame", "t_ms", "category", "blur", "glare", "mat_top_frac"])
        for sc in scans:
            split = "holdout" if sc.path.stem in holdout else "calibration"
            summary, vp, mat_top_med = summarise(sc.stats, sc.hsv_px, sc.lab_px, classify_frames=True)
            per_video[sc.path.stem] = {"split": split, "meta": sc.meta, **summary}
            picks = pick_frames(sc.stats, total=frames_per_video)
            frames += save_frames(sc, picks, vp, mat_top_med, frames_dir, assets_dir, w, split)

    calib = [sc for sc in scans if sc.path.stem not in holdout]
    if not calib:
        raise SystemExit("every video is in the hold-out set; nothing to calibrate on")
    pooled, *_ = summarise([s for sc in calib for s in sc.stats], merge(calib, "hsv_px"),
                           merge(calib, "lab_px"), classify_frames=False)
    pooled["meta"] = {
        "videos": [sc.path.name for sc in calib],
        "width": calib[0].meta["width"], "height": calib[0].meta["height"],
        "frames": sum(sc.meta["frames_decoded"] for sc in calib),
        "fps_mean": round(sum(sc.meta["frames_decoded"] for sc in calib)
                          / sum(sc.meta["duration_s"] for sc in calib), 3),
    }
    result = {
        "calibration_videos": [sc.path.name for sc in calib],
        "holdout_videos": [sc.path.name for sc in scans if sc.path.stem in holdout],
        "pooled_calibration": pooled,
        "per_video": per_video,
        "frames_saved": frames,
    }
    (assets_dir / "video_stats.json").write_text(json.dumps(result, indent=2))
    write_config(config_path, pooled)
    return result


def hsv_range(summary: dict, pad: int = 5) -> dict:
    lo = [max(summary[c][0] - pad, 0) for c in ("H", "S", "V")]
    hi = [min(summary[c][2] + pad, 179 if c == "H" else 255) for c in ("H", "S", "V")]
    return {"lo": lo, "hi": hi}


def write_config(path: Path, pooled: dict) -> None:
    g, c, m = pooled["geometry"], pooled["colour_hsv"], pooled["meta"]
    cfg = {
        "source": {"videos": m["videos"], "width": m["width"], "height": m["height"], "fps_mean": m["fps_mean"],
                   "note": "variable frame rate: use per-frame timestamps, not 1/fps"},
        "proc": {"width": PROC_W, "height": PROC_H},
        "roi": {"top_frac": g["mat_top_row_frac_p5_p50_p95"][0], "bottom_frac": 1.0,
                "note": "p5 of the mat top row, so the ROI keeps the mat in 95% of frames"},
        "vanishing_point": {"x_frac": g["vanishing_point_frac_straight"][0],
                            "y_frac": g["vanishing_point_frac_straight"][1]},
        "lane_width": {"k": g["lane_width_model"]["k"],
                       "note": "width_px(y) = k * (y - vanishing_point.y) at proc size, one lane, straights"},
        "colors_hsv": {
            "white": {"lo": [0, 0, max(c["white"]["V"][0] - 5, 0)], "hi": [179, c["white"]["S"][2] + 5, 255]},
            "red": {"ranges": [{"lo": list(lo), "hi": list(hi)} for lo, hi in SEED["red"]]},
            "yellow": hsv_range(c["yellow"]),
            "asphalt": hsv_range(c["asphalt"]),
        },
    }
    if path.exists():           # keep hand-set detector overrides (S9c: polarity)
        old = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "detector" in old:
            cfg["detector"] = old["detector"]
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("# Generated by app/vision/inspect_video.py (S1) from the calibration videos only.\n"
              "# Initial values; S4 tunes them.\n")
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", type=Path, nargs="*", help="default: every data/raw/*.mp4")
    ap.add_argument("--holdout", nargs="*", default=list(DEFAULT_HOLDOUT),
                    help="video file stems kept out of real.yaml (frames are still extracted)")
    ap.add_argument("--frames-per-video", type=int, default=15)
    ap.add_argument("--frames", type=Path, default=root / "data/frames")
    ap.add_argument("--assets", type=Path, default=root / "docs/assets")
    ap.add_argument("--config", type=Path, default=root / "app/vision/config/real.yaml")
    a = ap.parse_args()
    videos = a.videos or sorted((root / "data/raw").glob("*.mp4"))
    r = run(videos, set(a.holdout), a.frames, a.assets, a.config, a.frames_per_video)
    brief = {name: {"split": v["split"], "fps_mean": v["meta"]["fps_mean"], "dt_ms_min_max": v["meta"]["dt_ms_min_max"],
                    "vp": v["geometry"]["vanishing_point_frac_straight"], "k": v["geometry"]["lane_width_model"]["k"],
                    "visibility": v["visibility"]} for name, v in r["per_video"].items()}
    print(json.dumps({"per_video": brief, "pooled_geometry": r["pooled_calibration"]["geometry"]}, indent=2))


if __name__ == "__main__":
    main()
