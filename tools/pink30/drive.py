"""Pink Board Demo 30: Enhanced Detection (Pink-Board-to-White-Paper + Demo 9 Anchor + Map 19).

Completely self-contained under tools/pink30/ — zero edits to any existing demo, config,
or core detection/steering module.

How it works:
  - Uses config/universal_pink_anchor.json (Demo 9 steering + anchored guards) as the driving engine.
  - Replaces only the raw-to-detector image view with PinkBoardEnhancer (shadow-invariant pink->white
    paper normalization, black-floor contrast calibration, and non-board background suppression).
  - Keeps the raw pink frame for the human overlay and for Map 19 (display-only room map in its
    background thread, --board-cm 70 100), and adds a compact live "DET VIEW" preview inset.

Usage:
  Live driving:   .venv/bin/python tools/pink30/drive.py --drive --config config/universal_pink_anchor.json --board-cm 70 100
  Watch-only:     .venv/bin/python tools/pink30/drive.py --watch --config config/universal_pink_anchor.json --board-cm 70 100
  Offline check:  .venv/bin/python tools/pink30/drive.py --video outputs/run_20261214_165809 --out /tmp/d30
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor/asg4")]

from mobilcar import asg_engine, demo17, pipeline
from mobilcar.config import load_config
from mobilcar.room_map import RoomMapDrive

from tools.pink30.enhancer import EnhanceResult, PinkBoardEnhancer

PROFILE = ROOT / "config/universal_pink_anchor.json"


class Demo30Pipeline(asg_engine.AsgPipeline):
    """Wraps a Demo 9 AsgPipeline with PinkBoardEnhancer on the detector input + Map 19 display."""

    def __init__(
        self,
        base_pipe: asg_engine.AsgPipeline,
        *,
        enhancer: PinkBoardEnhancer | None = None,
        board_cm: tuple[float, float] | None = (70.0, 100.0),
        threaded_map: bool = True,
        enable_map: bool = True,
        show_det_inset: bool = True,
        max_speed: float | None = None,
        start_max_speed: float | None = None,
        start_cap_s: float = 0.0,
        label: str | None = None,
    ):
        self._base_pipe = base_pipe
        # Disable base white-balance view so our enhanced white-paper image is not double-processed
        self._base_pipe.cfg.asg.view = ""
        self._base_pipe.balance = None

        self.enhancer = enhancer or PinkBoardEnhancer()
        self.threaded_map = threaded_map
        self.enable_map = enable_map
        self.show_det_inset = show_det_inset
        self.max_speed = float(max_speed) if max_speed is not None and max_speed > 0.0 else None
        self.start_max_speed = float(start_max_speed) if start_max_speed is not None and start_max_speed > 0.0 else None
        self.start_cap_s = max(0.0, float(start_cap_s))
        self.label = label.strip() if label else None
        self._speed_t0: float | None = None

        self.mapped: RoomMapDrive | None = None
        if enable_map:
            self.mapped = RoomMapDrive.for_live(base_pipe, accelerate=False)
            self.mapped.learner.board_cm = board_cm
            if not threaded_map:
                self.mapped.close()

        self.rows: list[tuple] = []
        self.last = None

    def _active_speed_cap(self, t: float) -> float | None:
        """Return active upper speed cap (first-lap start cap takes precedence during start_cap_s)."""
        if self.start_max_speed is None and self.max_speed is None:
            return None
        if self._speed_t0 is None:
            self._speed_t0 = t
        cap = self.max_speed
        if self.start_max_speed is not None and self.start_cap_s > 0.0 and (t - self._speed_t0) <= self.start_cap_s:
            cap = self.start_max_speed if cap is None else min(cap, self.start_max_speed)
        return cap

    # Forward AsgPipeline methods/attributes expected by pipeline.run_live / FrameReader / Recorder
    def __getattr__(self, name):
        return getattr(self._base_pipe, name)

    def set_latency(self, latency_s: float) -> None:
        self._base_pipe.set_latency(latency_s)

    def latency_s(self) -> float | None:
        return self._base_pipe.latency_s()

    def crop(self, frame):
        return self._base_pipe.crop(frame)

    def step(self, frame, t: float, *, render: bool = True):
        cropped = frame if isinstance(frame, asg_engine.AsgCropped) else self._base_pipe.crop(
            frame.frame if hasattr(frame, "frame") else frame
        )
        orig_frame = cropped.frame

        # 1) Enhance raw pink frame -> crisp neutral white-paper frame for ASG4 + CurveLane
        enh: EnhanceResult = self.enhancer.process(orig_frame)

        # 2) Run full Demo 9 ASG4 + CurveLane + anchored guards on the enhanced detector frame
        res = self._base_pipe.step(enh.det_frame, t, render=False)
        # Restore original pink camera frame for overlay rendering & RoomMap
        res.frame = orig_frame

        # 2b) Optional upper speed cap (e.g. Demo 31 slow start / lower cruise speed)
        # Never touches speed == 0 (LOST stops) and never lowers turn/lock floor below ASG4's v_min.
        active_cap = self._active_speed_cap(t)
        if active_cap is not None and res.command.speed > 0.0 and res.command.speed > active_cap:
            res.command.speed = float(active_cap)
            self._base_pipe._set_history(t, speed=float(active_cap))

        # 3) Feed display-only Map 19 (runs in background thread in live mode; zero steering effect)
        if self.mapped is not None:
            latency = self._base_pipe.latency_s()
            if latency is not None and latency != self.mapped.motion.p.latency_s:
                self.mapped.motion.p = replace(self.mapped.motion.p, latency_s=latency)
            line, tier = self.mapped.measure(res)
            if self.threaded_map:
                self.mapped.submit(orig_frame.copy(), t, line, tier, float(res.command.wheel), float(res.command.speed))
            else:
                self.mapped.observe(orig_frame, t, line, tier)
                self.mapped._publish()
                self.mapped.issued(t, float(res.command.wheel), float(res.command.speed))

        curve_src = res.curve.source if res.curve is not None else "off"
        self.rows.append((
            round(t, 4),
            res.command.state,
            int(res.tier),
            round(float(res.confidence), 3),
            res.detection.source,
            curve_src,
            round(enh.board_frac, 3),
            round(enh.ref_r, 1),
            round(enh.ms, 2),
            round(float(res.command.wheel), 1),
            round(float(res.command.speed), 1),
        ))

        res._demo30 = (enh.det_frame, enh.board_frac, enh.ref_r, enh.ms, res.command.state, int(res.tier), active_cap)
        if render:
            self.render_result(res)
        self.last = res
        return res

    def render_result(self, res) -> None:
        self._base_pipe.render_result(res)
        res.overlay = self._draw_demo30(res.overlay, res)

    def redraw(self, frame, prev):
        out = self._base_pipe.redraw(frame, prev)
        if prev is not None and hasattr(prev, "_demo30"):
            out = self._draw_demo30(out, prev)
        return out

    def _draw_demo30(self, image: np.ndarray, res) -> np.ndarray:
        out = image.copy()
        info = getattr(res, "_demo30", None)
        if info is None:
            return out
        det_frame, board_frac, ref_r, enh_ms, state, tier, active_cap = info

        # Clean top status bar
        if state == "TRACKING":
            bar_col = (35, 125, 55)
        elif state == "HOLD":
            bar_col = (35, 115, 175)
        else:
            bar_col = (40, 55, 185)
        if self.label is not None:
            label = f"{self.label} (cap {active_cap:.1f})" if active_cap is not None else self.label
        elif active_cap is not None:
            label = f"DEMO 31 SLOW (cap {active_cap:.1f})"
        else:
            label = "DEMO 30 DETECTION"
        txt = (
            f"{label} | {state} T{tier} | board={board_frac * 100:.0f}% | "
            f"R={ref_r:.0f} | enh={enh_ms:.1f}ms"
        )
        cv2.rectangle(out, (0, 0), (out.shape[1], 22), bar_col, -1)
        cv2.putText(out, txt, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        # Map 19 inset (top-right, matching Demo 19 / 20 layout)
        if self.mapped is not None:
            with self.mapped._lock:
                centerline, lines, snap_pose, snap_tr, trail, off_mask, off_now, off_reason, _ = self.mapped._snapshot
            if trail is not None and (lines or len(trail)):
                pane = out[83:204, -160:-8]
                pts_list = [trail, *lines]
                if centerline is not None and len(centerline):
                    pts_list.append(centerline)
                points = np.vstack(pts_list)
                lo, hi = points.min(axis=0), points.max(axis=0)
                scale = min(102 / max(hi[0] - lo[0], 0.16), 134 / max(hi[1] - lo[1], 0.16))
                center = (lo + hi) / 2
                pane[:] = (25, 25, 25)

                def px(p):
                    return np.rint((center - p)[..., ::-1] * scale + [76, 60]).astype(np.int32)

                if centerline is not None and len(centerline):
                    cv2.polylines(pane, [px(centerline)], True, (110, 235, 130), 2, cv2.LINE_AA)
                else:
                    if len(trail) >= 2:
                        cv2.polylines(pane, [px(trail)], False, (255, 164, 65), 1, cv2.LINE_AA)
                    cv2.polylines(pane, [px(line) for line in lines], False, (0, 210, 245), 1, cv2.LINE_AA)

                if snap_tr and snap_pose is not None:
                    rear = px(snap_pose[:2])
                    nose = px(snap_pose[:2] + 0.07 * np.array([math.cos(snap_pose[2]), math.sin(snap_pose[2])]))
                    cv2.circle(pane, tuple(rear), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.arrowedLine(pane, tuple(rear), tuple(nose), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.45)

        # Compact live "DET VIEW" preview inset below the map (shows exact detector input)
        if self.show_det_inset and det_frame is not None:
            ih, iw = 76, 152
            y1 = 210 if self.mapped is not None else 83
            if y1 + ih < out.shape[0] - 26:
                crop_det = det_frame[150:, :]
                thumb = cv2.resize(crop_det, (iw, ih), interpolation=cv2.INTER_AREA)
                out[y1:y1 + ih, -160:-8] = thumb
                cv2.rectangle(out, (out.shape[1] - 160, y1), (out.shape[1] - 8, y1 + ih), (210, 210, 210), 1)
                cv2.putText(out, "DET VIEW", (out.shape[1] - 156, y1 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 2, cv2.LINE_AA)
                cv2.putText(out, "DET VIEW", (out.shape[1] - 156, y1 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def close_and_save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if self.mapped is not None:
            if self.threaded_map:
                self.mapped.close()
            self.mapped.save(folder / "lap_map.json")
        with (folder / "demo30_detection.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "time", "state", "tier", "conf", "source", "curve_source",
                "board_frac", "ref_r", "enh_ms", "wheel", "speed",
            ])
            w.writerows(self.rows)


def _install_demo9(cfg_path: Path) -> None:
    mg = demo17.load_demo17(str(cfg_path))
    if mg is not None:
        demo17.install(mg)


def run_offline(
    run_dir: Path,
    out_dir: Path,
    *,
    cfg_path: Path = PROFILE,
    board_cm: tuple[float, float] | None = (70.0, 100.0),
    render_overlay: bool = False,
    enable_map: bool = True,
    max_speed: float | None = None,
    start_max_speed: float | None = None,
    start_cap_s: float = 0.0,
    label: str | None = None,
) -> Path:
    """Replay an existing recorded run synchronously through Demo 30."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _install_demo9(cfg_path)
    cfg = load_config(cfg_path)
    inner = asg_engine.make_pipeline(cfg)
    d30 = Demo30Pipeline(
        inner,
        board_cm=board_cm,
        threaded_map=False,
        enable_map=enable_map,
        max_speed=max_speed,
        start_max_speed=start_max_speed,
        start_cap_s=start_cap_s,
        label=label,
    )

    rows = {}
    csv_path = run_dir / "commands.csv"
    if csv_path.exists():
        with csv_path.open() as f:
            for r in csv.DictReader(f):
                rows[int(r["frame"])] = (float(r["time"]), int(r["processed"]))

    cap = cv2.VideoCapture(str(run_dir / "original.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    if render_overlay:
        writer = cv2.VideoWriter(str(out_dir / "overlay_demo30.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if rows:
            if idx not in rows or rows[idx][1] != 1:
                idx += 1
                continue
            t = rows[idx][0]
        else:
            t = idx / fps
        res = d30.step(frame, t, render=render_overlay)
        if writer is not None:
            writer.write(res.overlay)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    d30.close_and_save(out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", action="store_true", help="Live car: Demo 30 enhanced detection + Demo 9 steering + Map 19")
    mode.add_argument("--watch", action="store_true", help="Live watch-only (no UDP drive commands sent)")
    mode.add_argument("--video", type=Path, help="Offline replay on a recorded outputs/run_* folder")
    ap.add_argument("--config", type=Path, default=PROFILE)
    ap.add_argument("--board-cm", type=float, nargs=2, default=[70.0, 100.0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--no-map", action="store_true", help="Disable display-only Map 19 background thread")
    ap.add_argument("--max-speed", type=float, default=None, help="Optional upper speed cap for steady driving (e.g. 20.5)")
    ap.add_argument("--start-max-speed", type=float, default=None, help="Optional stricter upper speed cap for opening lap(s) (e.g. 20.5)")
    ap.add_argument("--start-cap-s", type=float, default=0.0, help="Duration in seconds of --start-max-speed (e.g. 25.0)")
    ap.add_argument("--label", type=str, default=None, help="Optional custom HUD banner title (e.g. 'THE GOLDEN DEMO')")
    ap.add_argument("--render", action="store_true", help="Offline --video mode: also write overlay_demo30.mp4")
    args = ap.parse_args()

    board_cm = (float(args.board_cm[0]), float(args.board_cm[1])) if args.board_cm else None

    if args.video is not None:
        out = run_offline(
            args.video,
            args.out,
            cfg_path=args.config,
            board_cm=board_cm,
            render_overlay=args.render,
            enable_map=not args.no_map,
            max_speed=args.max_speed,
            start_max_speed=args.start_max_speed,
            start_cap_s=args.start_cap_s,
            label=args.label,
        )
        print(f"Demo 30 offline results saved to {out}")
        return

    _install_demo9(args.config)
    cfg = load_config(args.config)
    cfg.timing.overlay = False  # Keep top status bar clean for Demo 30 HUD
    inner = asg_engine.make_pipeline(cfg)
    d30 = Demo30Pipeline(
        inner,
        board_cm=board_cm,
        threaded_map=True,
        enable_map=not args.no_map,
        max_speed=args.max_speed,
        start_max_speed=args.start_max_speed,
        start_cap_s=args.start_cap_s,
        label=args.label,
    )

    orig_factory = asg_engine.make_pipeline
    run_folder = None
    try:
        asg_engine.make_pipeline = lambda _cfg: d30
        if args.label:
            print(f"{args.label} | Pink Board Enhanced Detection (max_speed={args.max_speed}). q / Ctrl+C to stop.")
        elif args.max_speed is not None or args.start_max_speed is not None:
            print(
                f"DEMO 31 SLOW | Demo 30 Enhanced Detection + Speed Cap "
                f"(start<={args.start_max_speed} for {args.start_cap_s:.0f}s, cruise<={args.max_speed}). q / Ctrl+C to stop."
            )
        else:
            print("DEMO 30 | Pink Board Enhanced Detection (Pink->Paper + Demo 9 Anchor). q / Ctrl+C to stop.")
        run_folder = pipeline.run_live(
            cfg.video.rtsp_url,
            cfg,
            str(args.out),
            drive=args.drive,
            record=True,
        )
    finally:
        asg_engine.make_pipeline = orig_factory
        if run_folder is not None:
            d30.close_and_save(run_folder)
            print(f"Demo 30 detection log & map saved in {run_folder}")


if __name__ == "__main__":
    main()
