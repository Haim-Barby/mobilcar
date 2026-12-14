"""Pink Board Demo 50: demo 30's detection, split per detector + demo 9 steering (unchanged) + map 19 (display only).

What demo 30 did (tools/pink30, run 2026-12-14 17:27:42): one preprocessed picture (pink -> white paper, shadows
evened out, floor / shoes / whiteboards painted "not paper") fed to BOTH detectors. Offline replay of 4 runs
(17:27, 17:00, 16:58, 15:41), same video both ways:
  ASG4 (the main detector):  dashes found (tier 0) 31->39 %, 43->45 %, 39->44 %, 55->56 %   (better)
  curve lane (sees the turns): centre chain        34->19 %, 46->20 %, 40->22 %, 66->51 %   (WORSE)
The curve lane is the detector that still sees the line in the U turns, where ASG4 is blind (the line crosses
the picture sideways), and the curve-side guards of demo 9 depend on it.

Demo 50 = each detector gets the picture it reads best:
  ASG4        <- demo 30's preprocessed picture   (tier 0 39 / 45 / 44 / 56 %, = demo 30)
  curve lane  <- demo 9's white-balanced picture  (centre 34 / 46 / 40 / 66 %, = demo 9)
Steering: config/universal_pink_anchor.json (demo 9), not changed. No map-assisted steering.
Map: map 19 (room heading, marker distance, start by whole image), display only, own thread, --board-cm 70 100.

Usage:
  Live:     .venv/bin/python tools/pink50/drive.py --drive
  Watch:    .venv/bin/python tools/pink50/drive.py --watch
  Offline:  .venv/bin/python tools/pink50/drive.py --video outputs/run_20261214_172742 --out /tmp/d50
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor/asg4")]

from mobilcar import asg_engine, demo17, pipeline  # noqa: E402
from mobilcar.config import load_config  # noqa: E402
from mobilcar.room_map import RoomMapDrive  # noqa: E402

from tools.pink50.enhancer import PinkBoardEnhancer  # noqa: E402

PROFILE = ROOT / "config/universal_pink_anchor.json"
LABEL = "DEMO 50"   # overlay title; demo 51 passes --label "DEMO 51" (same code, config universal_pink_prejump.json)


class Demo50Pipeline:
    """Demo 9 AsgPipeline whose ASG4 detector reads the enhanced picture; everything else reads demo 9's."""

    def __init__(self, base_pipe: asg_engine.AsgPipeline, *, board_cm=(70.0, 100.0),
                 threaded_map: bool = True, enable_map: bool = True):
        self._base_pipe = base_pipe
        self.enhancer = PinkBoardEnhancer()
        self._asg_frame = None
        self._enh = None
        detector = base_pipe.inner.detector
        detect = detector.detect

        def split_detect(frame, t, *args, **kwargs):       # only ASG4's detector sees the enhanced picture
            return detect(self._asg_frame if self._asg_frame is not None else frame, t, *args, **kwargs)

        detector.detect = split_detect
        self.threaded_map = threaded_map
        self.mapped = None
        if enable_map:
            self.mapped = RoomMapDrive.for_live(base_pipe, accelerate=False)
            self.mapped.learner.board_cm = board_cm
            if not threaded_map:
                self.mapped.close()
        self.rows: list[tuple] = []
        self.last = None

    def __getattr__(self, name):
        return getattr(self._base_pipe, name)

    def set_latency(self, latency_s: float) -> None:
        self._base_pipe.set_latency(latency_s)

    def latency_s(self):
        return self._base_pipe.latency_s()

    def crop(self, frame):
        return self._base_pipe.crop(frame)

    def step(self, frame, t: float, *, render: bool = True):
        cropped = frame if isinstance(frame, asg_engine.AsgCropped) else self._base_pipe.crop(
            frame.frame if hasattr(frame, "frame") else frame)
        self._enh = self.enhancer.process(cropped.frame)
        self._asg_frame = self._enh.det_frame
        res = self._base_pipe.step(cropped, t, render=False)    # curve lane + guards: demo 9's own wb picture
        if self.mapped is not None:
            latency = self._base_pipe.latency_s()
            if latency is not None and latency != self.mapped.motion.p.latency_s:
                self.mapped.motion.p = replace(self.mapped.motion.p, latency_s=latency)
            line, tier = self.mapped.measure(res)
            if self.threaded_map:
                self.mapped.submit(cropped.frame.copy(), t, line, tier, float(res.command.wheel), float(res.command.speed))
            else:
                self.mapped.observe(cropped.frame, t, line, tier)
                self.mapped._publish()
                self.mapped.issued(t, float(res.command.wheel), float(res.command.speed))
        self.rows.append((round(t, 4), res.command.state, int(res.tier), round(float(res.confidence), 3),
                          res.detection.source, res.curve.source if res.curve is not None else "off",
                          round(self._enh.board_frac, 3), round(self._enh.ms, 2),
                          round(float(res.command.wheel), 1), round(float(res.command.speed), 1)))
        res._demo50 = (self._enh.det_frame, self._enh.board_frac, res.command.state, int(res.tier),
                       res.curve.source if res.curve is not None else "off")
        if render:
            self.render_result(res)
        self.last = res
        return res

    def render_result(self, res) -> None:
        self._base_pipe.render_result(res)
        res.overlay = self._draw(res.overlay, res)

    def redraw(self, frame, prev):
        out = self._base_pipe.redraw(frame, prev)
        return self._draw(out, prev) if prev is not None and hasattr(prev, "_demo50") else out

    def _draw(self, image, res):
        out = self.mapped.draw_overlay(image) if self.mapped is not None else image.copy()
        info = getattr(res, "_demo50", None)
        if info is None:
            return out
        det_frame, board_frac, state, tier, curve_src = info
        col = (35, 125, 55) if state == "TRACKING" else (35, 115, 175) if state == "HOLD" else (40, 55, 185)
        cv2.rectangle(out, (0, 0), (out.shape[1], 22), col, -1)
        cv2.putText(out, f"{LABEL} | {state} T{tier} | curve {curve_src} | board {board_frac * 100:.0f}%",
                    (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        ih, iw, y1 = 76, 152, 210
        if det_frame is not None and y1 + ih < out.shape[0] - 26:
            out[y1:y1 + ih, -160:-8] = cv2.resize(det_frame[150:, :], (iw, ih), interpolation=cv2.INTER_AREA)
            cv2.putText(out, "ASG4 VIEW", (out.shape[1] - 156, y1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def close_and_save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if self.mapped is not None:
            if self.threaded_map:
                self.mapped.close()
            self.mapped.save(folder / "lap_map.json")
        with (folder / "demo50_detection.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "state", "tier", "conf", "source", "curve_source", "board_frac", "enh_ms",
                        "wheel", "speed"])
            w.writerows(self.rows)


def _install_demo9(cfg_path: Path) -> None:
    mg = demo17.load_demo17(str(cfg_path))
    if mg is not None:
        demo17.install(mg)


def run_offline(run_dir: Path, out_dir: Path, *, cfg_path: Path = PROFILE, board_cm=(70.0, 100.0)) -> Path:
    """Replay a recorded run (open loop) through Demo 50."""
    _install_demo9(cfg_path)
    d50 = Demo50Pipeline(asg_engine.make_pipeline(load_config(cfg_path)), board_cm=board_cm, threaded_map=False)
    rows = {int(r["frame"]): (float(r["time"]), int(r["processed"]))
            for r in csv.DictReader((run_dir / "commands.csv").open())}
    cap = cv2.VideoCapture(str(run_dir / "original.mp4"))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in rows and rows[idx][1] == 1:
            d50.step(frame, rows[idx][0], render=False)
        idx += 1
    d50.close_and_save(out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", action="store_true", help="live car: demo 50 detection + demo 9 steering + map 19")
    mode.add_argument("--watch", action="store_true", help="live, no drive commands")
    mode.add_argument("--video", type=Path, help="offline replay of a recorded outputs/run_* folder")
    ap.add_argument("--config", type=Path, default=PROFILE)
    ap.add_argument("--board-cm", type=float, nargs=2, default=[70.0, 100.0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--no-map", action="store_true", help="disable display-only Map 19")
    ap.add_argument("--label", default=LABEL, help="overlay title (demo 51: DEMO 51)")
    args = ap.parse_args()
    globals()["LABEL"] = args.label
    board_cm = (float(args.board_cm[0]), float(args.board_cm[1]))
    if args.video is not None:
        print(f"Demo 50 offline results saved to {run_offline(args.video, args.out, cfg_path=args.config, board_cm=board_cm)}")
        return
    _install_demo9(args.config)
    cfg = load_config(args.config)
    cfg.timing.overlay = False
    d50 = Demo50Pipeline(asg_engine.make_pipeline(cfg), board_cm=board_cm, threaded_map=True, enable_map=not args.no_map)
    orig_factory = asg_engine.make_pipeline
    run_folder = None
    try:
        asg_engine.make_pipeline = lambda _cfg: d50
        print(f"{LABEL} | {args.config.name} | split detection (ASG4 enhanced, curve lane wb) + demo 9 steering + map 19. q / Ctrl+C to stop.")
        run_folder = pipeline.run_live(cfg.video.rtsp_url, cfg, str(args.out), drive=args.drive, record=True)
    finally:
        asg_engine.make_pipeline = orig_factory
        if run_folder is not None:
            d50.close_and_save(run_folder)
            print(f"Demo 50 detection log and map saved in {run_folder}")


if __name__ == "__main__":
    main()
