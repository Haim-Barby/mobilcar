"""Pink Board Demo 100 FINAL: Split Detection + Edge Shield + Curve Rescue + On-Board Deadlock Breaker + Map 19.

Completely self-contained under tools/pink100/ — zero edits to any existing demo (demo1..demo50),
config file, or core driving/detection module.

Architecture (built directly from forensic analysis of Demo 30 run 17:27 and Demo 50 run 19:44):
  1. Split Detection (Demo 50 proven win):
     - ASG4 (`LaneDetector`) sees our shadow-invariant pink->white-paper image (high Tier 0, 99.5% fewer
       off-board false positives on floor cracks, standing whiteboards, and shoes).
     - `CurveLane` sees Demo 9's Adaptive WB image (retains ~39% `center` dash chains and 93% visibility).
  2. Demo 9 Anchor steering & guards (`config/universal_pink_anchor.json`) unchanged during normal TRACKING.
  3. Demo 100 Safety Layer (`tools/pink100/guards.py`, active ONLY during blind HOLD / on-board LOST):
     - EdgeShield (`/edge`): prevents a blind HOLD from steering off an empty board edge while the pink board
       is clearly on the opposite side (fixes Demo 30's 54.2 s exit and Demo 50's 29.8 s exit).
     - CurveHoldRescue (`/cresc`): flips a stale HOLD when CurveLane casts >= 2 anchored opposite-side votes
       within 0.35 s and the pink board continues on that side (fixes left-U -> right-hump stale HOLDs).
     - LostDeadlockBreaker (`/unstick`): breaks ASG4's 2.0 s `tier3/stop` deadlock when safely ON the pink board
       (`board_frac >= 45%`), creeping slowly toward the board/lane until ASG4 re-locks `tier0`, while staying
       hard-stopped (`Speed = 0`) whenever off-board.
  4. Map 19 (`RoomMapDrive`) display-only room map in its own background thread (`--board-cm 70 100`).

Usage:
  Live driving:  .venv/bin/python tools/pink100/drive.py --drive --config config/universal_pink_anchor.json --board-cm 70 100
  Watch-only:    .venv/bin/python tools/pink100/drive.py --watch --config config/universal_pink_anchor.json --board-cm 70 100
  Offline check: .venv/bin/python tools/pink100/drive.py --video outputs/run_20261214_194429 --out /tmp/d100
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

from tools.pink100.enhancer import EnhanceResult, PinkBoardEnhancer  # noqa: E402
from tools.pink100.guards import Demo100SafetyLayer, GuardConfig  # noqa: E402

PROFILE = ROOT / "config/universal_pink_anchor.json"


class Demo100Pipeline:
    """Split-detection Demo 9 pipeline + Demo 100 safety/recovery guards + display-only Map 19."""

    def __init__(
        self,
        base_pipe: asg_engine.AsgPipeline,
        *,
        enhancer: PinkBoardEnhancer | None = None,
        guard_cfg: GuardConfig | None = None,
        board_cm: tuple[float, float] | None = (70.0, 100.0),
        threaded_map: bool = True,
        enable_map: bool = True,
        show_asg_inset: bool = True,
    ):
        self._base_pipe = base_pipe
        self.enhancer = enhancer or PinkBoardEnhancer()
        self.guards = Demo100SafetyLayer(guard_cfg)
        self._asg_frame: np.ndarray | None = None
        self._enh: EnhanceResult | None = None
        self.show_asg_inset = show_asg_inset

        # Split detection: only ASG4's LaneDetector receives the shadow-invariant white-paper frame;
        # CurveLane keeps Demo 9's Adaptive WB view (maximum dash-chain visibility).
        detector = base_pipe.inner.detector
        orig_detect = detector.detect

        def split_detect(frame, *args, **kwargs):
            return orig_detect(self._asg_frame if self._asg_frame is not None else frame, *args, **kwargs)

        detector.detect = split_detect

        self.threaded_map = threaded_map
        self.mapped: RoomMapDrive | None = None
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

    def latency_s(self) -> float | None:
        return self._base_pipe.latency_s()

    def crop(self, frame):
        return self._base_pipe.crop(frame)

    def step(self, frame, t: float, *, render: bool = True):
        cropped = frame if isinstance(frame, asg_engine.AsgCropped) else self._base_pipe.crop(
            frame.frame if hasattr(frame, "frame") else frame
        )
        orig_frame = cropped.frame

        # 1) Enhance raw pink frame for ASG4 + measure pink-board geometry (L / R / top / bot)
        enh = self.enhancer.process(orig_frame)
        self._enh = enh
        self._asg_frame = enh.det_frame

        # 2) Run split-detection Demo 9 pipeline (ASG4 <- enh.det_frame, CurveLane <- Demo 9 WB)
        res = self._base_pipe.step(cropped, t, render=False)
        base_wheel = float(res.command.wheel)
        base_speed = float(res.command.speed)

        # 3) Apply Demo 100 Safety Layer (active ONLY on blind HOLD or on-board LOST)
        gout = self.guards.apply(
            t=t,
            wheel=base_wheel,
            speed=base_speed,
            state=res.command.state,
            enh=enh,
            cr=res.curve,
        )
        if gout.changed:
            res.command = replace(res.command, wheel=gout.wheel, speed=gout.speed, state=gout.state)
            self._base_pipe._set_history(t, wheel=gout.wheel, speed=gout.speed)
            self._base_pipe._last_wheel = gout.wheel
        if gout.tag:
            res.detection.source += "/" + gout.tag

        # 4) Feed display-only Map 19 with actual issued commands & real pink frame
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
            gout.tag,
            round(enh.board_frac, 3),
            round(enh.brd_left, 3),
            round(enh.brd_right, 3),
            round(enh.brd_top, 3),
            round(enh.ms, 2),
            round(base_wheel, 1),
            round(base_speed, 1),
            round(float(res.command.wheel), 1),
            round(float(res.command.speed), 1),
        ))

        res._demo100 = (
            enh.det_frame,
            enh.board_frac,
            enh.brd_left,
            enh.brd_right,
            res.command.state,
            int(res.tier),
            curve_src,
            gout.tag,
        )
        if render:
            self.render_result(res)
        self.last = res
        return res

    def render_result(self, res) -> None:
        self._base_pipe.render_result(res)
        res.overlay = self._draw(res.overlay, res)

    def redraw(self, frame, prev):
        out = self._base_pipe.redraw(frame, prev)
        return self._draw(out, prev) if prev is not None and hasattr(prev, "_demo100") else out

    def _draw(self, image: np.ndarray, res) -> np.ndarray:
        out = self.mapped.draw_overlay(image) if self.mapped is not None else image.copy()
        info = getattr(res, "_demo100", None)
        if info is None:
            return out
        det_frame, board_frac, brd_l, brd_r, state, tier, curve_src, gtag = info

        if gtag == "edge":
            col = (20, 110, 225)     # vivid amber-orange: EdgeShield active
        elif gtag == "cresc":
            col = (180, 95, 25)      # crisp blue: CurveHoldRescue active
        elif gtag == "unstick":
            col = (170, 55, 165)     # purple: On-board deadlock recovery creep
        elif state == "TRACKING":
            col = (35, 125, 55)      # green: normal tracking
        elif state == "HOLD":
            col = (35, 115, 175)     # brown-orange: blind HOLD
        else:
            col = (40, 55, 185)      # red: off-board LOST stop

        tag_txt = f" | GUARD:{gtag.upper()}" if gtag else ""
        hdr = (
            f"DEMO 100 | {state} T{tier} | cr:{curve_src} | "
            f"brd L{brd_l * 100:.0f} R{brd_r * 100:.0f} B{board_frac * 100:.0f}%{tag_txt}"
        )
        cv2.rectangle(out, (0, 0), (out.shape[1], 22), col, -1)
        cv2.putText(out, hdr, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        if self.show_asg_inset and det_frame is not None:
            ih, iw = 76, 152
            y1 = 210 if self.mapped is not None else 83
            if y1 + ih < out.shape[0] - 26:
                out[y1:y1 + ih, -160:-8] = cv2.resize(det_frame[150:, :], (iw, ih), interpolation=cv2.INTER_AREA)
                cv2.rectangle(out, (out.shape[1] - 160, y1), (out.shape[1] - 8, y1 + ih), (210, 210, 210), 1)
                cv2.putText(out, "ASG4 VIEW", (out.shape[1] - 156, y1 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (25, 25, 25), 2, cv2.LINE_AA)
                cv2.putText(out, "ASG4 VIEW", (out.shape[1] - 156, y1 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def close_and_save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if self.mapped is not None:
            if self.threaded_map:
                self.mapped.close()
            self.mapped.save(folder / "lap_map.json")
        with (folder / "demo100_telemetry.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "time", "state", "tier", "conf", "source", "curve_source", "guard",
                "board_frac", "brd_left", "brd_right", "brd_top", "enh_ms",
                "base_wheel", "base_speed", "out_wheel", "out_speed",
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
) -> Path:
    """Replay a recorded run synchronously through Demo 100."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _install_demo9(cfg_path)
    d100 = Demo100Pipeline(
        asg_engine.make_pipeline(load_config(cfg_path)),
        board_cm=board_cm,
        threaded_map=False,
    )
    rows = {
        int(r["frame"]): (float(r["time"]), int(r["processed"]))
        for r in csv.DictReader((run_dir / "commands.csv").open())
    }
    cap = cv2.VideoCapture(str(run_dir / "original.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    if render_overlay:
        writer = cv2.VideoWriter(str(out_dir / "overlay_demo100.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in rows and rows[idx][1] == 1:
            res = d100.step(frame, rows[idx][0], render=render_overlay)
            if writer is not None:
                writer.write(res.overlay)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    d100.close_and_save(out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", action="store_true", help="Live car: Demo 100 final pink-board stack + Map 19")
    mode.add_argument("--watch", action="store_true", help="Live watch-only (no UDP drive commands sent)")
    mode.add_argument("--video", type=Path, help="Offline replay on a recorded outputs/run_* folder")
    ap.add_argument("--config", type=Path, default=PROFILE)
    ap.add_argument("--board-cm", type=float, nargs=2, default=[70.0, 100.0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--no-map", action="store_true", help="Disable display-only Map 19 background thread")
    ap.add_argument("--render", action="store_true", help="Offline --video mode: also write overlay_demo100.mp4")
    args = ap.parse_args()

    board_cm = (float(args.board_cm[0]), float(args.board_cm[1])) if args.board_cm else None

    if args.video is not None:
        out = run_offline(args.video, args.out, cfg_path=args.config, board_cm=board_cm, render_overlay=args.render)
        print(f"Demo 100 offline results saved to {out}")
        return

    _install_demo9(args.config)
    cfg = load_config(args.config)
    cfg.timing.overlay = False  # Keep top HUD bar clean for Demo 100
    d100 = Demo100Pipeline(
        asg_engine.make_pipeline(cfg),
        board_cm=board_cm,
        threaded_map=True,
        enable_map=not args.no_map,
    )
    orig_factory = asg_engine.make_pipeline
    run_folder = None
    try:
        asg_engine.make_pipeline = lambda _cfg: d100
        print("DEMO 100 FINAL | Split Detection + EdgeShield + CurveRescue + Unstick + Map 19. q / Ctrl+C to stop.")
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
            d100.close_and_save(run_folder)
            print(f"Demo 100 telemetry & map saved in {run_folder}")


if __name__ == "__main__":
    main()
