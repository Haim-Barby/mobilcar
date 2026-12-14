"""Pink Board Demo 200 ROBUST: demo 51 (demo 50 split detection + demo 9 steering + cs_pre_ef_jump) + three guards.

Guards (tools/pink200/guards.py, from the 2026-12-14 research over 50 runs) act only in measured failure cases:
  FreezeGuard  video freeze -> Speed 0 for 0.5 s of fresh frames (no driving on corrupted frames)
  SpinCap      visual gyro: a continuous lock that turned >= 210 deg -> Speed 0, look 0.5 s, then on
  EdgeStop     blind lock + floor in front -> Speed 0 on the board; on only when ASG4 tracks with board ahead
Everything else is demo 51 unchanged (config/universal_pink_prejump.json). Map 19 display only.

Usage:
  Live:     .venv/bin/python tools/pink200/drive.py --drive
  Offline:  .venv/bin/python tools/pink200/drive.py --video outputs/run_20261214_202155 --out /tmp/d200
            (open loop: the recorded car did NOT obey; shows what demo 200 decides on that video)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor/asg4")]

from mobilcar import asg_engine, pipeline  # noqa: E402
from mobilcar.config import load_config  # noqa: E402

from tools.pink50 import drive as d50drive  # noqa: E402
from tools.pink200.guards import Guard200, Guard200Config  # noqa: E402

PROFILE = ROOT / "config/universal_pink_prejump.json"
LABELS = {"freeze": "FREEZE STOP", "spin": "SPIN STOP", "edge": "EDGE STOP", "safe": "SAFE STOP - put the car on the line"}


class Demo200Pipeline(d50drive.Demo50Pipeline):
    def __init__(self, base_pipe, *, guard_cfg: Guard200Config | None = None, **kw):
        super().__init__(base_pipe, **kw)
        self.guard = Guard200(guard_cfg)
        self.grows: list[tuple] = []
        self.teacher: tuple[float, float] | None = None   # offline only: the recorded (wheel, speed) the car really got

    def step(self, frame, t: float, *, render: bool = True):
        raw = frame.frame if hasattr(frame, "frame") else frame
        res = super().step(frame, t, render=False)
        w0, s0 = float(res.command.wheel), float(res.command.speed)
        if self.teacher is not None:                      # offline check: guard sees what the real car did
            w0, s0 = self.teacher
        board = float(self._enh.board_frac)
        w, s, tag = self.guard.apply(raw, t, w0, s0, res.command.state, board)
        if tag:
            res.command.wheel, res.command.speed = w, s
            res.detection.source += "/g200:" + tag
            self._base_pipe._set_history(t, wheel=w, speed=s)    # the delay model replays what is sent
        self.grows.append((round(t, 4), res.command.state, tag, round(self.guard.last_rot, 1), round(board, 3),
                           round(w0, 1), round(s0, 1), round(float(res.command.wheel), 1), round(float(res.command.speed), 1)))
        if render:
            self.render_result(res)
        self.last = res
        return res

    def _draw(self, image, res):
        out = super()._draw(image, res)
        tag = res.detection.source.split("/g200:")[-1] if "/g200:" in res.detection.source else ""
        cv2.rectangle(out, (0, 22), (out.shape[1], 40), (30, 30, 30) if not tag else (0, 0, 200), -1)
        txt = f"DEMO 200 | gyro {self.guard.last_rot:+4.0f} deg | " + (LABELS.get(tag, tag) if tag else "demo 51 driving")
        f = self.guard.fired
        txt += f" | stops: freeze {f['freeze']} spin {f['spin']} edge {f['edge']}"
        cv2.putText(out, txt, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def close_and_save(self, folder: Path) -> None:
        super().close_and_save(folder)
        with (folder / "demo200_guards.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "state", "guard", "gyro_run_deg", "board_frac", "wheel_in", "speed_in", "wheel", "speed"])
            w.writerows(self.grows)


def run_offline(run_dir: Path, out_dir: Path, *, cfg_path: Path = PROFILE, video: bool = False,
                teacher: bool = True) -> Path:
    """Replay of a recorded run: what demo 200 would command on that video (the car did not obey).
    teacher: the guards see the RECORDED wheel / speed (the real car's), so the gyro run matches the video;
    each guard decision is valid up to its first stop in an event (after it the real car went on)."""
    d50drive._install_demo9(cfg_path)
    cfg = load_config(cfg_path)
    p = Demo200Pipeline(asg_engine.make_pipeline(cfg), threaded_map=False, enable_map=False)
    rows = {int(r["frame"]): (float(r["time"]), int(r["processed"]), float(r["wheel"]), float(r["speed"]))
            for r in csv.DictReader((run_dir / "commands.csv").open())}
    cap = cv2.VideoCapture(str(run_dir / "original.mp4"))
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in rows and rows[idx][1] == 1:
            if teacher:
                p.teacher = (rows[idx][2], rows[idx][3])
            res = p.step(frame, rows[idx][0], render=video)
            if video:
                if writer is None:
                    h, w = res.overlay.shape[:2]
                    writer = cv2.VideoWriter(str(out_dir / "demo200_replay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
                writer.write(res.overlay)
        idx += 1
    if writer is not None:
        writer.release()
    p.close_and_save(out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--video", type=Path, help="open-loop replay of a recorded outputs/run_* folder")
    ap.add_argument("--config", type=Path, default=PROFILE)
    ap.add_argument("--board-cm", type=float, nargs=2, default=[70.0, 100.0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--render", action="store_true", help="with --video: also write demo200_replay.mp4")
    args = ap.parse_args()
    d50drive.LABEL = "DEMO 200"
    if args.video is not None:
        print(f"Demo 200 offline results saved to {run_offline(args.video, args.out, cfg_path=args.config, video=args.render)}")
        return
    d50drive._install_demo9(args.config)
    cfg = load_config(args.config)
    cfg.timing.overlay = False
    p = Demo200Pipeline(asg_engine.make_pipeline(cfg), board_cm=(float(args.board_cm[0]), float(args.board_cm[1])),
                        threaded_map=True)
    orig = asg_engine.make_pipeline
    run_folder = None
    try:
        asg_engine.make_pipeline = lambda _cfg: p
        print("DEMO 200 ROBUST | demo 51 + freeze / spin / edge stops. q / Ctrl+C to stop.")
        run_folder = pipeline.run_live(cfg.video.rtsp_url, cfg, str(args.out), drive=args.drive, record=True)
    finally:
        asg_engine.make_pipeline = orig
        if run_folder is not None:
            p.close_and_save(run_folder)
            print(f"Demo 200 guard log saved in {run_folder}/demo200_guards.csv")


if __name__ == "__main__":
    main()
