"""Demo 10 command line — runs ONLY the new Demo 10 algorithm (src/mobilcar/demo10.py).

Examples:
  .venv/bin/python archive/run_demo10.py --rtsp --drive --record              # live real car (Demo 10)
  .venv/bin/python archive/run_demo10.py --rtsp --record                      # watch-only (no commands sent)
  .venv/bin/python archive/run_demo10.py --video outputs/run_.../original.mp4 --record
  .venv/bin/python archive/run_demo10.py --sim-board --seconds 55 --record    # ASG4_OOP simulator
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar.demo10 import Demo10Config, Demo10Pipeline, load_demo10_config  # noqa: E402
from mobilcar.pipeline import (  # noqa: E402
    FrameReader,
    _STOP_SIGNALS,
    _raise_interrupt,
    _say,
    _set_handlers,
    _show,
)
from mobilcar.recorder import AsyncRecorderWriter, Recorder, make_run_dir  # noqa: E402
from mobilcar.timing import StreamCounters, TimingLog  # noqa: E402

DEFAULT_DEMO10_CONFIG = ROOT / "config" / "archive" / "demo10_real_car.json"


def run_video_demo10(
    path: str,
    cfg,
    d10: Demo10Config,
    out_base: str = "outputs",
    show: bool = False,
    process_every: int = 1,
    max_frames: int | None = None,
    record: bool = False,
) -> Path:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    run_dir = make_run_dir(out_base)
    rec = Recorder(run_dir, fps, save_original=record, save_overlay=record)
    pipe = Demo10Pipeline(cfg, d10)
    index = 0
    try:
        while max_frames is None or index < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = index / fps
            # Support already-cropped original.mp4 (640x164) as well as full 640x360 video
            if frame.shape[0] < cfg.video.work_height and frame.shape[1] == cfg.video.work_width:
                from mobilcar.pipeline import Cropped
                c = Cropped(frame, pipe.y0)
            else:
                c = pipe.crop(frame)
            rec.write_original(c.frame)
            if index % process_every == 0:
                res = pipe.step(c, t, render=(record or show))
                over, processed = res.overlay if (record or show) else None, True
            else:
                over = pipe.redraw(c) if (record or show) else None
                processed = False
            cmd = pipe.last.command
            rec.log(t, index, cmd.wheel, cmd.speed, processed)
            if over is not None:
                rec.write_overlay(over)
            if show and over is not None and not _show("Demo 10 (q = quit)", over):
                break
            index += 1
    finally:
        cap.release()
        rec.close()
        if show:
            cv2.destroyAllWindows()
    print(f"[Demo 10] Processed {index} frames -> {run_dir}")
    return run_dir


def run_live_demo10(
    url: str,
    cfg,
    d10: Demo10Config,
    out_base: str = "outputs",
    drive: bool = False,
    show: bool = True,
    seconds: float | None = None,
    record: bool = False,
) -> Path:
    run_dir = make_run_dir(out_base)
    rec = Recorder(run_dir, cfg.video.live_fps, save_original=record, save_overlay=record)
    counters = StreamCounters()
    tcfg = cfg.timing
    timing = TimingLog(run_dir, tcfg, counters) if tcfg.enabled else None
    lean = cfg.live.lean
    writer = None
    if lean and record:
        writer = AsyncRecorderWriter(rec, cfg.live.record_queue, counters)
        writer.start()
    birdseye_was = cfg.overlay.show_birdseye
    if lean and cfg.live.hide_birdseye:
        cfg.overlay.show_birdseye = False
    link = None
    if drive:
        from mobilcar.car_link import CarLink
        link = CarLink(cfg.car)
        link.start()
        print("DEMO 10 DRIVE MODE: sending commands. Press q / Ctrl+C to stop.")
    else:
        print("DEMO 10 Watch-only mode: no commands sent (add --drive to drive).")

    pipe = Demo10Pipeline(cfg, d10)
    is_moving = (lambda: link.speed > 0.0) if link is not None else None
    reader = FrameReader(
        url, cfg, rec, pipe,
        on_frame=link.frame_received if link else None,
        write_original=writer.put_original if writer else None,
        counters=counters, timing=timing, is_moving=is_moving,
    )
    reader.start()
    wheel, speed = 50.0, 0.0
    t_start = time.monotonic()
    saved_handlers = _set_handlers({s: _raise_interrupt for s in _STOP_SIGNALS if s != signal.SIGINT})
    try:
        while seconds is None or time.monotonic() - t_start < seconds:
            latest, pending = reader.take()
            if latest is None:
                time.sleep(0.002)
                continue
            t_take = time.perf_counter() if timing else 0.0
            idx, t, frame = latest
            prev = pipe.last
            res = pipe.step(frame, t, render=False)
            t_step = time.perf_counter() if timing else 0.0
            if link:
                link.set_command(res.command.wheel, res.command.speed)
            t_cmd = time.perf_counter() if timing else 0.0
            if show or record:
                pipe.render_result(res)
            for p_idx, p_t, p_c in pending:
                if p_idx == idx:
                    wheel, speed = res.command.wheel, res.command.speed
                    rec.log(p_t, p_idx, wheel, speed, True)
                    if record:
                        if writer:
                            writer.put_overlay(res.overlay)
                        else:
                            rec.write_overlay(res.overlay)
                else:
                    rec.log(p_t, p_idx, wheel, speed, False)
                    if record:
                        if writer:
                            writer.put_redraw(pipe.redraw, p_c, prev)
                        else:
                            rec.write_overlay(pipe.redraw(p_c, prev))
            keep_going = True
            if show:
                shown = res.overlay
                if timing and tcfg.overlay:
                    shown = shown.copy()
                    cv2.putText(
                        shown,
                        f"in {timing.fps_in():.0f} / proc {timing.fps_proc():.0f} fps  lat {timing.last_total_ms():.0f} ms",
                        (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
                    )
                keep_going = _show("Demo 10 LIVE (q = quit)", shown)
            if timing:
                arrived = reader.pop_arrival(idx)
                for p_idx, _, _ in pending:
                    if p_idx != idx:
                        reader.pop_arrival(p_idx)
                t_arrive, reader_ms = arrived if arrived else (t_take, 0.0)
                timing.log(
                    idx, t_arrive, t_take, t_step, t_cmd if link else t_step,
                    time.perf_counter(), reader_ms, len(pending) - 1,
                )
            if not keep_going:
                break
    except KeyboardInterrupt:
        pass
    finally:
        _set_handlers(signal.SIG_IGN)
        if record:
            _say("Saving Demo 10 run - please wait...")
        reader.running = False
        if link:
            link.stop()
        reader.join(timeout=2.0)
        if writer:
            writer.close()
        fps = reader.measured_fps()
        if fps:
            rec.fps = round(fps, 2)
        rec.close()
        cfg.overlay.show_birdseye = birdseye_was
        if timing:
            timing.close()
        if show:
            cv2.destroyAllWindows()
        _set_handlers(saved_handlers)
    print(f"[Demo 10] Run saved to {run_dir}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Demo 10 — Standalone Metric 3-Tier Lane-Keeping Algorithm")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="recorded video file (offline, never drives the car)")
    src.add_argument("--rtsp", nargs="?", const="", metavar="URL", help="live RTSP stream")
    src.add_argument("--sim-board", nargs="?", const="x_home", metavar="TRACK",
                     help="run Demo 10 in the ASG4_OOP real-board simulator (default: x_home)")
    ap.add_argument("--drive", action="store_true", help="live only: really send UDP commands to the car")
    ap.add_argument("--config", default=str(DEFAULT_DEMO10_CONFIG), help="Demo 10 config JSON")
    ap.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    ap.add_argument("--show", action="store_true", help="show overlay window for offline video")
    ap.add_argument("--record", action="store_true", help="save original.mp4 and overlay.mp4")
    ap.add_argument("--no-window", action="store_true", help="live only: no preview window")
    ap.add_argument("--every", type=int, default=1, help="video only: process every N-th frame")
    ap.add_argument("--max-frames", type=int, help="video only: stop after N frames")
    ap.add_argument("--seconds", type=float, help="live / sim: stop after N seconds")
    ap.add_argument("--seed", type=int, default=0, help="sim-board only: RNG seed")
    args = ap.parse_args()

    cfg, d10 = load_demo10_config(args.config)
    if args.drive and args.rtsp is None:
        ap.error("--drive works only with --rtsp")

    if args.video:
        run_video_demo10(
            args.video, cfg, d10, args.out, show=args.show,
            process_every=max(1, args.every), max_frames=args.max_frames, record=args.record,
        )
    elif args.sim_board is not None:
        sys.path.insert(0, str(ROOT / "tools"))
        from sim_demo10 import run_one
        import json
        r = run_one(
            args.config, seed=args.seed, seconds=args.seconds or 55.0,
            track_id=args.sim_board, out=Path(args.out) / "sim_demo10", video=args.record,
        )
        print(json.dumps(r, indent=2))
    else:
        url = args.rtsp or cfg.video.rtsp_url
        run_live_demo10(
            url, cfg, d10, args.out, drive=args.drive, show=not args.no_window,
            seconds=args.seconds, record=args.record,
        )


if __name__ == "__main__":
    main()
