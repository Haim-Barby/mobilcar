"""Run the pipeline on a recorded FPV video (Gate 2a), through `VideoFileCar`.

    python -m app.run_video data/raw/sample_fpv.mp4 [--out races/<id>] [--pd-config file.yaml]
        [--controller pd|pp] [--pp-config file.yaml]

Per frame: detector (with the filter's prior) -> alpha-beta filter -> controller
-> overlay -> recorder. The controller is the image-space PD (default, Gate 2a) or,
with --controller pp, Pure Pursuit on the BEV state with automatic fallback to PD
while the BEV sanity check fails (app/control/selector.py). Writes original.mp4 (a copy of the source), overlay.mp4, telemetry.csv
(time,frame,wheel,speed; one row per source frame), debug.csv and summary.json.
Timestamps are the source's per-frame times (the recordings are variable frame rate).

`drive()` is the generic CarInterface loop (also used by app/run_sim.py).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

from app.car_interface import CarInterface, VideoFileCar
from app.control.pd_image import PDImageConfig
from app.control.pure_pursuit import PurePursuitConfig
from app.pipeline import Pipeline, StepResult, debug_row  # noqa: F401  (re-exported for old imports)
from app.telemetry.overlay import draw_overlay
from app.telemetry.recorder import RaceRecorder

BEV_DEBUG = ("ms_bev", "ctrl", "trust", "bev_ok", "bev_angle", "bev_width_change", "bev_width_err",
             "bev_lateral_err", "bev_heading_err", "bev_kappa_far")


def drive(car: CarInterface, pipe: Pipeline, rec: RaceRecorder | None, *, overlay: bool = True,
          write_original: bool = True, on_frame: Callable | None = None,
          info: Callable | None = None, show: bool = False) -> int:
    """CarInterface loop: frame -> pipeline -> command (+ overlay + recorder). Returns frames.
    `on_frame(i, t, r)` runs after each step (the sim uses it for its extra debug columns).
    `info(r, extra)` -> dict for the demo overlay (see draw_overlay). `show`: live window paced
    to the frame times (real time); q or Esc stops the run."""
    import cv2

    dc = pipe.det_cfg
    y_top = dc.scan_top * dc.proc_h
    n = 0
    wall0 = t0 = None
    while (f := car.get_frame()) is not None:
        frame, t, i = f
        take_reset = getattr(car, "take_reset", None)     # SimCar: the car was put back on the road
        if take_reset is not None and take_reset():
            pipe.reset()
        r = pipe.step(frame, t)
        car.set_control(r.cmd.wheel, r.cmd.speed)
        extra = on_frame(i, t, r) if on_frame is not None else None
        ovl = None
        if (rec is not None and overlay) or show:
            ovl = draw_overlay(frame, r.state, r.cmd.wheel, r.cmd.speed, (dc.proc_w, dc.proc_h), y_top,
                               {"det": r.ms["det"], "all": r.ms["total"]}, copy=write_original or show,
                               info=info(r, extra) if info is not None else None)
        if rec is not None:
            d = debug_row(r)
            if extra:
                d.update(extra)
            rec.write(i, t, r.cmd.wheel, r.cmd.speed, original=frame if write_original else None,
                      overlay=ovl if overlay else None, debug=d)
        n += 1
        if show:
            if wall0 is None:
                wall0, t0 = time.perf_counter(), t
            wait = (t - t0) - (time.perf_counter() - wall0)
            cv2.imshow("Amazing Race (q = quit)", ovl)
            if cv2.waitKey(max(1, int(wait * 1000))) & 0xFF in (ord("q"), 27):
                break
    if show:
        cv2.destroyAllWindows()
    return n


def run(src: Path, out: Path, pd_cfg: PDImageConfig | None = None, max_frames: int | None = None,
        overlay: bool = True, controller: str = "pd", pp_cfg: PurePursuitConfig | None = None) -> dict:
    car = VideoFileCar(src, max_frames)
    pipe = Pipeline(pd_cfg=pd_cfg, controller=controller, pp_cfg=pp_cfg)
    wall = time.perf_counter()
    # whole video: original.mp4 is a byte copy of the source; a cut is re-encoded
    rec = RaceRecorder(out, car.fps, car.size, original_src=src if max_frames is None else None,
                       write_overlay=overlay, debug_extra=BEV_DEBUG if controller == "pp" else ())
    try:
        drive(car, pipe, rec, overlay=overlay, write_original=max_frames is not None)
    finally:
        car.stop()
        summary = rec.close({"mode": "video", "source": src.name,
                             "controller": "pd_image" if controller == "pd" else "pure_pursuit+pd_fallback",
                             "source_fps_nominal": round(car.fps, 3),
                             "wall_s": round(time.perf_counter() - wall, 2)})
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, help="output folder (default races/video_<stem>)")
    ap.add_argument("--pd-config", type=Path, help="YAML with PDImageConfig overrides")
    ap.add_argument("--controller", choices=("pd", "pp"), default="pd",
                    help="pd = image-space PD (Gate 2a); pp = Pure Pursuit on BEV, PD fallback")
    ap.add_argument("--pp-config", type=Path, help="YAML with PurePursuitConfig overrides")
    ap.add_argument("--max-frames", type=int, help="stop early (original.mp4 is then re-encoded)")
    ap.add_argument("--no-overlay", action="store_true", help="skip overlay.mp4 (timing runs)")
    a = ap.parse_args()
    out = a.out or Path("races") / f"video_{a.video.stem}"
    pd_cfg = PDImageConfig.from_yaml(a.pd_config) if a.pd_config else None
    pp_cfg = PurePursuitConfig.from_yaml(a.pp_config) if a.pp_config else None
    s = run(a.video, out, pd_cfg, a.max_frames, overlay=not a.no_overlay, controller=a.controller,
            pp_cfg=pp_cfg)
    print(f"{out}: {s['frames']} frames, {s['duration_s']} s, proc p50 {s['proc_ms_p50']} ms "
          f"p95 {s['proc_ms_p95']} ms, tiers {s['tier_counts']}, wall {s['wall_s']} s")


if __name__ == "__main__":
    main()
