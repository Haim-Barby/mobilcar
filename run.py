"""mobilcar command line.

Examples:
  python run.py --video my_race.mp4                 # offline: overlay video + CSV
  python run.py --image frame.png                   # one still image
  python run.py --rtsp                              # live, watch only (no driving)
  python run.py --rtsp --drive                      # live, DRIVES THE CAR
  python run.py --rtsp --drive --record             # same, and save the videos (demo)
  python run.py --sim                               # drive the Donkey Car Simulator
  python run.py --sim mini_monaco --seconds 60      # another scene, one minute
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mobilcar.config import load_config  # noqa: E402
from mobilcar import pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="mobilcar - autonomous lane following for the FPV car")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="recorded video file (offline, never drives the car)")
    src.add_argument("--image", help="single image file (offline)")
    src.add_argument("--rtsp", nargs="?", const="", metavar="URL",
                     help="live RTSP stream (default: the car's URL from the config)")
    src.add_argument("--sim", nargs="?", const="", metavar="SCENE",
                     help="drive the Donkey Car Simulator (default scene from the config)")
    src.add_argument("--whiteboard-sim", nargs="?", const="real_whiteboard", metavar="TRACK",
                     help="run the built-in 2D->FPV whiteboard track simulator (real_whiteboard or unseen_chicanes)")
    ap.add_argument("--drive", action="store_true", help="live only: really send commands to the car")
    ap.add_argument("--config", help="config JSON (default: config/default.json)")
    ap.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    ap.add_argument("--show", action="store_true", help="show the overlay window while running a video")
    ap.add_argument("--record", action="store_true",
                    help="also save original.mp4 and overlay.mp4 (e.g. the final demo); commands.csv is always saved")
    ap.add_argument("--no-window", action="store_true", help="live / sim only: do not open a window")
    ap.add_argument("--every", type=int, default=1, help="video only: process every N-th frame")
    ap.add_argument("--max-frames", type=int, help="video only: stop after N frames")
    ap.add_argument("--seconds", type=float, help="live / sim only: stop after N seconds")
    ap.add_argument("--crop", help="image only: x0,y0,x1,y1 crop in pixels")
    ap.add_argument("--map-drive", type=int, choices=(18, 19, 20, 21),
                    help="ASG4 live map mode: 18 displays position; 19 = 18 measured from the room "
                         "(pink board), in its own thread; 20 and 21 assist driving")
    ap.add_argument("--board-cm", type=float, nargs=2, metavar=("WIDTH", "LENGTH"),
                    help="optional approximate board size for map 19, in centimetres")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.board_cm and (args.map_drive != 19 or not all(math.isfinite(x) and x > 0 for x in args.board_cm)):
        ap.error("--board-cm requires --map-drive 19 and two positive dimensions")
    if args.drive and args.rtsp is None:
        ap.error("--drive works only with --rtsp")
    if args.map_drive and (args.rtsp is None or not cfg.asg.enabled):
        ap.error("--map-drive requires --rtsp with an ASG4 profile")
    if args.map_drive in (18, 19, 20, 21):
        from mobilcar import demo17

        guard = demo17.load_demo17(args.config) if args.config else None
        if guard is None and args.map_drive in (18, 19):
            ap.error("Demo 18 requires a Demo 17 config with the mirror guard enabled")
        if guard is not None:                     # demos 18/20/21 on the demo 17 config: same mirror guard
            demo17.install(guard)

    if args.video:
        pipeline.run_video(args.video, cfg, args.out, show=args.show,
                           process_every=max(1, args.every), max_frames=args.max_frames,
                           record=args.record)
    elif args.image:
        crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else None
        out, res = pipeline.run_image(args.image, cfg, str(Path(args.out) / (Path(args.image).stem + "_overlay.png")), crop)
        c = res.command
        print(f"{out}: cue={res.detection.source} Wheel={round(c.wheel)}% Speed={round(c.speed)}%")
    elif args.sim is not None:
        pipeline.run_sim(cfg, args.sim or None, args.out, show=not args.no_window,
                         seconds=args.seconds, record=args.record)
    elif args.whiteboard_sim is not None:
        from mobilcar.whiteboard_sim import run_whiteboard_sim
        res, run_dir = run_whiteboard_sim(
            cfg,
            preset=args.whiteboard_sim,
            max_seconds=args.seconds or 120.0,
            show=not args.no_window,
            record=args.record,
            out_base=args.out,
        )
        print(
            f"Whiteboard Sim [{res.track_name}]: lap_completed={res.lap_completed} "
            f"({res.progress_pct:.1f}%) in {res.elapsed_s:.1f}s | "
            f"off_track={res.off_track_pct:.1f}% mean_err={res.mean_abs_err_px:.1f}px "
            f"mean_dw={res.mean_dwheel:.2f}% jumps>=15={res.jumps_ge_15}"
        )
        if run_dir is not None:
            print(f"Run saved to {run_dir}")
    else:
        url = args.rtsp or cfg.video.rtsp_url
        pipeline.run_live(url, cfg, args.out, drive=args.drive, show=not args.no_window,
                          seconds=args.seconds, record=args.record, map_drive=args.map_drive, board_cm=args.board_cm)


if __name__ == "__main__":
    main()
