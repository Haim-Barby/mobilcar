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
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.drive and args.rtsp is None:
        ap.error("--drive works only with --rtsp")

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
    else:
        url = args.rtsp or cfg.video.rtsp_url
        pipeline.run_live(url, cfg, args.out, drive=args.drive, show=not args.no_window,
                          seconds=args.seconds, record=args.record)


if __name__ == "__main__":
    main()
