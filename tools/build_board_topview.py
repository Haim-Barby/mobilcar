"""Top-down board picture from what the car drove on the board, car camera only (src/mobilcar/board_topview.py).

usage: .venv/bin/python tools/build_board_topview.py RUN_DIR [--lap START_S END_S]

Reads RUN_DIR/original.mp4 and RUN_DIR/commands.csv (the real time of every frame). The run is split into
stretches on the board: an exit or a video freeze of more than 0.5 s (UDP reconnect) ends a stretch, so two
places on the board are never joined. Every stretch is searched for laps that return to their first view after
~360 deg; the drawn lap is a clean one of typical length (2.6-3.6 m, nearest the median), not a lap with a detour.
No closed lap anywhere: the longest stretch is drawn as driven (partial). Writes RUN_DIR/board_topview.png and
board_topview.json (closed or not, path, real times, board size). Less than 2 s on the board: says so, exit code 0.
--lap START_S END_S (real seconds, as printed) only for debugging (skips the board scan).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar import board_topview  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--lap", type=float, nargs=2, metavar=("START_S", "END_S"), help="debug: use this lap")
    a = ap.parse_args()
    video = a.run_dir / "original.mp4"
    if not video.exists():
        print(f"Board top view: no {video} - nothing to do.")
        return 0
    print(f"Board top view: reading {video} ...", flush=True)
    lap = None
    if a.lap is not None:                                    # real seconds -> frames (commands.csv), else 25 fps
        import cv2
        import numpy as np
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        times = board_topview.frame_times(a.run_dir, n)
        if times is None:
            lap = (int(round(a.lap[0] * 25)), int(round(a.lap[1] * 25)))
        else:
            lap = tuple(int(min(np.searchsorted(times, x), n - 1)) for x in a.lap)
    try:
        out = board_topview.build(a.run_dir, lap=lap, log=lambda s: print("  " + s, flush=True))
    except Exception as e:                                   # never fail the launcher after a drive
        print(f"Board top view: could not build the picture ({type(e).__name__}: {e}).")
        return 0
    if out.get("status") != "ok":
        print(f"Board top view: {out.get('message', 'nothing to draw')} - no picture. ({out.get('seconds', 0)} s)")
        return 0
    size = (f"board {out['board_width_cm']} x {out['board_length_cm']} cm" if out["board_width_cm"] else "board size unknown")
    print(f"Board top view: {out['start_s']}-{out['end_s']} s on the board, "
          f"{'CLOSED lap' if out['closed'] else 'partial (not closed)'}, path {out['path_m']} m, {size}"
          f"{'' if out['board_size_reliable'] else ' (not reliable)'} - {out['seconds']} s")
    print(f"  saved {a.run_dir / 'board_topview.png'} and board_topview.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
