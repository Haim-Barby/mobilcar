"""Recover a run whose saving was interrupted (only .original.raw / .overlay.raw in the folder).

The recorder spools raw BGR frames (work_width x crop height, 3 bytes per pixel) and
turns them into mp4 only when the run closes. If the process was killed before that,
this tool writes original.mp4 / overlay.mp4 from the raw files.

usage: python tools/recover_run.py outputs/run_YYYYMMDD_HHMMSS [--config CONFIG.json] [--fps 25]
       python tools/recover_run.py --all          (every run folder under outputs/ that still has .raw files)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.config import load_config          # noqa: E402
from mobilcar.pipeline import LanePipeline       # noqa: E402


def frame_shape(config: str | None) -> tuple[int, int]:
    cfg = load_config(config)
    pipe = LanePipeline(cfg)
    return cfg.video.work_width, cfg.video.work_height - pipe.y0


def recover(run_dir: Path, width: int, height: int, fps: float, keep_raw: bool) -> None:
    size = width * height * 3
    for name in ("original", "overlay"):
        raw = run_dir / f".{name}.raw"
        if not raw.exists():
            continue
        n_bytes = raw.stat().st_size
        if n_bytes % size:
            print(f"{raw}: {n_bytes} bytes is not a whole number of {width}x{height} frames "
                  f"- pass the --config the run used")
            continue
        out = run_dir / f"{name}.mp4"
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height + height % 2))
        with open(raw, "rb") as f:
            for _ in range(n_bytes // size):
                frame = np.frombuffer(f.read(size), np.uint8).reshape(height, width, 3)
                if height % 2:
                    frame = cv2.resize(frame, (width, height + 1), interpolation=cv2.INTER_LINEAR)
                wr.write(frame)
        wr.release()
        print(f"{out}: {n_bytes // size} frames")
        if not keep_raw:
            raw.unlink()
    csv = run_dir / "commands.csv"
    if csv.exists() and csv.stat().st_size == 0:
        print(f"{csv} is empty: the commands of this run were not saved (fixed for new runs)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--all", action="store_true", help="every outputs/run_* folder with .raw files")
    ap.add_argument("--config", help="config the run used (frame size); default config/default.json")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--keep-raw", action="store_true", help="do not delete the .raw files afterwards")
    a = ap.parse_args()
    width, height = frame_shape(a.config)
    if a.all:
        dirs = sorted(d for d in Path("outputs").glob("run_*") if any(d.glob(".*.raw")))
    elif a.run_dir:
        dirs = [Path(a.run_dir)]
    else:
        ap.error("give a run folder or --all")
    for d in dirs:
        recover(d, width, height, a.fps, a.keep_raw)


if __name__ == "__main__":
    main()
