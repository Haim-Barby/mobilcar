"""Replay Map 19 from the camera and issued commands. Never connects to the car.

Example: .venv/bin/python tools/replay_room_map.py outputs/run_20261213_152317 --board-cm 70 100
Use --drop-burst 3 to discard the last three frames of each 50-frame block.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar import demo17
from mobilcar.asg_engine import make_pipeline
from mobilcar.config import load_config
from mobilcar.room_map import RoomMapDrive


def replay(run, cfg, board_cm, drop, out):
    pipe = make_pipeline(load_config(cfg))
    drive = RoomMapDrive.for_live(pipe, accelerate=False)
    drive.close()  # run synchronously, so disk and CPU speed cannot change the result
    drive.learner.board_cm = board_cm
    video = cv2.VideoCapture(str(run / "original.mp4"))
    try:
        with (run / "commands.csv").open() as f:
            for i, row in enumerate(csv.DictReader(f)):
                ok, frame = video.read()
                if not ok or int(row["frame"]) != i:
                    raise ValueError(f"Missing or misaligned video frame {i} in {run}")
                if not int(row["processed"]) or i % 50 >= 50 - drop:
                    continue
                t = float(row["time"])
                result = pipe.step(frame, t, render=False)
                line, tier = drive.measure(result)
                drive.observe(result.frame, t, line, tier)
                drive.issued(t, float(row["wheel"]), float(row["speed"]))
                if drive.learner.centerline is not None:
                    break
    finally:
        video.release()
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{run.name}_drop{drop}.json"
    drive.save(target)
    report = drive.report()
    print(target, report["map_status"], report["map_closed_at_s"], report["measured_coverage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, default=ROOT / "config/universal_pink.json")
    parser.add_argument("--board-cm", type=float, nargs=2)
    parser.add_argument("--drop-burst", type=int, choices=range(50), default=0, metavar="N")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/room_replay")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    demo17.install(demo17.load_demo17(str(args.config)))
    for folder in args.runs:
        replay(folder, args.config, args.board_cm, args.drop_burst, args.out)
