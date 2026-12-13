"""Offline benchmark of the LIVE loop on a recorded course video (no car, no UDP).

The video is fed through the real run_live() by a paced fake capture (the
decode happens on the reader thread, like the stream's decode would). The
timing log (timing.enabled) only measures; the compared setting is live.lean.

  python tools/bench_live.py --video V.mp4 --frames 300 --fps 20 --record --lean --timing --out outdir
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from mobilcar import pipeline  # noqa: E402
from mobilcar.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=float, default=20.0, help="pace of the fake stream")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--lean", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg.video.reconnect_delay_s = 0.05
    cfg.live.lean = a.lean
    cfg.timing.enabled = a.timing
    marks = {}
    RealCap = cv2.VideoCapture

    class PacedCap:
        n_open = 0

        def __init__(self, url):
            PacedCap.n_open += 1
            self.first = PacedCap.n_open == 1
            self.cap = RealCap(a.video) if self.first else None
            self.i = 0
            self.t_next = None

        def set(self, *x):
            return True

        def isOpened(self):
            return self.first

        def read(self):
            if self.i >= a.frames:
                marks.setdefault("end", (time.perf_counter(), time.process_time()))
                return False, None
            now = time.perf_counter()
            if self.t_next is None:
                self.t_next = now
                marks["start"] = (now, time.process_time())
            if self.t_next > now:
                time.sleep(self.t_next - now)
            self.t_next += 1.0 / a.fps
            ok, f = self.cap.read()
            self.i += 1
            return ok, f

        def release(self):
            pass

    pipeline.cv2.VideoCapture = PacedCap
    t0 = time.perf_counter()
    run_dir = pipeline.run_live("bench://", cfg, a.out, show=False, seconds=a.frames / a.fps + 0.6,
                                record=a.record)
    wall_total = time.perf_counter() - t0
    pipeline.cv2.VideoCapture = RealCap
    (w0, c0), (w1, c1) = marks["start"], marks["end"]
    res = {"fps": a.fps, "frames": a.frames, "record": a.record, "lean": a.lean, "timing": a.timing,
           "stream_window_s": round(w1 - w0, 2),
           "cpu_pct_of_one_core": round(100.0 * (c1 - c0) / (w1 - w0), 1),
           "wall_total_s": round(wall_total, 2)}
    rows = (run_dir / "commands.csv").read_text().splitlines()[1:]
    res["csv_rows"] = len(rows)
    res["csv_processed"] = sum(1 for r in rows if r.endswith(",1"))
    res["csv_skipped"] = sum(1 for r in rows if r.endswith(",0"))
    if (run_dir / "timing_summary.json").exists():
        res["timing"] = json.loads((run_dir / "timing_summary.json").read_text())
    if a.record:
        for n in ("original.mp4", "overlay.mp4"):
            c = RealCap(str(run_dir / n))
            k = 0
            while c.read()[0]:
                k += 1
            res[n + "_frames"] = k
    print(json.dumps(res))


if __name__ == "__main__":
    main()
