"""Offline replay of a recorded run (original.mp4 is the already-cropped frame, as saved by the recorder)
through detector + controller, using the CSV timestamps. Open loop (the video does not react).
usage: python tools/replay_run.py ORIGINAL.mp4 COMMANDS.csv CONFIG.json OUT.csv [--set section.key=value ...]"""
import argparse, csv, sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.config import load_config
from mobilcar.pipeline import LanePipeline, Cropped

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("csv"); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
cfg = load_config(a.config)
for kv in a.set:
    k, v = kv.split("=", 1); sec, key = k.split(".")
    setattr(getattr(cfg, sec), key, type(getattr(getattr(cfg, sec), key))(float(v) if not isinstance(getattr(getattr(cfg, sec), key), bool) else v in ("1", "true", "True")))
rows = list(csv.DictReader(open(a.csv)))
pipe = LanePipeline(cfg)
cap = cv2.VideoCapture(a.video)
out = csv.writer(open(a.out, "w", newline=""))
out.writerow(["time", "frame", "rec_wheel", "rec_speed", "wheel", "speed", "state", "source", "curve_deg", "severity", "visible_frac", "dist_frac", "dash_count", "support_top", "visible_top", "left", "right"])
for i, r in enumerate(rows):
    ok, f = cap.read()
    if not ok: break
    if int(r["processed"]) == 0 and i > 0:
        continue
    res = pipe.step(Cropped(f, pipe.y0), float(r["time"]))
    d, c = res.detection, res.command
    p = c.plan
    out.writerow([r["time"], i, r["wheel"], r["speed"], round(c.wheel, 1), round(c.speed, 1), c.state, d.source,
                  round(p.curve_deg, 1) if p else "", round(p.severity, 2) if p else "", round(p.visible_frac, 2) if p else "",
                  round(p.curve_dist_frac, 2) if p else "", d.dash_count, d.support_top, d.visible_top,
                  int(d.left_poly is not None), int(d.right_poly is not None)])
