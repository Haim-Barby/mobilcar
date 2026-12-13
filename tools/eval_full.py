"""Closed-controller / open-loop replay of a recorded run with the FULL pipeline (detector sees controller.last_wheel).
usage: eval_full.py VIDEO CSV CONFIG OUT.csv"""
import csv, sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.config import load_config
from mobilcar.pipeline import LanePipeline, Cropped
video, csvp, conf, outp = sys.argv[1:5]
cfg = load_config(conf); pipe = LanePipeline(cfg)
rows = list(csv.DictReader(open(csvp))); cap = cv2.VideoCapture(video)
w = csv.writer(open(outp, "w", newline=""))
w.writerow(["time", "frame", "wheel", "speed", "state", "src", "dashes", "avoid"])
for i, r in enumerate(rows):
    ok, f = cap.read()
    if not ok: break
    if int(r["processed"]) == 0 and i > 0: continue
    res = pipe.step(Cropped(f, pipe.y0), float(r["time"]))
    c, d = res.command, res.detection
    w.writerow([r["time"], i, round(c.wheel, 1), round(c.speed, 1), c.state, d.source, d.dash_count, c.avoid_state])
