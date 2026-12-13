"""Run detector + obstacle detector once over a recorded (already cropped) run and pickle the results,
so controller variants can be replayed in seconds. usage: cache_detections.py VIDEO CSV CONFIG OUT.pkl"""
import csv, pickle, sys, dataclasses
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.config import load_config
from mobilcar.pipeline import LanePipeline, Cropped
video, csvp, conf, outp = sys.argv[1:5]
cfg = load_config(conf); pipe = LanePipeline(cfg)
rows = list(csv.DictReader(open(csvp))); cap = cv2.VideoCapture(video)
items = []
for i, r in enumerate(rows):
    ok, f = cap.read()
    if not ok: break
    if int(r["processed"]) == 0 and i > 0: continue
    c = Cropped(f, pipe.y0); roi = pipe.roi
    horizon = roi.find_horizon(c.frame); bird = roi.warp(c.frame, horizon)
    det = pipe.detector.detect(bird, roi.visible_top_bird(horizon))
    obs = pipe.obstacle_detector.detect(c.frame, roi, det, horizon)
    det.white_mask = None; det.edge_mask = None
    items.append((float(r["time"]), i, float(r["wheel"]), float(r["speed"]), det, obs))
pickle.dump(items, open(outp, "wb")); print(len(items))
