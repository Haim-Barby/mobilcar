import sys, csv, cv2, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.config import load_config
from mobilcar.pipeline import LanePipeline, Cropped
video, conf, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sets = sys.argv[5:]
cfg = load_config(conf)
for kv in sets:
    k, v = kv.split("="); sec, key = k.split(".")
    setattr(getattr(cfg, sec), key, float(v))
pipe = LanePipeline(cfg); cap = cv2.VideoCapture(video); cap.set(1, a)
line = []
for i in range(a, b):
    ok, f = cap.read()
    if not ok: break
    roi = pipe.roi; c = Cropped(f, pipe.y0)
    hz = roi.find_horizon(c.frame); bird = roi.warp(c.frame, hz)
    det = pipe.detector.detect(bird, roi.visible_top_bird(hz))
    line.append(det.source[0].upper() + ("%d" % det.dash_count))
print(' '.join(line))
