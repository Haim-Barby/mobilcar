"""Replay the controller on cached detections (tools/cache_detections.py). Open loop."""
import pickle, sys, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.config import load_config
from mobilcar.controller import Controller

def apply(cfg, sets):
    for kv in sets:
        k, v = kv.split("=", 1); sec, key = k.split(".")
        cur = getattr(getattr(cfg, sec), key)
        setattr(getattr(cfg, sec), key, (v in ("1", "true", "True")) if isinstance(cur, bool) else type(cur)(float(v)))
    return cfg

def replay(pkl, config, sets=()):
    items = pickle.load(open(pkl, "rb"))
    cfg = apply(load_config(config), sets)
    ctl = Controller(cfg.controller, cfg.roi.bird_width, cfg.roi.bird_height)
    out = []
    for t, i, rw, rs, det, obs in items:
        c = ctl.update(det, t, obstacles=obs)
        p = c.plan
        out.append(dict(t=t, i=i, rec_w=rw, rec_s=rs, w=c.wheel, s=c.speed, state=c.state, src=det.source,
                        sev=p.severity if p else None, curve=p.curve_deg if p else None,
                        vis=p.visible_frac if p else None, avoid=c.avoid_state, top=det.visible_top, sup=det.support_top))
    return out
