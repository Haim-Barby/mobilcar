"""Fit the bird's-eye pixel -> ground (metres from the rear axle) mapping of this car's camera.

The camera is a fisheye (ASG4_OOP's calibrated lens model of this car: hfov ~98 deg, k1..k4), but
Mobilcar's bird view is a plain homography of the frame, so a bird pixel is NOT a fixed number of
millimetres: the sides of the picture are squeezed toward the middle. This tool sends every bird
pixel back through roi -> frame -> fisheye undistortion -> ground plane, then fits a cubic
polynomial in (x, y) for the forward and the left distance. The coefficients go into the config
(lap.ground_fwd / lap.ground_left).  usage: tools/bird_ground_fit.py [CONFIG] [--write]"""
import json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "sim/ASG4_OOP")]
from mobilcar.config import load_config
from mobilcar.pipeline import LanePipeline

def ground_of_bird(cfg_path):
    from app.sim.render import LENS_K, micro_camera
    from app.sim.vehicle import CarParams, car_yaml_path
    from app.vision.lane_detector import DetectorConfig
    car = CarParams.from_yaml(car_yaml_path("real_board"))
    det = DetectorConfig.from_yaml()
    W, H = det.proc_w, det.proc_h
    cam = micro_camera(car, (W, H), 0.05)
    cfg = load_config(cfg_path)
    pipe = LanePipeline(cfg)
    bw, bh = cfg.roi.bird_width, cfg.roi.bird_height
    bx, by = np.meshgrid(np.arange(0, bw + 1, 8.0), np.arange(0, bh + 1, 8.0))
    fr = pipe.roi.bird_to_frame(np.column_stack([bx.ravel(), by.ravel()]).astype(np.float32))
    u = fr[:, 0] * W / cfg.video.work_width
    v = (fr[:, 1] + pipe.y0) * H / cfg.video.work_height
    th = np.linspace(0.0, 1.45, 4000); t2 = th * th
    k = LENS_K
    rd = th * (1 + k[0] * t2 + k[1] * t2 ** 2 + k[2] * t2 ** 3 + k[3] * t2 ** 4)
    xd, yd = (u - cam.cx) / cam.f, (v - cam.cy) / cam.f
    r = np.hypot(xd, yd)
    theta = np.interp(r, rd, th)
    sc = np.where(r > 1e-9, np.tan(theta) / np.maximum(r, 1e-9), 1.0)
    uu, vv = cam.cx + cam.f * xd * sc, cam.cy + cam.f * yd * sc
    X, Z = cam.to_ground(uu, vv)
    ok = (vv > cam.horizon_y + 3) & (r < rd[-1]) & (Z > 0) & (Z < 1.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    fwd = Z + car.cam_forward_m
    left = -X
    return bx.ravel()[ok], by.ravel()[ok], fwd[ok], left[ok], (bw, bh)

def design(x, y, bw, bh):
    a, b = x / bw - 0.5, 1.0 - y / bh
    return np.column_stack([a ** i * b ** j for i in range(4) for j in range(4) if i + j <= 3])

def design_g(f, l):
    a, b = f / 0.5, l / 0.2
    return np.column_stack([a ** i * b ** j for i in range(4) for j in range(4) if i + j <= 3])


def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else str(ROOT / "config/archive/real_car_lap.json")
    x, y, f, l, (bw, bh) = ground_of_bird(cfg_path)
    keep = f < 0.75
    A = design(x[keep], y[keep], bw, bh)
    cf, *_ = np.linalg.lstsq(A, f[keep], rcond=None)
    cl, *_ = np.linalg.lstsq(A, l[keep], rcond=None)
    ef = A @ cf - f[keep]; el = A @ cl - l[keep]
    near = f[keep] < 0.45
    print(f"points {keep.sum()}  fwd err rms {1000*np.sqrt(np.mean(ef[near]**2)):.2f} mm max {1000*np.abs(ef[near]).max():.1f}"
          f"  left err rms {1000*np.sqrt(np.mean(el[near]**2)):.2f} mm max {1000*np.abs(el[near]).max():.1f} (within 45 cm)")
    for yy in (719, 600, 400, 200, 0):
        for xx in (0, 80, 160, 240, 319):
            p = design(np.array([xx]), np.array([yy]), bw, bh)
            print(f"  bird ({xx:3d},{yy:3d}) -> fwd {float((p@cf)[0]):.3f} left {float((p@cl)[0]):+.3f}")
    # inverse (ground -> bird), for drawing
    G = design_g(f[keep], l[keep])
    cx_, *_ = np.linalg.lstsq(G, x[keep], rcond=None)
    cy_, *_ = np.linalg.lstsq(G, y[keep], rcond=None)
    print(f"inverse err rms x {np.sqrt(np.mean((G@cx_-x[keep])**2)):.2f} px  y {np.sqrt(np.mean((G@cy_-y[keep])**2)):.2f} px")
    if "--write" in sys.argv:
        d = json.load(open(cfg_path))
        d.setdefault("lap", {})["ground_fwd"] = [round(float(v), 6) for v in cf]
        d["lap"]["ground_left"] = [round(float(v), 6) for v in cl]
        d["lap"]["bird_x"] = [round(float(v), 6) for v in cx_]
        d["lap"]["bird_y"] = [round(float(v), 6) for v in cy_]
        json.dump(d, open(cfg_path, "w"), indent=2)
        print("written to", cfg_path)

if __name__ == "__main__":
    main()
