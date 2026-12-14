"""S13b: lens calibration from a real_check `still` recording of a checkerboard (9x6 inner corners, 20 mm, shown on an iPad).
Detects corners every 4th frame (findChessboardCornersSB), keeps up to 3 sharp views per image cell / size bin, fits the
pinhole (k1 k2 p1 p2 k3) and fisheye models, prints RMS, K, distortion, HFOV / VFOV from the undistorted image edges.
    python -I app/tools/car_probe/calib_checker.py data/raw/s13a/calib1.mp4[,calib2.mp4,...] data/raw/s13a/calib_result.json"""
import cv2, numpy as np, sys, json
vid, out = sys.argv[1], sys.argv[2]
P = (9, 6); SQ = 20.0
obj = np.zeros((P[0]*P[1], 3), np.float32); obj[:, :2] = np.mgrid[0:P[0], 0:P[1]].T.reshape(-1, 2) * SQ
cand = []; total = 0
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
for vi, path in enumerate(vid.split(",")):          # several recordings: comma-separated
    c = cv2.VideoCapture(path); i = 0; n0 = len(cand)
    while True:
        ok, f = c.read()
        if not ok: break
        if i % 4 == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            found, cor = cv2.findChessboardCornersSB(g, P, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
            if found:
                sharp = cv2.Laplacian(g, cv2.CV_64F).var()
                cand.append((vi * 1_000_000 + i, cor.astype(np.float32), sharp))
        i += 1
    total += i
    print(path, "frames", i, "detected", len(cand) - n0)
print("frames", total, "detected", len(cand))
# diversity: bin by board centre (6x4 grid over the image) x board size (3) x tilt; keep the sharpest per bin
W, H = 1280, 720; bins = {}
for fi, cor, sh in cand:
    p = cor.reshape(-1, 2); cx, cy = p.mean(0); ext = np.ptp(p[:, 0])
    tilt = np.linalg.norm(p[8]-p[0]) / max(1e-6, np.linalg.norm(p[-1]-p[-9]))
    k = (int(cx / W * 6), int(cy / H * 4), int(min(2, ext / W * 6)), int(np.clip((tilt - 1) * 4, -2, 2)))
    bins.setdefault(k[:2] + (k[2],), []).append((fi, cor, sh))
sel = []
for v in bins.values():
    v.sort(key=lambda x: -x[2]); picked = []
    for x in v:                      # up to 3 per bin, at least 25 frames apart
        if all(abs(x[0] - y[0]) > 25 for y in picked): picked.append(x)
        if len(picked) == 3: break
    sel += picked
sel.sort(key=lambda x: x[0])
g = np.zeros((4, 6), int)
for _, cor, _ in sel:
    m = cor.reshape(-1, 2).mean(0); g[min(3, int(m[1] / H * 4)), min(5, int(m[0] / W * 6))] += 1
print("views per image cell (rows top->bottom):"); print(g)
print("selected", len(sel), "bins")
cover = np.zeros((H, W), np.uint8)
for _, cor, _ in sel: cv2.fillConvexPoly(cover, cv2.convexHull(cor.reshape(-1, 2).astype(np.int32)), 255)
print("image area covered by boards: %.0f%%" % (100 * (cover > 0).mean()))
ip = [x[1] for x in sel]; op = [obj] * len(sel)
res = {}
rms, K, D, rv, tv = cv2.calibrateCamera(op, ip, (W, H), None, None)
hf = lambda fx: 2 * np.degrees(np.arctan(W / 2 / fx))
# true HFOV of the pinhole+distortion model: undistort the left/right edge midpoints
e = cv2.undistortPoints(np.array([[[0, K[1,2]]], [[W-1, K[1,2]]]], np.float32), K, D).reshape(-1, 2)
res["pinhole"] = {"rms_px": round(rms, 3), "fx": round(K[0,0], 1), "fy": round(K[1,1], 1), "cx": round(K[0,2], 1), "cy": round(K[1,2], 1),
                  "dist_k1k2p1p2k3": [round(float(x), 4) for x in D.ravel()], "hfov_from_fx": round(hf(K[0,0]), 1),
                  "hfov_edges": round(np.degrees(np.arctan(-e[0,0]) + np.arctan(e[1,0])), 1)}
op4 = [o.reshape(-1, 1, 3).astype(np.float64) for o in op]; ip4 = [p.reshape(-1, 1, 2).astype(np.float64) for p in ip]
try:
    Kf = np.eye(3); Df = np.zeros((4, 1))
    rmsf, Kf, Df, _, _ = cv2.fisheye.calibrate(op4, ip4, (W, H), Kf, Df, flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW, criteria=crit)
    ef = cv2.fisheye.undistortPoints(np.array([[[0, Kf[1,2]]], [[W-1, Kf[1,2]]]], np.float64), Kf, Df).reshape(-1, 2)
    ev = cv2.fisheye.undistortPoints(np.array([[[Kf[0,2], 0]], [[Kf[0,2], H-1]]], np.float64), Kf, Df).reshape(-1, 2)
    res["fisheye"] = {"rms_px": round(rmsf, 3), "fx": round(Kf[0,0], 1), "fy": round(Kf[1,1], 1), "cx": round(Kf[0,2], 1), "cy": round(Kf[1,2], 1),
                      "k1k4": [round(float(x), 4) for x in Df.ravel()],
                      "hfov_edges": round(np.degrees(np.arctan(-ef[0,0]) + np.arctan(ef[1,0])), 1),
                      "vfov_edges": round(np.degrees(np.arctan(-ev[0,1]) + np.arctan(ev[1,1])), 1)}
except cv2.error as ex:
    res["fisheye"] = f"failed: {ex}"
res["n_views"] = len(sel); res["detected"] = len(cand)
print(json.dumps(res, indent=1, default=float)); json.dump(res, open(out, "w"), indent=1, default=float)
cv2.imwrite(out.replace(".json", "_cover.png"), cover)
