"""Offline analysis of a car_floor.py run: python car_floor_an.py <run.json>  (reads <run>_aus.bin next to it).
Writes the logged frames from the first SPS/IDR on as <run>.h264 and decodes it with OpenCV's FFmpeg (PyAV 19.0.2
crashed natively at a random frame on this 205 s recording whenever decoded frames were read, see findings section 3).
Per frame pair: the horizontal image shift of the upper half (phase correlation, 160x90 gray) = yaw-rate proxy, and
the vertical shift of the bottom strip = floor-flow proxy.
Per steady-circle step: lap period from frame self-similarity (yaw rate = 360 deg / period, no focal length needed),
median shift rate, deg per px. Ramps: first throttle step whose motion leaves the standstill noise (deadzone).
Brake: shift rate per 0.25 s bin across forward -> reverse -> neutral -> reverse. JSON -> <run>_an.json."""
import json, struct, sys
import cv2, numpy as np

run = sys.argv[1]; meta = json.load(open(run)); steps = meta["steps"]
raw = open(run.replace(".json", "_aus.bin"), "rb").read()
h264 = run.replace(".json", ".h264"); T = []
with open(h264, "wb") as f:
    off, synced = 0, False
    while off + 16 <= len(raw):
        fidx, tc, n = struct.unpack("<IdI", raw[off:off + 16]); au = raw[off + 16:off + 16 + n]; off += 16 + n
        if not synced:
            if b"\x00\x00\x00\x01\x67" not in au[:256]: continue
            synced = True
        f.write(au); T.append(tc)
cap = cv2.VideoCapture(h264, cv2.CAP_FFMPEG); G = []
while True:
    ok, fr = cap.read()
    if not ok: break
    G.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32))
assert len(G) == len(T), (len(G), len(T))   # no B-frames, nothing dropped: frame k = logged AU k
T = np.array(T); print("decoded", len(T))
win_top = cv2.createHanningWindow((160, 45), cv2.CV_32F); win_bot = cv2.createHanningWindow((160, 30), cv2.CV_32F)
dx, dy = [0.0], [0.0]
for a, b in zip(G, G[1:]):
    (sx, _), _ = cv2.phaseCorrelate(a[:45], b[:45], win_top)
    (_, sy), _ = cv2.phaseCorrelate(a[60:], b[60:], win_bot)
    dx.append(sx); dy.append(sy)
dt = np.diff(T, prepend=T[0] - 0.04); dt[dt <= 0] = 0.04
vx, vy = np.array(dx) / dt, np.array(dy) / dt      # px/s at 160 px width


def sel(t0, t1): return np.where((T >= t0) & (T < t1))[0]


def period(ix):
    """Lap period (s) from self-similarity of 40x22 frames: lag of the best NCC peak after the first trough."""
    if len(ix) < 40: return None
    F = np.stack([cv2.resize(G[i], (40, 22)).ravel() for i in ix]); F -= F.mean(1, keepdims=True)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-6
    S = F @ F.T; n = len(ix)
    m = np.array([np.mean(np.diag(S, L)) for L in range(n // 1)]) if n else None
    m = m[: int(n * 0.8)]
    trough = int(np.argmax(np.diff(m) > 0)) if np.any(np.diff(m) > 0) else None
    if trough is None or trough < 3: return None
    L = trough + int(np.argmax(m[trough:]))
    if m[L] < 0.5: return None
    return float(np.median(np.diff(T[ix]))) * L, round(float(m[L]), 2)


res = {"frames": len(T), "circles": {}, "ramps": {}, "brake": []}
rest = np.concatenate([sel(s["t"] + 1.5, s["t"] + s["dur"]) for s in steps if s["label"] == "jitter60"])
noise = float(np.percentile(np.abs(vx[rest]), 99)) + 1.0
res["standstill_noise_px_s"] = round(noise, 2)
for s in steps:
    if not s["label"].startswith("circle"): continue
    ix = sel(s["t"] + 2.0, s["t"] + s["dur"])
    p = period(ix)
    r = {"steer": s["steer"], "thr": s["thr"], "n": len(ix), "vx_med_px_s": round(float(np.median(vx[ix])), 1),
         "vy_med_px_s": round(float(np.median(vy[ix])), 1)}
    if p:
        r["period_s"], r["ncc"] = round(p[0], 2), p[1]; r["yaw_deg_s"] = round(360 / p[0], 1)
        if abs(r["vx_med_px_s"]) > 1: r["deg_per_px"] = round(r["yaw_deg_s"] / abs(r["vx_med_px_s"]), 3)
    res["circles"][s["label"]] = r
for kind in ("fwd", "rev"):
    rs = [s for s in steps if s["label"].startswith(f"ramp_{kind}_")]
    onset = None
    for k, s in enumerate(rs):
        ix = sel(s["t"], s["t"] + s["dur"])
        if len(ix) and np.mean(np.abs(vx[ix]) > noise) > 0.6:
            nxt = [sel(q["t"], q["t"] + q["dur"]) for q in rs[k + 1:k + 3]]
            if all(len(j) and np.mean(np.abs(vx[j]) > noise) > 0.6 for j in nxt): onset = s["thr"]; break
    res["ramps"][kind] = {"motion_onset_thr": onset,
                          "vx_per_step": [round(float(np.median(vx[sel(s['t'], s['t'] + s['dur'])])), 1)
                                          if len(sel(s['t'], s['t'] + s['dur'])) else None for s in rs]}
b = [s for s in steps if s["label"].startswith("brake")]
if b:
    t, tend = b[0]["t"], b[-1]["t"] + b[-1]["dur"] + 1.0
    while t < tend:
        ix = sel(t, t + 0.25); lab = [s["label"] for s in steps if s["t"] <= t][-1]
        res["brake"].append([round(t - b[0]["t"], 2), lab, round(float(np.median(vx[ix])), 1) if len(ix) else None,
                             round(float(np.median(vy[ix])), 1) if len(ix) else None])
        t += 0.25
json.dump(res, open(run.replace(".json", "_an.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "brake"}, indent=1))
for row in res["brake"]: print(row)
