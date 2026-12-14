"""S13a offline analysis of a phone slow-motion video of car_cmdlat.py (fixed camera, corner patch, wheels up).
Usage: python cmdlat_video.py VIDEO LOG_JSON CAPTURE_FPS PATCH FW RW [OUT_JSON]
  PATCH = x0,x1,y0,y1 of the screen corner patch; FW / RW = x0,y0 of a 160 px crop around the front / rear wheel
  (wheel disk = crop[55:115,57:117] / [40:100,47:107], static car body = crop[0:60,0:60] / [100:160,0:60]: adjust per video).
Timing: phone pts are rescaled to real time by CAPTURE_FPS / stored fps, then fitted to the probe log (STEER 1 -> RED).
Latency = patch mid-level crossing -> first frame where (wheel change - body change) vs. a reference taken at +6..+14 ms
(after the screen has settled) exceeds 0.010 for 3 frames. Screen-to-motion; add the display lag for packet-to-motion."""
import json, sys
import av, cv2, numpy as np

vid, logp, cap_fps = sys.argv[1], sys.argv[2], float(sys.argv[3])
px0, px1, py0, py1 = map(int, sys.argv[4].split(','))
fwx, fwy = map(int, sys.argv[5].split(',')); rwx, rwy = map(int, sys.argv[6].split(','))
outp = sys.argv[7] if len(sys.argv) > 7 else None

c = av.open(vid); s = c.streams.video[0]; tb = float(s.time_base); slow = cap_fps / float(s.average_rate)
T, P, L, FW, RW = [], [], [], [], []
for f in c.decode(s):
    a = f.to_ndarray(format='bgr24'); T.append(f.pts * tb / slow)
    P.append(a[py0:py1, px0:px1].reshape(-1, 3).mean(0))
    g = a[rwy + 40:fwy + 115, rwx + 25:rwx + 225].astype(int)  # LED glow around the car
    L.append(int(((g[..., 0] > 150) & (g[..., 0] - g[..., 2] > 60)).sum()))
    gr = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); FW.append(gr[fwy:fwy + 160, fwx:fwx + 160].copy()); RW.append(gr[rwy:rwy + 160, rwx:rwx + 160].copy())
t, P, L, crops = np.array(T), np.array(P), np.array(L), {'fw': np.array(FW), 'rw': np.array(RW)}
m = P.mean(1); mid = (np.percentile(m, 5) + np.percentile(m, 95)) / 2
isred = P[:, 2] > P[:, 0] + 40
red = next(t[i] for i in range(1, len(t)) if isred[i] and not isred[i - 1])
up = [t[i-1] + (mid - m[i-1]) / (m[i] - m[i-1]) * (t[i] - t[i-1]) for i in range(1, len(t)) if m[i-1] < mid <= m[i] and t[i] < red]
log = json.load(open(logp)); lw = [x['t'] for x in log if x['color'] == 'white']; lr = next(x['t'] for x in log if x['color'] == 'red')
S = (lr - lw[0]) / (red - up[0])  # video s -> laptop s
assert len(up) == len(lw), (len(up), len(lw))

def norm(X): X = X - X.mean(-1, keepdims=True); return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-6)
REG = {'fw': (np.s_[55:115, 57:117], np.s_[0:60, 0:60]), 'rw': (np.s_[40:100, 47:107], np.s_[100:160, 0:60])}
def change(key, sl, i0, tt):
    X = norm(crops[key][i0 - 10:i0 + 60][:, sl[0], sl[1]].reshape(70, -1).astype(np.float32))
    return 1 - X @ norm(X[(tt >= 6) & (tt <= 14)].mean(0))
lat = []
for k, o in enumerate(up):
    key = 'fw' if log[[x['color'] for x in log].index('white') + 2 * k]['ch1'] != 0x80 else 'rw'
    i0 = int(np.searchsorted(t, o)); tt = (t[i0 - 10:i0 + 60] - o) * S * 1000
    x = change(key, REG[key][0], i0, tt) - change(key, REG[key][1], i0, tt)
    j = next((j for j in range(len(x)) if tt[j] > 14 and (x[j:j + 3] > 0.010).all()), None)
    lat.append(None if j is None else round(float(tt[j-1] + (0.010 - x[j-1]) / (x[j] - x[j-1]) * (tt[j] - tt[j-1])), 1))
i0 = int(np.searchsorted(t, red)); led_off = next(((t[i] - red) * S * 1000 for i in range(i0, len(t)) if L[i] < 0.2 * L[i0]), None)
def pct(a, q): a = [v for v in a if v is not None]; return round(float(np.percentile(a, q)), 1) if a else None
steer = [v for v, x in zip(lat, [x for x in log if x['color'] == 'white']) if x['ch1'] != 0x80]
thr = [v for v, x in zip(lat, [x for x in log if x['color'] == 'white']) if x['ch1'] == 0x80][:-1]  # last = failsafe step
out = {'frames': len(t), 'scale_video_to_laptop': S, 'onsets_video_s': [round(float(x), 4) for x in up], 'lat_ms': lat,
       'steer_ms': {'p50': pct(steer, 50), 'p95': pct(steer, 95)}, 'throttle_ms': {'p50': pct(thr, 50), 'p95': pct(thr, 95)},
       'led_off_after_red_ms': None if led_off is None else round(float(led_off), 1)}
print(json.dumps(out))
if outp: json.dump(out, open(outp, 'w'), indent=1)
