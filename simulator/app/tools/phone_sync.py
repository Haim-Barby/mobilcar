"""S13s: side-by-side sync of a phone top view with a recorded drive (overlay + debug.csv + telemetry.csv).
Usage: python app/tools/phone_sync.py OUT_DIR RACE_DIR OFFSET_S T0 T1 STEP NAME [PHONE_MP4]
  OFFSET_S = phone time - recording time (sync on a sharp event, e.g. a hand lifting the car: the
  car video blurs). T0..T1 = phone seconds. Writes NAME_<k>.jpg grids of 4 (phone | overlay + state)."""
import sys, cv2, numpy as np, csv
out, rec, off, t0, t1, step, name = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
ph = cv2.VideoCapture(sys.argv[8] if len(sys.argv) > 8 else 'races/s13s_phone.mp4'); pf = ph.get(5)  # S14p: other phone videos
ov = cv2.VideoCapture(rec + '/overlay.mp4')
f_ = lambda s: float(s) if s else float('nan')
dbg = list(csv.DictReader(open(rec + '/debug.csv'))); tel = list(csv.DictReader(open(rec + '/telemetry.csv')))
T = np.array([float(x['time']) for x in dbg])
rows = []
t = t0
while t <= t1 + 1e-6:
    ph.set(cv2.CAP_PROP_POS_FRAMES, int(t * pf)); ok, p = ph.read()
    p = cv2.resize(p, (270, 480))
    rt = t - off; i = int(np.argmin(abs(T - rt)))
    ov.set(cv2.CAP_PROP_POS_FRAMES, i); ok2, o = ov.read()
    o = cv2.resize(o, (640, 360)) if ok2 else np.zeros((360, 640, 3), np.uint8)
    x = dbg[i]
    txt = f"ph {t:.1f}s rec {rt:.1f}s T{x['tier']} c{f_(x['confidence']):.2f} v{x['vis_left']}{x['vis_centre']}{x['vis_right']} lat{f_(x['lateral_err']):+.2f} u{f_(x['u']):+.2f} W{float(tel[i]['wheel']):.0f} S{float(tel[i]['speed']):.0f}"
    panel = np.zeros((480, 640, 3), np.uint8); panel[:360] = o
    cv2.putText(panel, txt[:60], (5, 395), 0, 0.55, (0, 255, 255), 1); cv2.putText(panel, txt[60:], (5, 425), 0, 0.55, (0, 255, 255), 1)
    rows.append(np.hstack([p, panel]))
    t += step
for k in range(0, len(rows), 4):
    g = rows[k:k + 4]
    while len(g) < 4: g.append(np.zeros_like(rows[0]))
    cv2.imwrite(f'{out}/{name}_{k//4}.jpg', np.vstack([np.hstack(g[:2]), np.hstack(g[2:])]))
print(len(rows))
