"""Per-frame H.264 decode time (OpenCV FFmpeg, CPU) on the captured 720p25 car stream, plus resize to 640x360."""
import sys, time, cv2, os
path = sys.argv[1]
for rep in range(3):
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    ts, rs = [], []
    while True:
        a = time.perf_counter(); ok, img = cap.read(); b = time.perf_counter()
        if not ok: break
        small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA); c = time.perf_counter()
        ts.append((b - a) * 1000); rs.append((c - b) * 1000)
    ts.sort(); rs.sort()
    p = lambda xs, q: xs[min(len(xs)-1, int(q*len(xs)))]
    print(f"run{rep} frames {len(ts)} decode ms p50 {p(ts,.5):.2f} p95 {p(ts,.95):.2f} max {ts[-1]:.2f} | resize p50 {p(rs,.5):.2f} p95 {p(rs,.95):.2f}")
print("threads", cv2.getNumThreads(), "cpus", os.cpu_count())
