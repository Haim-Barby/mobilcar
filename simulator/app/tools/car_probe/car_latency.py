"""Glass-to-decoded-frame latency on the S13 decode path.
Full-screen black/white flips at known times (OpenCV is used ONLY to show the window); the car camera faces the
screen. Every complete UDP frame is decoded at once with PyAV h264, thread_type=SLICE (no frame threading),
one access unit per decode() call. Latency = decoded-frame-ready time - flip time. JSON -> argv[2]."""
import json, os, random, select, socket, struct, sys, time
import av, cv2, numpy as np

gw = sys.argv[1]; outp = sys.argv[2]
FLIPS = int(os.environ.get("FLIPS", "30"))
H20 = bytes.fromhex("a88a200008000000010002000000d204")
H21 = bytes.fromhex("a88a210006000000010000000000")
cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); cmd.bind(("0.0.0.0", 23459))
vid = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); vid.bind(("0.0.0.0", 1234))
vid.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20); vid.setblocking(False)

ctx = av.CodecContext.create("h264", "r")
ctx.thread_count = 1   # single-thread decode (no frame threading)
aulog = open(outp.replace(".json", "_aus.bin"), "wb")
dec = {"thread_type": str(ctx.thread_type), "thread_count": ctx.thread_count}

cmd.sendto(H21, (gw, 23459)); cmd.sendto(H20, (gw, 23459))
win = "flip"; cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN); cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
black = np.zeros((720, 1280, 3), np.uint8); white = black + 255
parts, done = {}, set()
rec = []            # (t_complete, t_decoded, luma, decode_ms, fidx)
held = 0            # frames fed minus frames returned (decoder hold-back)
synced = [False]    # True after the first SPS/IDR frame
t0 = time.perf_counter(); next_h = t0 + 1.0

def pump(until):
    global next_h, held
    while True:
        now = time.perf_counter()
        if now >= until: return
        if now >= next_h: cmd.sendto(H20, (gw, 23459)); next_h += 1.0
        r, _, _ = select.select([vid], [], [], min(0.002, max(0.0, until - now)))
        if not r: continue
        while True:
            try: data = vid.recv(65535)
            except BlockingIOError: break
            if data[:4] != b"\xc6\x6c\xa5\x5a": continue
            flen, fidx = struct.unpack("<II", data[4:12]); foff, fl = struct.unpack("<II", data[24:32])
            if fidx in done: continue
            p = parts.setdefault(fidx, {}); p[foff] = data[32:32 + fl]
            if sum(map(len, p.values())) != flen: continue
            done.add(fidx); au = b"".join(p[k] for k in sorted(p)); del parts[fidx]
            tc = time.perf_counter()
            if not synced[0]:
                if b"\x00\x00\x00\x01\x67" not in au[:256]: continue   # wait for SPS+IDR: P-frames first crash PyAV
                synced[0] = True
            aulog.write(len(au).to_bytes(4, "little") + au); aulog.flush()
            try:
                out = ctx.decode(av.Packet(au))
            except av.error.FFmpegError:
                continue                      # before the first IDR
            td = time.perf_counter()
            held += 1 - len(out)
            for fr in out:
                y = fr.planes[0]
                Y = np.frombuffer(y, np.uint8).reshape(y.height, y.line_size)[:, :y.width]
                h, w = Y.shape
                rec.append((tc - t0, td - t0, float(Y[h//4:3*h//4, w//4:3*w//4].mean()), (td - tc) * 1000, fidx))

flips = []
cv2.imshow(win, black); cv2.waitKey(1); pump(time.perf_counter() + 3.0)
state = 0
for i in range(FLIPS):
    state ^= 1
    cv2.imshow(win, white if state else black); cv2.waitKey(1)
    flips.append((time.perf_counter() - t0, bool(state)))
    pump(time.perf_counter() + random.uniform(0.6, 1.0))
cv2.destroyAllWindows()
pump(time.perf_counter() + 0.5)

json.dump({"flips": flips, "rec": rec}, open(outp.replace(".json", "_raw.json"), "w"))
lum = np.array([r[2] for r in rec]); lo, hi = np.percentile(lum, 5), np.percentile(lum, 95); step = 0.3 * (hi - lo)
lat, lat_net = [], []
for tf, to_white in flips:
    before = [r for r in rec if r[1] <= tf]
    if not before: continue
    base = before[-1][2]; sgn = 1 if to_white else -1
    for tc, td, L, _, _ in rec:
        if td > tf and (L - base) * sgn > step:
            lat.append((td - tf) * 1000); lat_net.append((tc - tf) * 1000); break
def stats(xs):
    xs = sorted(xs); q = lambda a: round(xs[min(len(xs) - 1, int(a * len(xs)))], 1)
    return {"n": len(xs), "p50": q(.5), "p95": q(.95), "min": round(xs[0], 1), "max": round(xs[-1], 1)} if xs else {}
dms = [r[3] for r in rec]
out = {"decoder": dec, "frames_decoded": len(rec), "decoder_holdback_frames_end": held,
       "luma_lo_hi": [round(lo), round(hi)],
       "latency_flip_to_decoded_ms": stats(lat), "latency_flip_to_frame_complete_ms": stats(lat_net),
       "decode_ms": stats(dms), "all_ms": [round(x) for x in lat]}
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps(out))


