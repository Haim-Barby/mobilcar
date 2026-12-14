"""Reassemble car UDP:1234 video (32-byte header per fragment), stats, write Annex-B, decode with OpenCV."""
import os, struct, sys, collections
import cv2

src = sys.argv[1]; outdir = os.path.dirname(src)
data = open(src, "rb").read()
pkts, off = [], 0
while off < len(data):
    n = int.from_bytes(data[off:off + 4], "little"); pkts.append(data[off + 4: off + 4 + n]); off += 4 + n

hdr_magic = collections.Counter(p[:4].hex() for p in pkts)
print("packets", len(pkts), "magics", dict(hdr_magic))
odd = [p for p in pkts if p[:4] != bytes.fromhex("c66ca55a")]
for p in odd[:5]:
    print("odd", len(p), p[:40].hex())

frames = collections.OrderedDict()
types20 = collections.Counter()
for p in pkts:
    if p[:4] != bytes.fromhex("c66ca55a") or len(p) < 32: continue
    flen, fidx, ts = struct.unpack("<III", p[4:16])
    f16, typ, fragi = struct.unpack("<IHH", p[16:24])
    foff, fl = struct.unpack("<II", p[24:32])
    types20[(f16, typ)] += 1
    fr = frames.setdefault(fidx, {"len": flen, "ts": ts, "parts": {}, "typ": typ})
    fr["parts"][foff] = p[32:32 + fl]
print("hdr16/type counts", dict(types20))

complete, ts_list, nal_types, sizes = [], [], collections.Counter(), []
for fidx, fr in frames.items():
    buf = b"".join(fr["parts"][k] for k in sorted(fr["parts"]))
    ok = len(buf) == fr["len"]
    if ok:
        complete.append((fidx, buf)); ts_list.append(fr["ts"]); sizes.append(len(buf))
        i = 0
        while True:
            i = buf.find(b"\x00\x00\x01", i)
            if i < 0: break
            nal_types[buf[i + 3] & 0x1f] += 1; i += 3
idxs = list(frames)
print("frames seen", len(frames), "complete", len(complete), "idx range", idxs[0], idxs[-1], "missing idx", (idxs[-1] - idxs[0] + 1) - len(frames))
print("h264 NAL types", dict(nal_types))
dts = sorted((b - a) / 1000 for a, b in zip(ts_list, ts_list[1:]))
if dts:
    span = (ts_list[-1] - ts_list[0]) / 1e6
    print(f"ts span {span:.2f}s fps {(len(ts_list)-1)/span:.2f} dt ms p50 {dts[len(dts)//2]:.1f} min {dts[0]:.1f} max {dts[-1]:.1f}")
print("frame bytes p50", sorted(sizes)[len(sizes)//2], "max", max(sizes))
h264 = os.path.join(outdir, "car_live.h264")
with open(h264, "wb") as f:
    for _, b in complete: f.write(b)
cap = cv2.VideoCapture(h264, cv2.CAP_FFMPEG)
n = 0
while True:
    ok, img = cap.read()
    if not ok: break
    n += 1
    if n in (1, 60, 150):
        cv2.imwrite(os.path.join(outdir, f"car_live_{n}.jpg"), img)
        print("decoded frame", n, img.shape)
print("decoded total", n)
