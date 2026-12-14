"""Decoder hold-back test: feed one access unit (car frame) at a time, record when each decoded frame comes out."""
import struct, sys, time, collections
import av

data = open(sys.argv[1], "rb").read()
frames, off = collections.OrderedDict(), 0
while off < len(data):
    n = int.from_bytes(data[off:off + 4], "little"); p = data[off + 4: off + 4 + n]; off += 4 + n
    flen, fidx = struct.unpack("<II", p[4:12]); foff, fl = struct.unpack("<II", p[24:32])
    frames.setdefault(fidx, {"len": flen, "parts": {}})["parts"][foff] = p[32:32 + fl]
aus = [b"".join(f["parts"][k] for k in sorted(f["parts"])) for f in frames.values()]
first_idr = next(i for i, a in enumerate(aus) if b"\x00\x00\x00\x01\x67" in a[:64] or b"\x00\x00\x01\x67" in a[:64])
aus = aus[first_idr:]

def run(label, **cfg):
    ctx = av.CodecContext.create("h264", "r")
    for k, v in cfg.get("attrs", {}).items(): setattr(ctx, k, v)
    if cfg.get("options"): ctx.options = cfg["options"]
    lag, ms, out_n = [], [], 0
    pending = []
    for i, au in enumerate(aus):
        a = time.perf_counter()
        got = ctx.decode(av.Packet(au))
        ms.append((time.perf_counter() - a) * 1000)
        pending.append(i)
        for fr in got:
            lag.append(i - pending.pop(0)); out_n += 1
    tail = len(ctx.decode(None)) if True else 0
    ms.sort(); lg = collections.Counter(lag)
    print(f"{label:28s} out {out_n}/{len(aus)} flush {tail}  lag(frames) {dict(lg)}  decode ms p50 {ms[len(ms)//2]:.2f} p95 {ms[int(.95*len(ms))]:.2f}")

run("default")
run("thread_type=AUTO", attrs={"thread_type": "AUTO"})
run("thread_type=FRAME,4", attrs={"thread_type": "FRAME", "thread_count": 4})
run("thread_type=SLICE", attrs={"thread_type": "SLICE"})
run("threads=1", attrs={"thread_count": 1})
run("low_delay flag", attrs={"thread_count": 1}, options={"flags": "low_delay"})
