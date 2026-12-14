"""S13a floor probe: one session, car on the floor in an open area (>= 3 x 3 m), nothing else connected to the car.
Phase 1 (60 s, car still, no sound): neutral control at 20 Hz, frame arrival / gap / loss stats (clean jitter run).
Phase 2 (~2.5 min, car moves): throttle deadzone ramps, steady circles at 3 speeds (gyro mode), steer +-38 / +-64 /
+-127 (100 % range), throttle +64 / +127, forward -> reverse (brake vs. reverse).
Before each stage a slow, plain-English spoken announcement (Windows System.Speech, separate process, non-blocking)
and a large label window name the stage; the car waits at neutral for ~2.5 s while it is spoken.
Every complete frame is logged (fidx, arrival time, bytes) to <out>_aus.bin for offline analysis (car_floor_an.py);
no decode in the loop. A control packet is sent at once on every change plus a 20 Hz keepalive. JSON -> argv[2].
--jitter-only (argv[3]): phase 1 only, the car never moves (race-room 2.4 GHz check, ~70 s).
  ./app/tools/car_probe/car_hop.ps1 -Probe car_floor.py -Out jitter_room.json -ProbeArgs --jitter-only"""
import json, select, socket, struct, subprocess, sys, time, winsound
import cv2, numpy as np

gw = sys.argv[1]; outp = sys.argv[2]
JITTER_ONLY = "--jitter-only" in sys.argv[3:]
H20 = bytes.fromhex("a88a200008000000010002000000d204")
H21 = bytes.fromhex("a88a210006000000010000000000")
LEAD = 2.5   # s at neutral between announcement and the stage's first command

SAY_PS = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.Rate = -3; $s.Volume = 100; "
          "while (($l = [Console]::In.ReadLine()) -ne $null) { $s.SpeakAsyncCancelAll(); [void]$s.SpeakAsync($l) }; "
          "while ($s.State -eq 'Speaking') { Start-Sleep -Milliseconds 100 }")
try:
    voice = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", SAY_PS],
                             stdin=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
except OSError:
    voice = None
WIN = "S13a car test"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1400, 420)


def show(title, sub=""):
    img = np.zeros((420, 1400, 3), np.uint8)
    for text, y, scale, th, col in ((title, 190, 3.2, 7, (255, 255, 255)), (sub, 330, 1.4, 3, (0, 220, 255))):
        if not text: continue
        (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        cv2.putText(img, text, ((1400 - w) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
    cv2.imshow(WIN, img); cv2.waitKey(1)


def say(text):
    if voice and voice.poll() is None:
        try: voice.stdin.write(text + "\n"); voice.stdin.flush()
        except OSError: pass


def ctrl(ch1=0x80, ch2=0x80):
    ch3, b12, b13 = 0x80, 0, 0
    return bytes([0xca, 0x47, 0xd5, 0, 0, 0, 0, 0, 0x66, ch1, ch2, ch3, b12, b13, ch1 ^ ch2 ^ ch3 ^ b12 ^ b13, 0x99])


def c(v):  # signed offset -> byte
    return max(0, min(255, 0x80 + v))


cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); cmd.bind(("0.0.0.0", 23459))
ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); ctl.bind(("0.0.0.0", 0))
vid = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); vid.bind(("0.0.0.0", 1234))
vid.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20); vid.setblocking(False)
aulog = open(outp.replace(".json", "_aus.bin"), "wb")

t0 = time.perf_counter(); jit = None
state = {"pkt": ctrl(), "next_ctl": t0, "next_h": t0, "next_ui": t0}
parts, done, frames, log = {}, set(), [], []   # frames: (fidx, t_complete, car_ts_us, nbytes)


def set_cmd(steer, thr):
    state["pkt"] = ctrl(c(steer), c(thr))
    ctl.sendto(state["pkt"], (gw, 23458)); state["next_ctl"] = time.perf_counter() + 0.05


def pump(dur):
    end = time.perf_counter() + dur
    while True:
        now = time.perf_counter()
        if now >= end: return
        if now >= state["next_ctl"]: ctl.sendto(state["pkt"], (gw, 23458)); state["next_ctl"] += 0.05
        if now >= state["next_h"]: cmd.sendto(H20, (gw, 23459)); state["next_h"] += 1.0
        if now >= state["next_ui"]: cv2.waitKey(1); state["next_ui"] = now + 0.2   # keep the label window alive
        r, _, _ = select.select([vid], [], [], min(0.005, max(0.0, end - now)))
        if not r: continue
        while True:
            try: data = vid.recv(65535)
            except BlockingIOError: break
            if data[:4] != b"\xc6\x6c\xa5\x5a": continue
            flen, fidx, cts = struct.unpack("<III", data[4:16]); foff, fl = struct.unpack("<II", data[24:32])
            if fidx in done: continue
            p = parts.setdefault(fidx, {}); p[foff] = data[32:32 + fl]
            if sum(map(len, p.values())) != flen: continue
            done.add(fidx); au = b"".join(p[k] for k in sorted(p)); del parts[fidx]
            tc = time.perf_counter() - t0
            frames.append((fidx, tc, cts, flen))
            aulog.write(struct.pack("<IdI", fidx, tc, len(au)) + au)


def announce(title, speech, sub="", lead=LEAD):
    """Label + spoken line, then hold neutral for `lead` s so the stage starts only after it is heard."""
    print(f"=== {title} === {sub}", flush=True)
    show(title, sub); say(speech)
    set_cmd(0, 0)
    log.append({"label": "announce", "t": round(time.perf_counter() - t0, 3), "steer": 0, "thr": 0,
                "dur": lead, "title": title})
    pump(lead)


def step(label, steer, thr, dur):
    set_cmd(steer, thr)
    log.append({"label": label, "t": round(time.perf_counter() - t0, 3), "steer": steer, "thr": thr, "dur": dur})
    pump(dur)


def gap_stats(fr):
    a = sorted(fr); gaps = sorted(y[1] - x[1] for x, y in zip(a, a[1:]))
    cgaps = sorted((y[2] - x[2]) / 1e6 for x, y in zip(a, a[1:]))
    q = lambda xs, p: round(xs[min(len(xs) - 1, int(p * len(xs)))] * 1000, 1) if xs else None
    idx = [f[0] for f in a]
    return {"frames": len(a), "span_s": round(a[-1][1] - a[0][1], 2) if a else 0,
            "fps": round((len(a) - 1) / (a[-1][1] - a[0][1]), 2) if len(a) > 2 else 0,
            "missing_idx": (idx[-1] - idx[0] + 1 - len(a)) if a else None,
            "arrival_gap_ms": {"p50": q(gaps, .5), "p95": q(gaps, .95), "p99": q(gaps, .99), "max": q(gaps, 1)},
            "gaps_over_ms": {k: sum(g > k / 1000 for g in gaps) for k in (100, 200, 300, 500)},
            "car_ts_gap_ms": {"p50": q(cgaps, .5), "p95": q(cgaps, .95), "max": q(cgaps, 1)}}


try:
    cmd.sendto(H21, (gw, 23459)); cmd.sendto(H20, (gw, 23459))
    show("Starting", "connecting to the car video")
    pump(2.0)                                             # stream start-up, not counted
    show("Jitter 60 seconds", "car stays still - do not touch")
    say("Test starting. The car stays still for sixty seconds. Do not touch it.")
    pump(5.0)                                             # speech ends before the measured window
    j0 = time.perf_counter() - t0
    log.append({"label": "jitter60", "t": round(j0, 3), "steer": 0, "thr": 0, "dur": 60})
    pump(60.0)
    j1 = time.perf_counter() - t0
    jit = gap_stats([f for f in frames if j0 <= f[1] < j1])
    jit["incomplete_frames"] = len([k for k in parts if done and k < max(done)])
    print("JITTER", json.dumps(jit), flush=True)

    if JITTER_ONLY:
        show("Done", f"jitter: max gap {jit['arrival_gap_ms']['max']} ms, p95 {jit['arrival_gap_ms']['p95']} ms")
        say("Jitter test done. The car did not move.")
        pump(3.0)
        json.dump({"steps": log, "jitter60": jit, "all": gap_stats(frames)}, open(outp, "w"), indent=1)
        print(json.dumps({"jitter60": jit}))
        raise SystemExit(0)                               # finally: neutral burst, files closed
    announce("Get ready", "Jitter test done. Now the car will move. Stand next to it.", "the car will start moving", 5.0)
    announce("Throttle ramp forward", "Throttle ramp. Forward. Very slow, then faster. Turning right.",
             "steer +38, throttle 0 -> +40")
    for i in range(41):                                   # forward ramp at steer lock +38: 0 -> +40, 0.25 s per step
        step(f"ramp_fwd_{i}", 38, i, 0.25)
    step("rest", 0, 0, 2.0)
    announce("Throttle ramp reverse", "Throttle ramp. Backward. Very slow, then faster.", "steer +38, throttle 0 -> -40")
    for i in range(41):                                   # reverse ramp from standstill: 0 -> -40
        step(f"ramp_rev_{-i}", 38, -i, 0.25)
    step("rest", 0, 0, 2.0)
    for k, thr in enumerate((22, 30, 38), 1):             # gyro: steady circles, steer +38, 3 speeds
        announce(f"Right speed {k}", f"Right circles. Speed {k}. Look at the circle size.", f"steer +38, throttle +{thr}")
        step(f"circle_s38_t{thr}", 38, thr, 8.0)
    for st, title, speech in ((64, "Extra steering right", "More steering. Right."),
                              (127, "Full steering right", "Full steering. Right."),
                              (-38, "Left circles", "Left circles. Normal steering."),
                              (-127, "Full steering left", "Full steering. Left.")):
        announce(title, speech + " Speed two.", f"steer {st:+d}, throttle +30")   # 100 % steering range at thr +30
        step(f"circle_s{st}_t30", st, 30, 8.0)
    for thr, d, speech in ((64, 4.0, "Burst sixty four. Fast. Full steering."),
                           (127, 3.0, "Burst one hundred twenty seven. Full speed. Be ready to catch it.")):
        announce(f"Burst {thr}", speech, f"steer +127, throttle +{thr}, {d:.0f} s")   # 100 % throttle, tight circle
        step(f"circle_s127_t{thr}", 127, thr, d)
        step("rest", 0, 0, 2.0)
    announce("Brake test", "Brake test. Forward, then reverse. Does it brake, or go backward?",
             "fwd +30 -> rev -30 -> stop -> rev -30")
    step("brake_fwd", 38, 30, 2.5)                        # forward, then reverse command while still rolling
    step("brake_rev1", 38, -30, 2.0)
    step("brake_neutral", 38, 0, 1.0)
    step("brake_rev2", 38, -30, 2.0)
    step("end", 0, 0, 1.0)
    show("Done", "car stopped - you can pick it up"); say("Done. The car is stopped. You can pick it up.")
    pump(3.0)
finally:
    for _ in range(5): ctl.sendto(ctrl(), (gw, 23458)); time.sleep(0.02)
    aulog.close()
    winsound.Beep(800, 600)
    if voice:
        try: voice.stdin.close(); voice.wait(timeout=8)
        except Exception: voice.kill()
    cv2.destroyAllWindows()

out = {"steps": log, "jitter60": jit, "all": gap_stats(frames)}
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps({"jitter60": jit, "all": out["all"]}))
