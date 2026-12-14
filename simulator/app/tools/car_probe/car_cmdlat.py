"""Command latency + failsafe timeout, filmed by a phone in SLOW MOTION mode (on a stand) that sees the screen patch,
the wheels and the LED. The screen stays mid-gray (no exposure jump); a corner PATCH shows the state:
GRAY = warmup/neutral, WHITE = command active (sent in the same loop pass the patch is drawn), BLACK = neutral,
RED = control packets STOPPED (failsafe). Big label names the step. JSON log -> argv[2]."""
import json, random, select, socket, sys, time
import cv2, numpy as np

gw = sys.argv[1]; outp = sys.argv[2]
H20 = bytes.fromhex("a88a200008000000010002000000d204")
H21 = bytes.fromhex("a88a210006000000010000000000")
def ctrl(ch1=0x80, ch2=0x80):
    return bytes([0xca, 0x47, 0xd5, 0, 0, 0, 0, 0, 0x66, ch1, ch2, 0x80, 0, 0, ch1 ^ ch2 ^ 0x80, 0x99])

cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); cmd.bind(("0.0.0.0", 23459))
ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); ctl.bind(("0.0.0.0", 0))
cmd.sendto(H21, (gw, 23459)); cmd.sendto(H20, (gw, 23459))

COL = {"gray": (90, 90, 90), "white": (255, 255, 255), "black": (0, 0, 0), "red": (0, 0, 255)}
PATCH = 360  # corner patch (px); the rest of the screen stays mid-gray so the phone exposure does not jump
def screen(color, label):
    img = np.zeros((720, 1280, 3), np.uint8); img[:] = COL["gray"]
    img[720 - PATCH:, 1280 - PATCH:] = COL[color]
    cv2.putText(img, label, (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    return img

win = "cmd"; cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN); cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
STEER, THR = 0x80 + 38, 0x80 + 20
steps = [("gray", "READY", 0x80, 0x80, 4.0, True)]
for i in range(1, 7):
    steps += [("white", f"STEER RIGHT {i}", STEER, 0x80, 1.5, True), ("black", f"neutral", 0x80, 0x80, random.uniform(1.8, 2.6), True)]
for i in range(1, 7):
    steps += [("white", f"THROTTLE {i}", 0x80, THR, 1.5, True), ("black", f"neutral", 0x80, 0x80, random.uniform(2.2, 3.0), True)]
steps += [("white", "THROTTLE (failsafe)", 0x80, THR, 2.0, True), ("red", "STOPPED SENDING", 0x80, 0x80, 8.0, False),
          ("gray", "END", 0x80, 0x80, 2.0, True)]

t0 = time.perf_counter(); log = []; next_h = t0 + 1.0
for color, label, c1, c2, dur, send in steps:
    cv2.imshow(win, screen(color, label)); cv2.waitKey(1)
    ts = time.perf_counter(); pkt = ctrl(c1, c2)
    if send: ctl.sendto(pkt, (gw, 23458))
    log.append({"t": round(ts - t0, 4), "color": color, "label": label, "ch1": c1, "ch2": c2, "send": send})
    next_ctl = ts + 0.05
    while time.perf_counter() - ts < dur:
        now = time.perf_counter()
        if send and now >= next_ctl: ctl.sendto(pkt, (gw, 23458)); next_ctl += 0.05
        if now >= next_h: cmd.sendto(H20, (gw, 23459)); next_h += 1.0
        cv2.waitKey(1)
ctl.sendto(ctrl(), (gw, 23458))
cv2.destroyAllWindows()
json.dump(log, open(outp, "w"), indent=1)
print("cmdlat done", len(log), "steps")
