"""Are the car's left and right equal? Full-right circle (Wheel 100), Enter, full-left circle (Wheel 0).

The steering bytes come from the config through the same map the demos use (wheel_to_byte),
so the test drives exactly what a demo sends at Wheel 100 / Wheel 0.

    Enter -> circle RIGHT (Wheel 100) ... Enter -> circle LEFT (Wheel 0) ... Enter -> stop

Equal wheels = both circles have the same diameter. Then type the two diameters
(Enter = skip) and the tool prints the difference.

Safety: each side stops by itself after --max-seconds; Ctrl+C = straight + stop at once.
Put the car on a free floor of at least 1 x 1 m, NOT on the track.

usage (Mac on the car's WiFi):
    .venv/bin/python car_calibration/wheel_lr_test.py [--config config/real_car_v3_lap.json]
           [--throttle 147] [--max-seconds 20]
"""
import argparse
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mobilcar.car_link import build_packet, wheel_to_byte   # noqa: E402
from mobilcar.config import load_config                    # noqa: E402

STOP = 0x80


class Sender:
    """Repeats the current (steer, throttle) 20x/s; stops the throttle after max_s per side."""

    def __init__(self, addr, straight: int, max_s: float):
        self.addr, self.straight, self.max_s = addr, straight, max_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.steer, self.throttle, self.t0 = straight, STOP, time.monotonic()
        self.timed_out = False
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._beat, daemon=True).start()

    def set(self, steer: int, throttle: int) -> None:
        with self.lock:
            self.steer, self.throttle, self.t0, self.timed_out = steer, throttle, time.monotonic(), False
            self.sock.sendto(build_packet(steer, throttle), self.addr)

    def _beat(self) -> None:
        while self.running:
            with self.lock:
                if self.throttle != STOP and time.monotonic() - self.t0 > self.max_s:
                    self.throttle, self.timed_out = STOP, True
                    print(f"\n   (stopped by itself after {self.max_s:.0f} s - press Enter to go on)")
                self.sock.sendto(build_packet(self.steer, self.throttle), self.addr)
            time.sleep(0.05)

    def stop(self) -> None:
        self.running = False
        time.sleep(0.06)
        for steer in (self.steer, self.straight):
            for _ in range(10):
                self.sock.sendto(build_packet(steer, STOP), self.addr)
                time.sleep(0.03)
        self.sock.close()


def ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def sweep(a, cfg) -> None:
    """Circles at several bytes (below 0x80 = left, above = right): where does the circle stop shrinking,
    and which right byte gives the same circle as the left?"""
    bytes_ = [int(x, 0) for x in a.sweep.split(",") if x.strip()]
    straight = wheel_to_byte(cfg, 50.0)
    print(f"\nSWEEP  car {cfg.ip}:{cfg.port}  throttle byte {a.throttle}")
    print("A circle per byte. After each one, type its diameter in cm (Enter = skip).")
    print("The car DRIVES. Free floor of at least 1 x 1 m. Ctrl+C = stop at once.\n")
    car = Sender((cfg.ip, cfg.port), straight, a.max_seconds)
    rows = []
    try:
        for i, b in enumerate(bytes_):
            ask(f"[{i + 1}/{len(bytes_)}] byte 0x{b:02X}: put the car down. Enter = drive ")
            car.set(b, a.throttle)
            ask(f">> driving {'LEFT' if b < 0x80 else 'RIGHT'}. Enter = stop ")
            car.set(b, STOP)
            time.sleep(0.5)
            car.set(straight, STOP)
            d = ask("   diameter in cm: ").strip()
            rows.append((b, float(d) if d else None))
    except KeyboardInterrupt:
        print("\nCtrl+C - stopping")
    finally:
        car.stop()
    print("\nbyte   diameter")
    for b, d in rows:
        print(f"0x{b:02X}   {'-' if d is None else f'{d:.0f} cm'}")
    print("Where the diameter stops shrinking = the end stop of that side.")


def build_packet3(steer: int, throttle: int, ch3: int) -> bytes:
    """Same packet as car_link.build_packet, but byte 11 (the third channel, normally 0x80) is set too."""
    p = bytearray(build_packet(steer, throttle))
    p[11] = ch3 & 0xFF
    p[14] = p[9] ^ p[10] ^ p[11]
    return bytes(p)


def probe_ch3(a, cfg) -> None:
    """Byte 11 is read by the car (it is in the checksum) but its meaning is unknown - maybe steering trim.
    Sends WITHOUT a gap the whole time (a gap lets the car centre its wheels = looks like a change):
    steering full LEFT (0x00), throttle STOP, byte 11 stepped; watch the left front wheel."""
    values = [int(x, 0) for x in a.ch3.split(",") if x.strip()]
    addr = (cfg.ip, cfg.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    state = {"ch3": 0x80, "steer": 0x80}
    stop_evt = threading.Event()

    def beat():
        while not stop_evt.is_set():
            sock.sendto(build_packet3(state["steer"], STOP, state["ch3"]), addr)
            time.sleep(0.05)
    print(f"\nBYTE 11 PROBE  car {cfg.ip}:{cfg.port}. Throttle = STOP the whole time.")
    print("Put the car ON A STAND (wheels in the air) in case byte 11 moves something else.")
    print("Packets are sent the whole time, also while the tool waits for Enter.\n")
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        ask("Enter = steering full LEFT (byte 11 = 0x80, normal). The wheels WILL move now - that is the steering. ")
        state["steer"] = 0x00
        ask("   >> full left, byte 11 normal. Look at the wheel angle (this is the reference). Enter = start ")
        for i, v in enumerate(values):
            state["ch3"] = v
            ask(f"[{i + 1}/{len(values)}] byte 11 = 0x{v:02X}: did the wheel MOVE now (more left / less left / no)? Enter = next ")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        stop_evt.set()
        th.join()
        for _ in range(10):
            sock.sendto(build_packet(0x80, STOP), addr)
            time.sleep(0.03)
        sock.close()
    print("back to normal (byte 11 = 0x80, straight, stop).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "real_car_v3_lap.json"),
                    help="config whose Wheel->byte map to test (default: the one demos 5-9 use)")
    ap.add_argument("--throttle", type=lambda v: int(v, 0), default=147,
                    help="throttle byte (147 = slow, the same as the calibration circles)")
    ap.add_argument("--max-seconds", type=float, default=20.0, help="each side stops by itself after this")
    ap.add_argument("--sweep", help='left circles only, one per byte, e.g. "0x50,0x40,0x30,0x20,0x10,0x01": '
                                    "does a lower byte still tighten the left circle?")
    ap.add_argument("--right", type=lambda v: int(v, 0), help="steering byte for the right circle (default: Wheel 100)")
    ap.add_argument("--left", type=lambda v: int(v, 0), help="steering byte for the left circle (default: Wheel 0)")
    ap.add_argument("--ch3", help='probe byte 11 with these values, e.g. "0x80,0x40,0x00,0xC0,0xFF" (car does not drive)')
    a = ap.parse_args()

    cfg = load_config(a.config).car
    if a.ch3:
        probe_ch3(a, cfg)
        return
    if a.sweep:
        sweep(a, cfg)
        return
    right, left, straight = wheel_to_byte(cfg, 100.0), wheel_to_byte(cfg, 0.0), wheel_to_byte(cfg, 50.0)
    right = right if a.right is None else a.right
    left = left if a.left is None else a.left
    print(f"\nconfig {Path(a.config).name}  (map: {cfg.command_map})  car {cfg.ip}:{cfg.port}")
    print(f"  right circle = byte 0x{right:02X} ({right})   {right - 0x80:+d} from the middle 0x80, byte max is 0xFF (+127)")
    print(f"  left  circle = byte 0x{left:02X} ({left})   {left - 0x80:+d} from the middle 0x80, byte min is 0x00 (-128)")
    print(f"  Wheel  50         = byte 0x{straight:02X}   throttle byte {a.throttle}")
    print("\nThe car DRIVES. Free floor of at least 1 x 1 m. Ctrl+C = stop at once.\n")

    car = Sender((cfg.ip, cfg.port), straight, a.max_seconds)
    try:
        ask("Put the car down. Enter = circle RIGHT (Wheel 100) ")
        car.set(right, a.throttle)
        ask(">> driving RIGHT. Enter = switch to circle LEFT (Wheel 0) ")
        car.set(left, a.throttle)
        ask(">> driving LEFT.  Enter = stop ")
        car.set(straight, STOP)
    except KeyboardInterrupt:
        print("\nCtrl+C - stopping")
    finally:
        car.stop()
    print("stopped.\n")

    try:
        r = ask("Right circle diameter in cm (Enter = skip): ").strip()
        l = ask("Left  circle diameter in cm (Enter = skip): ").strip()
    except KeyboardInterrupt:
        return
    if r and l:
        r, l = float(r), float(l)
        diff = (max(r, l) / min(r, l) - 1.0) * 100.0
        wider = "LEFT" if l > r else "RIGHT"
        print(f"\nright {r:.0f} cm, left {l:.0f} cm -> {wider} is {diff:.0f}% wider"
              + ("  (about equal)" if diff < 10 else f"  -> the car turns weaker to the {wider}"))


if __name__ == "__main__":
    main()
