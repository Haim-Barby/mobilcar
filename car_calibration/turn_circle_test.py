"""How tight does the car really turn? It drives circles at full lock; measure them.

The camera calibration (2026-12-08 09:45 runs) says the car turns at ~300 bird px
(~28 cm) radius at full lock, while the same car model was measured elsewhere at ~13 cm
(wheelbase 4.4 cm, ~19 deg). This drives the car in a circle with a fixed steering byte
and throttle byte so you can measure the circle (tape, or film it from above):

    left  at 0x20 (today's full left)   - several seconds
    right at 0xC0 (today's full right)  - several seconds
    and the same again one throttle byte faster (is the circle wider when faster? = slip)

Put the car in the middle of a free floor area (at least 80 x 80 cm), NOT on the track.
The car DRIVES. Ctrl+C = stop at once.

usage:
    .venv/bin/python car_calibration/turn_circle_test.py [--config config/real_car_slow.json]
           [--seconds 6] [--left 0x20] [--right 0xC0] [--throttle 147]

Write down for each line it prints: the circle's diameter (outer wheel track, cm).
Radius = diameter / 2. 13 cm = the hardware is fine; ~28 cm = the car is not reaching
its lock (servo, byte range) or slips; wider when faster = slip.
"""
import argparse
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilcar.car_link import build_packet   # noqa: E402
from mobilcar.config import load_config      # noqa: E402

STOP = 0x80
STRAIGHT = 0x75          # measured straight (calibrate_motion 2026-12-08)


def hold(sock, addr, steer: int, throttle: int, seconds: float) -> None:
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:            # the car needs the packet repeated (like the heartbeat)
        sock.sendto(build_packet(steer, throttle), addr)
        time.sleep(0.05)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/real_car_slow.json", help="config with the car's ip / port")
    ap.add_argument("--seconds", type=float, default=6.0, help="seconds per circle")
    ap.add_argument("--left", type=lambda v: int(v, 0), default=0x20, help="full-left steering byte")
    ap.add_argument("--right", type=lambda v: int(v, 0), default=0xC0, help="full-right steering byte")
    ap.add_argument("--throttle", type=lambda v: int(v, 0), default=147,
                    help="throttle byte (147 = Speed 50%% in real_car_slow)")
    a = ap.parse_args()
    car = load_config(a.config).car
    addr = (car.ip, car.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    steps = [(a.left, a.throttle, "LEFT "), (a.right, a.throttle, "RIGHT"),
             (a.left, a.throttle + 1, "LEFT  faster"), (a.right, a.throttle + 1, "RIGHT faster")]
    print(f"Sending to {car.ip}:{car.port}. The car DRIVES. Ctrl+C = stop.")
    try:
        for steer, thr, label in steps:
            print(f"  {label}: steering 0x{steer:02X}, throttle {thr}: set wheels, then drive "
                  f"{a.seconds:.0f} s - measure the circle", flush=True)
            hold(sock, addr, steer, STOP, 1.0)      # turn the wheels first, standing
            hold(sock, addr, steer, thr, a.seconds)
            hold(sock, addr, STRAIGHT, STOP, 4.0)   # stop: time to mark / measure
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(10):
            sock.sendto(build_packet(STRAIGHT, STOP), addr)
            time.sleep(0.05)
        sock.close()
        print("Done: stopped.")


if __name__ == "__main__":
    main()
