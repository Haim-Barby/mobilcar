"""Does the car turn its wheels further than Wheel 0% / 100% (steering bytes 0x40 / 0xC0)?

The recordings show the car turns only ~13.5 deg left / ~18 deg right at Wheel 0% / 100%,
so the tightest turns of the track may be out of reach. This sends ONLY steering bytes
(throttle = stop 0x80, the car does not drive) and holds each one for a few seconds:
watch the front wheels (or film them) and see where they stop moving.

    straight 0x80 -> left 0x40 (today's Wheel 0%) -> 0x30 -> 0x20 -> 0x00
    straight 0x80 -> right 0xC0 (today's Wheel 100%) -> 0xD0 -> 0xE0 -> 0xFF

If the wheels still turn further past 0x40 / 0xC0, put the last byte that still moves
them in config "car": "steering_min_byte" / "steering_max_byte", then record a run and
re-measure with car_calibration/calibrate_motion.py (steer_left_scale / steer_right_scale change).

usage (Mac on the car's WiFi, car on a stand or on the floor - it does NOT drive):
    .venv/bin/python car_calibration/steer_range_test.py [--hold 3]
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
STEPS = [(0x80, "straight"), (0x40, "LEFT  = Wheel 0% today"), (0x30, "left, past today's limit"),
         (0x20, "left, further"), (0x00, "left, byte minimum"),
         (0x80, "straight"), (0xC0, "RIGHT = Wheel 100% today"), (0xD0, "right, past today's limit"),
         (0xE0, "right, further"), (0xFF, "right, byte maximum"), (0x80, "straight")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", type=float, default=3.0, help="seconds per position")
    ap.add_argument("--config", help="config with the car's ip / port (default config/default.json)")
    a = ap.parse_args()
    car = load_config(a.config).car
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"Sending to {car.ip}:{car.port}; throttle stays at stop (0x{STOP:02X}). Ctrl+C = straight and quit.")
    try:
        for steer, label in STEPS:
            print(f"  steering 0x{steer:02X}  {label}", flush=True)
            t_end = time.monotonic() + a.hold
            while time.monotonic() < t_end:        # the car needs the packet repeated (like the heartbeat)
                sock.sendto(build_packet(steer, STOP), (car.ip, car.port))
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(10):
            sock.sendto(build_packet(0x80, STOP), (car.ip, car.port))
            time.sleep(0.05)
        sock.close()
        print("Done: straight, stop.")


if __name__ == "__main__":
    main()
