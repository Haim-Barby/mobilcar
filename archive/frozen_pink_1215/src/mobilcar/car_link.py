"""Sending Wheel / Speed to the car over UDP (REQ-09, REQ-23).

The packet layout is copied from the course starter code
(https://github.com/naomital/my-car-control, beginner_car_control.py):

  16-byte template  ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99
  byte 9  = steering  (0x40 full left .. 0x80 straight .. 0xC0 full right)
  byte 10 = throttle  (0x80 stop, > 0x80 forward)
  byte 14 = checksum  = byte9 XOR byte10 XOR byte11

The car does not confirm packets, so a background "heartbeat" thread re-sends
the current command ~20 times per second. Safety watchdog (REQ-23): if no new
camera frame was reported for `watchdog_s` seconds, OR the control loop has not
given a new command for `watchdog_s` seconds (it hangs or is too slow while
frames still arrive), the heartbeat sends Speed 0.

This module is used ONLY in live mode with the --drive flag. Offline runs on a
video file never create a CarLink, so they never send UDP.
"""

from __future__ import annotations

import socket
import threading
import time

from .config import CarConfig

BASE_PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_BYTE_OFFSET = 9
THROTTLE_BYTE_OFFSET = 10
CHECKSUM_BYTE_OFFSET = 14
CHECKSUM_INPUT_OFFSETS = (9, 10, 11)


def build_packet(steering: int, throttle: int) -> bytes:
    """Same as build_packet() in the starter code."""
    packet = bytearray(BASE_PACKET)
    packet[STEERING_BYTE_OFFSET] = max(0, min(255, int(steering)))
    packet[THROTTLE_BYTE_OFFSET] = max(0, min(255, int(throttle)))
    checksum = 0
    for offset in CHECKSUM_INPUT_OFFSETS:
        checksum ^= packet[offset]
    packet[CHECKSUM_BYTE_OFFSET] = checksum
    return bytes(packet)


def asg4_bytes(cfg: CarConfig, wheel: float, speed: float) -> tuple[int, int]:
    """ASG4_OOP's CommandMap (app/real/config.py ch1 / ch2), with this config's asg_* values."""
    import math
    w = 50.0 if not math.isfinite(wheel) else min(100.0, max(0.0, float(wheel)))
    d = (w - 50.0) / 50.0
    if d > 0:
        mx, sat = cfg.asg_steer_right_max, cfg.asg_steer_right_sat
    else:
        mx, sat = cfg.asg_steer_left_max, cfg.asg_steer_left_sat
    a, k = abs(d), cfg.asg_steer_ext_knee
    mag = a * mx
    if sat > mx and a > k:
        mag = k * mx + (a - k) / (1.0 - k) * (sat - k * mx)
    ch1 = max(0, min(255, round(0x80 + cfg.asg_steer_trim + math.copysign(mag, d))))
    s = 0.0 if not math.isfinite(speed) else min(100.0, max(0.0, float(speed)))
    if s <= 0.0:
        ch2 = 0x80
    else:
        v = cfg.asg_throttle_deadzone + s / 100.0 * (cfg.asg_throttle_max - cfg.asg_throttle_deadzone)
        ch2 = max(0x80, min(0x80 + cfg.asg_throttle_max, round(0x80 + v)))
    return ch1, ch2


def wheel_to_byte(cfg: CarConfig, wheel: float) -> int:
    """Wheel 0..100 % -> steering byte (50 % -> straight 0x80)."""
    if cfg.command_map == "asg4":
        return asg4_bytes(cfg, wheel, 0.0)[0]
    wheel = max(0.0, min(100.0, wheel))
    return int(round(cfg.steering_min_byte + (cfg.steering_max_byte - cfg.steering_min_byte) * wheel / 100.0))


def speed_to_byte(cfg: CarConfig, speed: float) -> int:
    """Speed 0..100 % (forward only) -> throttle byte (0 % -> stop 0x80)."""
    if cfg.command_map == "asg4":
        return asg4_bytes(cfg, 50.0, speed)[1]
    speed = max(0.0, min(100.0, speed))
    return int(round(cfg.throttle_stop_byte + (cfg.throttle_max_byte - cfg.throttle_stop_byte) * speed / 100.0))


class CarLink:
    def __init__(self, cfg: CarConfig, sock: socket.socket | None = None, clock=time.monotonic):
        self.cfg = cfg
        self.sock = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.clock = clock
        self.wheel = 50.0
        self.speed = 0.0
        self.last_frame_time = clock()
        self.last_command_time = clock()
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    # --- called by the pipeline ---
    def frame_received(self) -> None:
        """Call on every camera frame (feeds the REQ-23 watchdog)."""
        self.last_frame_time = self.clock()

    def set_command(self, wheel: float, speed: float) -> None:
        with self._lock:
            self.wheel, self.speed = wheel, speed
            self.last_command_time = self.clock()
        self.send_now()   # send at once (low delay, NFR-03); heartbeat keeps repeating it

    # --- sending ---
    def current_command(self) -> tuple[float, float]:
        """(Wheel, Speed) to send now, after the REQ-23 watchdog."""
        with self._lock:
            wheel, speed, last_cmd = self.wheel, self.speed, self.last_command_time
        now = self.clock()
        if now - self.last_frame_time > self.cfg.watchdog_s:
            speed = 0.0                                   # REQ-23: no camera frame
        if now - last_cmd > self.cfg.watchdog_s:
            speed = 0.0                                   # REQ-23: control loop stuck
        return wheel, speed

    def current_bytes(self) -> tuple[int, int]:
        wheel, speed = self.current_command()
        return wheel_to_byte(self.cfg, wheel), speed_to_byte(self.cfg, speed)

    def send_now(self) -> None:
        wheel, speed = self.current_command()
        self._send(wheel, speed)

    def _send(self, wheel: float, speed: float) -> None:
        """Send one command to the car (the simulator link overrides this)."""
        packet = build_packet(wheel_to_byte(self.cfg, wheel), speed_to_byte(self.cfg, speed))
        self.sock.sendto(packet, (self.cfg.ip, self.cfg.port))

    def _heartbeat(self) -> None:
        period = 1.0 / self.cfg.send_rate_hz
        while self._running:
            self.send_now()
            time.sleep(period)

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the heartbeat and send 'stop + straight' 10 times (like the starter code)."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        for _ in range(10):
            self._send(50.0, 0.0)
            time.sleep(0.05)
        self.close()

    def close(self) -> None:
        self.sock.close()
