"""Demo 200 guards: run AFTER demo 51's steering, change the command only in three measured failure cases.

Research 2026-12-14 (50 runs 12-13 / 12-14, scratchpad d200/lag.py, locks2.py):
  * Delay: command -> image 0.18-0.20 s in every run (the delay model uses 0.18): delay compensation is right.
    BUT after a video freeze the first frames are corrupted (decoder patches the old picture, run 20:21 23.3 s:
    the track still "visible" for 0.25 s while the car was already at the floor) and the pipeline drove on them.
  * Spins: the car really turns ~85 deg/s at full left, ~117 deg/s at full right (image yaw). A HOLD keeps the lock
    until the line is tracked again, with no rotation limit: 102 of 516 locks rotated > 200 deg, 27 spun on the board.
  * Exits: 138 of 459 locks left the board EARLY in the lock (left median 0.55 s / 33 deg, right 0.91 s / 93 deg):
    the lock came too late; nothing at full lock can save those, a stop keeps the car on the board.

FreezeGuard  a frame gap >= gap_s: Speed 0 for settle_s of fresh frames (corrupted frames are not driven on).
SpinCap      visual gyro (phase correlation of the room in the top half of the picture); a continuous lock to one
             side that turned >= cap_deg: Speed 0, wheel straight, look for look_s; then drive on (counter reset).
EdgeStop     OFF by default (edge_stop=False). At a lock, not tracking, and the pink board fills < edge_frac of the
             strip in front: Speed 0 and look. Checked on 138 exits: by the time the floor fills the picture the car's
             front is already off the board (it often drives back on at full lock), so a stop there does not save it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Guard200Config:
    gap_s: float = 0.25          # a video gap this long = freeze/reconnect
    settle_s: float = 0.5        # then Speed 0 for this long of fresh frames
    lock_d: float = 40.0         # |wheel - 50| >= lock_d = "at a lock" for the gyro run
    lock_gap_s: float = 0.15     # the lock run survives this long off the lock (1-3 frame blips)
    cap_deg: float = 210.0       # a U is 180 deg; the gyro reads left ~15 % low -> 210 measured
    look_s: float = 0.3          # Speed 0 after a spin cap / edge stop at least this long ...
    look_max_s: float = 1.0      # ... spin: drive on at 2 tracked frames or after this long (counter reset)
    edge_stop: bool = False
    edge_frac: float = 0.35      # pink-board fraction of the strip in front below this = floor ahead
    edge_n: int = 2              # frames in a row
    edge_resume_frac: float = 0.5
    max_edge_wait_s: float = 3.0  # after this, an edge stop is final (SAFE STOP, put the car back on the line)
    fx_small: float = 73.0       # camera focal (292 px at 640) at the gyro's 160 px width


class VisualGyro:
    """Yaw between frames (deg, + = car turns right) from the room in the top half of the picture."""

    def __init__(self, fx_small: float = 73.0):
        self.prev = None
        self.win = None
        self.fx = fx_small

    def update(self, frame: np.ndarray) -> float:
        h = frame.shape[0]
        g = cv2.cvtColor(cv2.resize(frame[: h // 2], (160, 45), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.win is None:
            self.win = cv2.createHanningWindow((160, 45), cv2.CV_32F)
        prev, self.prev = self.prev, g
        if prev is None:
            return 0.0
        (dx, _), resp = cv2.phaseCorrelate(prev, g, self.win)
        if resp < 0.03 or abs(dx) > 30:
            return 0.0
        return -float(np.degrees(np.arctan(dx / self.fx)))   # the room moves left when the car turns right

    def reset(self) -> None:
        self.prev = None


class Guard200:
    """One per pipeline. apply() takes demo 51's command and returns (wheel, speed, tag); tag '' = unchanged."""

    def __init__(self, cfg: Guard200Config | None = None):
        self.cfg = cfg or Guard200Config()
        self.gyro = VisualGyro(self.cfg.fx_small)
        self.t_prev: float | None = None
        self.settle_until = -1.0
        self.run_side = 0
        self.run_rot = 0.0
        self.run_off_t: float | None = None
        self.look_until = -1.0
        self.look_kind = ""
        self.look_start = -1.0
        self.edge_t0: float | None = None
        self.edge_cnt = 0
        self.safe_stop = False
        self.tracked_n = 0
        self.fired = {"freeze": 0, "spin": 0, "edge": 0, "safe": 0}
        self.last_tag = ""
        self.last_rot = 0.0

    def _sent_lock_side(self, wheel: float) -> int:
        d = wheel - 50.0
        return (1 if d > 0 else -1) if abs(d) >= self.cfg.lock_d else 0

    def apply(self, frame, t: float, wheel: float, speed: float, state: str, board_frac: float) -> tuple[float, float, str]:
        c = self.cfg
        gap = self.t_prev is not None and t - self.t_prev >= c.gap_s
        self.t_prev = t
        yaw = self.gyro.update(frame) if not gap else (self.gyro.reset() or 0.0)
        self.tracked_n = self.tracked_n + 1 if state == "TRACKING" else 0

        if gap:                                             # 1. freeze: the next frames may be corrupted
            self.settle_until = t + c.settle_s
            self.fired["freeze"] += 1
            self.run_side, self.run_rot = 0, 0.0
        if self.safe_stop:
            return self._out(50.0, 0.0, "safe")
        if t < self.settle_until:
            return self._out(50.0, 0.0, "freeze")

        if t < self.look_until:                             # 2/3. stopped, looking
            return self._out(50.0, 0.0, self.look_kind)
        if self.look_kind == "spin" and self.tracked_n < 2 and t < self.look_start + c.look_max_s:
            return self._out(50.0, 0.0, "spin")
        if self.look_kind == "edge":                        # look time over: go on only with line + board ahead
            if self.tracked_n >= 2 and board_frac >= c.edge_resume_frac:
                self.look_kind, self.edge_t0 = "", None
            elif self.edge_t0 is not None and t - self.edge_t0 >= c.max_edge_wait_s:
                self.safe_stop = True
                self.fired["safe"] += 1
                return self._out(50.0, 0.0, "safe")
            else:
                return self._out(50.0, 0.0, "edge")
        elif self.look_kind == "spin":
            self.look_kind = ""

        # gyro run: continuous lock to one side (short blips allowed), rotation toward that side
        side = self._sent_lock_side(wheel) if speed > 0.0 else 0
        if side and side == self.run_side:
            self.run_off_t = None
        elif side:
            self.run_side, self.run_rot, self.run_off_t = side, 0.0, None
        elif self.run_side:
            if self.run_off_t is None:
                self.run_off_t = t
            elif t - self.run_off_t > c.lock_gap_s:
                self.run_side, self.run_rot, self.run_off_t = 0, 0.0, None
        if self.run_side:
            self.run_rot += yaw * self.run_side
        self.last_rot = self.run_rot

        if self.run_side and self.run_rot >= c.cap_deg:      # 2. spin
            self.fired["spin"] += 1
            self.run_side, self.run_rot = 0, 0.0
            self.look_until, self.look_kind, self.look_start = t + c.look_s, "spin", t
            return self._out(50.0, 0.0, "spin")

        at_lock = self._sent_lock_side(wheel) != 0
        floor = board_frac < c.edge_frac and speed > 0.0 and at_lock and state != "TRACKING"
        self.edge_cnt = self.edge_cnt + 1 if floor else 0
        if c.edge_stop and self.edge_cnt >= c.edge_n:                        # 3. floor ahead in a blind lock
            self.fired["edge"] += 1
            self.edge_cnt = 0
            self.look_until, self.look_kind, self.edge_t0 = t + c.look_s, "edge", t
            self.run_side, self.run_rot = 0, 0.0
            return self._out(50.0, 0.0, "edge")
        return self._out(wheel, speed, "")

    def _out(self, wheel: float, speed: float, tag: str) -> tuple[float, float, str]:
        self.last_tag = tag
        return wheel, speed, tag
