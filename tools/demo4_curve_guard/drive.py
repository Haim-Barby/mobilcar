"""Pink board demo 4. Keep demo 2's guards and check the dash geometry at turn entry."""

import argparse
import csv
from collections import deque
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mobilcar import asg_engine, demo17, pipeline
from mobilcar.config import load_config
from mobilcar.curve_lane import CurveResult

PROFILE = ROOT / "config/universal_pink_curveside.json"


class PinkBalance:
    """Follow camera exposure shifts using only pink pixels near the car."""

    def __init__(self):
        self.gains = None
        self.share = 0.0

    def update(self, frame):
        # On the hallway run auto exposure kept changing after the first 8 frames.
        # Sample one pixel per 4x4 block. Exclude black strokes, glare and grey floor.
        pixels = frame[frame.shape[0] * 3 // 4::4, ::4].reshape(-1, 3).astype(np.float32)
        b, g, r = pixels.T
        pink = ((r > 65) & (r > 1.25 * g) & (r > 1.1 * b)
                & (b > 1.02 * g) & (b > 0.43 * r))
        self.share = float(pink.mean())
        if self.share > 0.25:
            # Keep the paper bright enough for the ink detector's contrast threshold.
            color = np.median(pixels[pink], axis=0)
            gains = np.clip(200.0 / np.maximum(color, 1), 1, 3)
            self.gains = gains if self.gains is None else 0.7 * self.gains + 0.3 * gains
        return self.gains


class BoardStop:
    """Ignore brief gaps. After a board exit require stable tracking before moving."""

    def __init__(self):
        self.stopped = True
        self.since = None

    def update(self, t, pink, tracking, lost=False):
        if lost:
            self.stopped = True
            self.since = None
            return True
        transition = (pink >= 0.60 and tracking) if self.stopped else pink < 0.18
        if not transition:
            self.since = None
        elif self.since is None:
            self.since = t
        elif t - self.since >= 0.15:
            self.stopped = not self.stopped
            self.since = None
        return self.stopped


class CurveGuard:
    """Check fresh paths, since the detector can repeat one sharp-turn cue for 250 ms."""

    def __init__(self, cfg):
        self.base = demo17.CurveSide(cfg)
        self.bends = deque()  # (time, side, confirmed by a fitted circle)
        self.pending = self.lock = 0
        self.started = 0.0
        self.tag = ""

    def observe(self, t, cr):
        if cr.source != "center" or len(cr.chain) < 3 or abs(cr.path_turn_deg) < 25:
            return
        bend = asg_engine.AsgPipeline.bend_ahead(cr, 0.25)
        side = 1 if cr.path_turn_deg > 0 else -1
        tight = (len(cr.chain) >= 4 and bend is not None and side * bend[0] >= 25
                 and 0.04 <= bend[1] <= 0.25)
        self.bends.append((t, side, tight))

    def direction(self, t):
        while self.bends and t - self.bends[0][0] > 0.25:
            self.bends.popleft()
        if len(self.bends) < 2 or t - self.bends[-1][0] > 0.15:
            return 0
        side = self.bends[-1][1]
        if any(s != side for _, s, _ in self.bends) or not any(ok for _, _, ok in self.bends):
            return 0
        return side

    def steer(self, wheel, t, mode, tracked, far, near, cr):
        self.tag = ""
        first = mode == "hold" and not self.base.in_hold
        wheel, _ = self.base.apply(wheel, t, mode, tracked, far)
        self.base.note(t, cr)  # demo 2 uses votes up to the previous frame
        if cr is None:  # no moving command on this frame
            self.bends.clear()
            self.pending = self.lock = 0
            return wheel

        if mode != "hold":
            self.pending = self.lock = 0
            if not tracked:
                self.bends.clear()
                return wheel
            self.observe(t, cr)
            side = self.direction(t)
            # Two consecutive tight fits can soften steering even if an older,
            # weaker bend disagreed. A HOLD reversal still needs unanimity.
            if not side and len(self.bends) >= 2 and self.bends[-1][0] == t:
                prev, current = self.bends[-2], self.bends[-1]
                if prev[2] and current[2] and prev[1] == current[1] == cr.turn:
                    side = cr.turn
            # While tracking, only soften a counter-steer. Never force a turn here.
            if (side and abs(near) <= 0.5 and abs(far) < self.base.cfg.cs_pre_ef
                    and (wheel - 50) * side < -15 and cr.source == "center" and len(cr.chain) >= 4
                    and cr.path_turn_deg * side >= 25 and cr.e_far is not None and cr.turn * side >= 0
                    and (cr.e_far * side >= 0.2 or
                         (cr.turn == side and cr.path_turn_deg * side >= 40 and cr.e_far * side >= -0.4))):
                self.tag = "/ease"
                return 50 - 5 * side
            return wheel

        cfg = self.base.cfg
        if first:
            side = self.direction(t)
            self.bends.clear()
            self.started = t
            if self.base.pre_ok and (wheel - 50) * side <= -cfg.cs_d:
                self.pending = side
        if self.base.active and not self.lock:
            self.pending = 0
            if t - self.base.t0 <= cfg.cs_max_s:
                self.tag = "/cside"
            return wheel

        # A moderate bend alone cannot reverse a HOLD. The dashes must also
        # cross to the predicted side in the first 160 ms of this HOLD.
        side = self.pending
        if side:
            if (t - self.started > 0.16 or cr.turn * side < 0 or cr.path_turn_deg * side <= -25
                    or (wheel - 50) * side > -cfg.cs_d):
                self.pending = 0
            elif (cr.source == "center" and len(cr.chain) >= 4
                  and cr.e_far is not None and cr.e_far * side >= 0.4):
                self.pending, self.lock = 0, side
            else:
                self.tag = "/wait"
                return 50 - 5 * side
        if self.lock and t - self.started <= cfg.cs_max_s:
            self.tag = "/arc"
            return cfg.wheel_right if self.lock > 0 else cfg.wheel_left
        return wheel


class CurrentCurve(asg_engine.CurveAdapter):
    """Expose this frame's measurements to hold_flip before the spin guard runs."""

    sample = None

    def clamp(self, wheel, e_near, cr: CurveResult, t=0.0):
        self.sample = (e_near, cr)
        return super().clamp(wheel, e_near, cr, t)


class Demo4Pipeline(asg_engine.AsgPipeline):
    def __init__(self, cfg):
        super().__init__(cfg)
        settings = demo17.load_demo17(PROFILE)
        self.mirror = demo17.MirrorGuard(settings)
        self.guard = CurveGuard(settings)
        self.curve = CurrentCurve(self.curve.cfg, self.inner)
        self.balance = PinkBalance()
        self.board_stop = BoardStop()
        self.decisions = []

    def hold_flip(self, wheel, t, mode, tracked, e_far=0.0):
        original = super().hold_flip(wheel, t, mode, tracked, e_far)
        near, cr = self.curve.sample or (0.0, None)
        # A one-frame relock outside the lane at 47.98 s pointed across the
        # previous turn. Wait for a second tracked frame before trusting it.
        outlier = (tracked and self._last_hold and abs(near) > 1 and abs(e_far) > 2
                   and (self._last_wheel - 50) * e_far < 0)
        wheel, _ = self.mirror.apply(original, t, mode, tracked, 0.0 if outlier else e_far)
        wheel = self.guard.steer(wheel, t, mode, tracked, e_far, near, cr)
        if wheel != original:
            self._set_history(t, wheel=wheel)
        return wheel

    def step(self, frame, t, *, render=True):
        self.curve.sample = None
        result = super().step(frame, t, render=False)
        result.detection.source += ("/mirror" if self.mirror.active else "") + self.guard.tag
        c, cr = result.command, result.curve
        tracking = c.state == "TRACKING" and result.tier <= 1 and abs(c.e_near) <= 0.9
        if self.board_stop.update(t, self.balance.share, tracking, c.state == "LOST"):
            c.wheel, c.speed, c.state = 50.0, 0.0, "LOST"
            self._last_wheel = c.wheel
            self._set_history(t, wheel=c.wheel, speed=c.speed)
            result.detection.source += "/board-stop"
        if cr is not None:
            self.decisions.append((t, c.state, result.detection.source, c.pd_wheel, c.wheel, c.speed,
                                   c.e_near, c.e_far, len(cr.chain), cr.e_far, cr.path_turn_deg, cr.turn,
                                   self.balance.share))
        if render:
            self.render_result(result)
        return result

    def save_decisions(self, folder):
        # Keep extra disk writes out of the live control loop.
        with (folder / "curve_guard.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time", "state", "source", "pd_wheel", "wheel", "speed", "near", "far",
                             "dashes", "curve_far", "path_deg", "turn", "pink_share"])
            writer.writerows(self.decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", action="store_true", help="Drive the car and record the run")
    mode.add_argument("--video", help="Offline replay without connecting to the car")
    parser.add_argument("--out", default=str(ROOT / "outputs/demo4_curve_guard"))
    parser.add_argument("--max-frames", type=int, help="Limit offline replay")
    args = parser.parse_args()

    cfg = load_config(PROFILE)
    pipe = Demo4Pipeline(cfg)
    # The shared runners import their factory at call time in this process.
    factory = asg_engine.make_pipeline
    try:
        asg_engine.make_pipeline = lambda cfg: pipe
        if args.drive:
            folder = pipeline.run_live(cfg.video.rtsp_url, cfg, args.out, drive=True, record=True)
        else:
            folder = pipeline.run_video(args.video, cfg, args.out, record=True, max_frames=args.max_frames)
    finally:
        asg_engine.make_pipeline = factory
    pipe.save_decisions(folder)
    if args.drive and sys.platform == "darwin":
        import subprocess
        subprocess.run(["open", str(folder)], check=False)


if __name__ == "__main__":
    main()
