"""Demo 17 (v12.0): the mirror guard, on top of demo 16 (v11.0 wide U entry).

Only run_demo17.py loads this module; every other demo, config and shared module is unchanged.

The problem (sim study 2026-12-11, 24 runs of demo 16): when the line runs out of the picture in a sharp turn,
ASG4's edge tracker switches to HOLD and its first HOLD frame often reads the line MIRRORED to the other side of
the car: the last good frame had the far point at e_far +2.4..+6.7 (line well to the right, a right turn), the
first HOLD frame at -4..-8 (far left). The HOLD then steers full LEFT in the middle of the right hump and the car
leaves the road. This was 9 of the 15 exits of demo 16 in the sim, and the same pattern shows in the real videos
(the hump at track 170 cm in runs 20:17 and 20:58).

The guard: if the first HOLD frame's e_far has the opposite sign to the last tracked frame's e_far, the last
tracked |e_far| was at least pre_ef and the jump is at least jump, the reading is treated as a mirror image and
the wheel is held at the lock on the LAST TRACKED side (full right / full left) until the line is tracked again,
for at most max_s. Over 993 HOLD episodes in the sim it fired 16 times; it was right 15 times, and once on a
near-straight. Over 8 real videos (open loop) it fired 0-4 times per run.

Settings come from the config's "_demo17" section (config/real_car_v12_mirror.json). load_config() skips
sections whose names start with "_", so run.py and the other demos never see them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import asg_engine


@dataclass
class MirrorGuardConfig:
    enabled: bool = True
    pre_ef: float = 1.0     # last tracked |e_far| at least this (lane widths): the turn was clearly to one side
    jump: float = 2.0       # first HOLD e_far at least this far from it, on the other side
    max_s: float = 2.0      # hold the lock at most this long (the sim hump takes ~1.8 s; spin guard is 4.5 s)
    wheel_right: float = 100.0
    wheel_left: float = 0.0
    # Bend veto (2026-12-13, demo 13; 0 = off = the original guard). The guard does not arm when the curve lane (circle
    # fit of the centre line on the ground, AsgPipeline.bend_ahead) saw a sharp bend to the OTHER side within the last
    # veto_s: a bend of >= veto_deg with a radius <= veto_r m. Run 16:30 (15.7 s): at a LEFT U entry the curve lane read
    # -10..-18 deg / 0.06-0.12 m, then ONE tracked frame jumped to e_far +2.0 and the guard held full RIGHT: off the
    # board. Where the same one-frame jump was a real right turn (12:15 68.2 s, 14:29 19.8 / 31.6 s) the curve lane
    # had just read +35..+82 deg / 0.07-0.12 m, so those keep the guard.
    veto_s: float = 0.0
    veto_deg: float = 10.0
    veto_r: float = 0.29
    # Hold side (2026-12-13, demo 16; side_s 0 and wait_s 0 = off). Runs 17:17/17:18 (demo 15): every fall was the
    # sharp U right after a bend the other way (the sign U): the car went blind while ASG4's far point still pointed
    # into the old bend, and the HOLD steered full lock the wrong way.
    # Both rules act only when the last tracked wheel was not yet committed (|wheel - 50| < wait_d): a HOLD that
    # follows a wheel already at the lock keeps the old behaviour (replay: the curve lane misreads some real right
    # turns as sharp LEFT bends for single frames).
    # (1) side_s > 0: the curve lane (circle fit of the centre path on the ground, also read during HOLD) bends of
    #     >= side_deg with radius <= side_r seen within the last side_s vote +1 (right) / -1 (left); if the net vote
    #     is at least side_votes, the HOLD steers full lock to that side.
    # (2) wait_s > 0: otherwise the HOLD keeps the last tracked wheel for its first wait_s instead of locking, so a
    #     deciding frame (bend readings or a tracked line) can come.
    side_s: float = 0.0
    side_deg: float = 30.0
    side_r: float = 0.30
    side_view: float = 0.30
    side_votes: int = 2
    wait_s: float = 0.0
    wait_d: float = 35.0
    # Curve side (2026-12-13 21:32, demo 2 on top of the basic version; cs_s 0 = off). Run 21:32: both spins were the
    # end of the left bend before the RIGHT U by the sign: ASG4's far point read LEFT, the line went blind and the HOLD
    # kept full LEFT ~2 s (a full circle), while the curve lane saw the right U the whole time (turn cue R88, e_far
    # +0.1..+1.6). A curve-lane reading votes for a side: its turn cue (-1 / +1) if it has one, otherwise the sign
    # of its e_far when it is confident (dashes or both edges) and |e_far| >= cs_ef. During a HOLD whose wheel is
    # at least cs_d off centre, if the net vote of the last cs_s is >= cs_votes for the OTHER side, the wheel is
    # locked on the curve lane's side and KEPT until the line is tracked again (at most cs_max_s), whatever later
    # votes say (demo 3's hold side let go after 0.3 s when its window ran out).
    cs_s: float = 0.0
    cs_ef: float = 0.6
    cs_votes: int = 2
    cs_d: float = 25.0
    cs_max_s: float = 2.0
    cs_pre_s: float = 0.3       # ... and only if the tracked wheel of the last cs_pre_s before the HOLD was NOT already a
    cs_pre_d: float = 35.0      # lock: |mean - 50| < cs_pre_d (all-day replay: HOLDs that continue a full-lock turn
                                # were flipped 15 times, e.g. 12:15 6.9 s; the 21:32 spins came from a wheel at 20-35)
    cs_pre_ef: float = 1.2      # ... and ASG4's far point in the last 3 tracked frames was not clearly to one side either:
                                # max |e_far| < cs_pre_ef (replay: in real right turns ASG4 read +1.6..+2.9 and the curve
                                # lane mirrored to LEFT in the last frames -> wrong flips; the spins: -0.6..-1.04).
                                # Also no fire if the window holds a sharp-turn cue for the HOLD's OWN side too
                                # (13:23 42.2 s: cue R61 then mirrored L63 within 0.3 s).
    cs_pre_ef_jump: float = 0.0  # Demo 51 (2026-12-14, run 19:44 demo 50 52.3 s; 0 = off = demos 2-50): before the cs_pre_ef
                                # max, drop a frame whose e_far is >= cs_pre_ef_jump away from the median of the last 3
                                # (one ASG4 jump frame), so it cannot block the curve side for the whole HOLD (19:44:
                                # +0.63, +0.49, then one -3.0 -> 3 anchored turn-R votes ignored, full LEFT 2 s off the
                                # board). Not a plain median: 12-13 16:20 17.9 s a real right bend read +0.91 +1.08 +1.39
                                # and must still block (replay of 48 runs).
    cs_need_turn: bool = True   # fire only if at least one of the votes is the curve lane's sharp-turn cue (>= 60 deg):
                                # replay 21:32 18.08 s, e_far votes +0.6..+0.9 alone mid-way through the left bend
    # Demo 8 (2026-12-14, run 12:34 lap 1; 0 = off = demos 2-7). A HOLD ends only after cs_blip_n tracked frames in a
    # row. Run 12:34 10.03 s: the curve side locked RIGHT for one frame, then ONE tracked ASG4 frame (conf 0.75, far
    # -0.62) ended the HOLD; the next HOLD re-checked cs_pre_d, which now included that frame (|14.2 - 50| = 35.8 >
    # 35) -> no curve side -> stale far LEFT 1.9 s -> off the board (laps 2 and 3 at the same spot had no such frame:
    # right lock, fine). With this, fewer than cs_blip_n tracked frames are a blip: the HOLD's first-frame decision
    # (pre_ok) and a fired side are kept, and a fired side stays locked during the blip itself (same continuity idea
    # as the contra gate: real re-acquisitions last 10-15 frames, false ones 1-2).
    cs_blip_n: int = 0
    # Demo 9 ANCHOR (2026-12-14, run 13:25 of demo 8; cs_anchor_z 0 = off = demos 2-8). A curve-lane reading votes for
    # the curve side only if its dash chain STARTS at the car: first dash <= cs_anchor_z m ahead of the rear axle and
    # <= cs_anchor_x m to the side. Run 13:25 lap 1 (6.70 s) the chain lay on ANOTHER part of the track that crossed
    # in front of the car (first dash 0.14-0.17 m ahead, the "two lines" of the overlay) and its right cue locked full
    # RIGHT 1.3 s during a correct left HOLD -> off the board; 15.56 s the chain started 0.06-0.10 m to the side (the
    # next line over) -> full right 0.5 s onto the edge. Every curve-side fire that saved a run (21:32 x2, 12:34 laps
    # 1-2, 13:23) had its chain starting 0.09-0.12 m ahead and within 0.04 m to the side.
    cs_anchor_z: float = 0.0
    cs_anchor_x: float = 0.05
    # Demo 9 anchored turn clamp (ac_z 0 = off). While ASG4 is tracking (not HOLD) and the curve lane shows a sharp
    # turn cue whose dash chain is anchored (same test: first dash <= ac_z ahead, <= ac_x aside), the wheel may not
    # steer more than ac_allow % to the OTHER side, unless the car is already ac_e_max lane widths on the turn's inside.
    # Run 13:25, the right U by the sign after the left bend (25.0, 36.05, 58.8 s, every lap): the anchored cue R70-87
    # came 0.2-0.4 s before ASG4's far point changed side, the wheel stayed LEFT 19-31 meanwhile, the car entered the
    # U from its outside and the HOLD carried it onto the board's edge. (The old v4 turn_clamp acted on any cue,
    # including chains on another part of the track, and was worse in the sim.)
    ac_z: float = 0.0
    ac_x: float = 0.05
    ac_allow: float = 5.0
    ac_e_max: float = 0.5
    ac_ef: float = 0.8          # ... and never while ASG4's own far point is >= ac_ef lane widths on the OTHER side: run
                                # 13:25 36.43-36.56 the curve lane still held an old LEFT cue (turn_hold_s) while ASG4
                                # read the right U at +0.9..+1.2; a clamp there would have blocked the U turn-in
    # Turn budget (2026-12-13 21:59, demo 5 = demo 2 + this; tb_left 0 and tb_right 0 = off). On the pink board the
    # only left turn is the U at the bottom; the sharp right hump by the sign comes right after it. Every known
    # fall there (16:20 7.6 + 56.5, 17:17 53.7, 17:18 15.4, 21:32 19.95, 21:59 46.4 + 69.8) was a HOLD at full LEFT
    # that started after the car had already steered left for 1.8-1.9 s (full-lock seconds) in the last 2.5 s:
    # the U was already done. Left HOLDs inside the U itself and everywhere else stay below 1.75 (all 31 runs of
    # the day, 212 left HOLDs). Rule: on the FIRST frame of a HOLD whose wheel is at least cs_d to one side, if the
    # sent wheel's net steer to that side over the last tb_s (sum of |wheel-50|/50 * dt, the other side counts
    # negative, stopped frames not counted) is >= tb_left (left) / tb_right (right), the HOLD locks to the OTHER side
    # until the line is tracked again (at most tb_max_s). It runs last, after the mirror guard and the curve side.
    tb_s: float = 2.5
    tb_left: float = 0.0
    tb_right: float = 0.0
    tb_max_s: float = 2.0
    # Demo 6 (2026-12-13, after run 22:23): tb_acc True = the WHOLE-TURN budget, both sides. Run 22:23 showed the
    # demo 5 rule never fired: the left U was split into two HOLDs by one tracked frame steering right (net 1.52 <
    # 1.75), and the same fault happened on the RIGHT (4.5 s full right after the top-right U = 360 spin; 3 s full
    # right after the sign hump into the middle of the board). With tb_acc: the turn's steer is summed backwards
    # from now (|wheel-50|/50 * dt of frames steering at least tb_d to that side, at most tb_w s back; frames near
    # straight add nothing but do not end the turn; the turn ends only where the wheel was on the OTHER side
    # (>= tb_d) for tb_gap s in a row, so one tracked frame the other way does not reset it). It is checked on EVERY
    # HOLD frame at a lock (not only the first), so it also cuts a HOLD that runs too long. Over budget (tb_left /
    # tb_right) -> lock to the other side until tracked again (at most tb_max_s). tb_s is not used then.
    tb_acc: bool = False
    tb_d: float = 20.0
    tb_gap: float = 0.4
    tb_w: float = 4.0
    tb_net_left: float = 0.0    # with tb_acc: ALSO the demo 5 rule (first HOLD frame, net left over tb_s >= this);
                                # demo 6 keeps 1.75 because it fires ~1 s earlier in the classic case after the left U
    # Demo 7 STEADY (2026-12-14, research over all 38 runs of 2026-12-13; gate_hold_s 0 = off). Physical continuity:
    # the line cannot jump from one side of the car to the other between two frames (the car turns <= ~4 deg a frame).
    # Runs 22:48 (4.40, 11.90, 28.02 s), 21:59 (7-10 s) and 22:51: after a blind turn of >= 0.2 s to one side, ASG4
    # accepted 1-3 frames of a line far on the OTHER side (|e_far| 2.2-3.9: the outer border / another part of the
    # track); the PD steered there and the flip + mirror guards LOCKED that side for up to 2 s -> off the board.
    # Over all runs, such contra-side readings that were real persisted (10-15 frames); the false ones lasted 1-2.
    # Rule: on a HOLD frame after the SENT wheel has been at least cs_d to side X for gate_hold_s .. gate_run_max_s
    # (tracked and blind frames alike), for gate_window_s a tracked frame with e_far on the other side beyond gate_ef
    # lane widths is not believed until gate_n such frames came within gate_count_s; meanwhile the HOLD goes on (lock
    # to X) and the guards see a HOLD. Sim (x_home_rev): after > gate_run_max_s at a lock the car has turned too far
    # and a single frame on the other side is the real line (demo 2's mirror guard saved those runs on it); a real
    # line also came back as 2 + 2 frames with HOLD frames between them, so the frames are counted in a window.
    gate_hold_s: float = 0.0
    gate_ef: float = 1.2
    gate_n: int = 3
    gate_count_s: float = 0.4
    gate_run_max_s: float = 2.5
    gate_window_s: float = 0.8
    # Adaptive board white balance (wb_rate 0 = off = the fixed gains of the first 8 frames). Run 22:50/22:51
    # (hallway): the gains from the start spot made the board green later (B,G,R ~ 201,244,170, saturation ~75 >
    # the curve lane's paper limit 60): the curve lane was blind 80-90 % of the run (31 % in run 22:48). Each frame
    # the board colour (bright half of the lowest quarter) moves the gains by wb_rate toward neutral, but only while
    # that colour, with the current gains, is already near neutral (max/min channel <= wb_ratio_max: the board, not
    # the floor) and its brightness is within wb_v_lo..wb_v_hi of the board at the start.
    wb_rate: float = 0.0
    wb_ratio_max: float = 1.6
    wb_v_lo: float = 0.5
    wb_v_hi: float = 1.6


def anchored(cr, z_max: float, x_max: float) -> bool:
    """Demo 9: the curve lane's dash chain starts at the car (first dash <= z_max m ahead, <= x_max m aside), so its
    cues belong to the car's own lane and not to another part of the track seen across the board."""
    ch = getattr(cr, "chain", None)
    if ch is None or len(ch) == 0:
        return False
    return float(ch[0][1]) <= z_max and abs(float(ch[0][0])) <= x_max


def anchored_clamp(cad, wheel: float, e_near: float, cr, e_far: float = 0.0) -> float:
    """Demo 9 (ac_*): no steering against an anchored sharp-turn cue while ASG4 is tracking (see MirrorGuardConfig)."""
    c = _installed
    if cr is None or cr.turn == 0 or getattr(cad.inner.edge_track, "mode", "") == "hold":
        return wheel
    if not anchored(cr, c.ac_z, c.ac_x) or e_far * cr.turn <= -c.ac_ef:
        return wheel
    if cr.turn > 0 and wheel < 50.0 - c.ac_allow and e_near > -c.ac_e_max:
        return 50.0 - c.ac_allow
    if cr.turn < 0 and wheel > 50.0 + c.ac_allow and e_near < c.ac_e_max:
        return 50.0 + c.ac_allow
    return wheel


class HoldSide:
    """Per-pipeline state of the demo 16 hold-side rules; apply() runs after the mirror guard."""

    def __init__(self, cfg: MirrorGuardConfig):
        self.cfg = cfg
        self.bends: list[tuple[float, int]] = []    # (t, side) of the sharp bends the curve lane saw, last side_s
        self.last_w = 50.0                           # wheel of the last tracked frame
        self.hold_t0: float | None = None
        self.uncommitted = False
        self.tag = ""
        self.fired = 0
        self.waited = 0

    def note(self, t: float, cr) -> None:
        c = self.cfg
        b = asg_engine.AsgPipeline.bend_ahead(cr, c.side_view) if cr is not None else None
        if b is not None and abs(b[0]) >= c.side_deg and b[1] <= c.side_r:
            self.bends.append((t, 1 if b[0] > 0.0 else -1))
        self.bends = [x for x in self.bends if t - x[0] <= c.side_s]

    def apply(self, wheel: float, t: float, mode: str, tracked: bool) -> tuple[float, bool]:
        c = self.cfg
        if mode != "hold":
            self.hold_t0, self.tag = None, ""
            if tracked:
                self.last_w = wheel
            return wheel, False
        if self.hold_t0 is None:
            self.hold_t0 = t
            self.uncommitted = abs(self.last_w - 50.0) < c.wait_d
        if not self.uncommitted:
            self.tag = ""
            return wheel, False
        vote = sum(sd for tb, sd in self.bends if t - tb <= c.side_s) if c.side_s > 0.0 else 0
        if abs(vote) >= c.side_votes:
            lock = c.wheel_right if vote > 0 else c.wheel_left
            if self.tag != "side":
                self.fired += 1
            self.tag = "side"
            return lock, lock != wheel
        if t - self.hold_t0 < c.wait_s:
            if self.tag != "wait":
                self.waited += 1
            self.tag = "wait"
            return self.last_w, self.last_w != wheel
        self.tag = ""
        return wheel, False


def _pre_ef(pre: list[tuple[float, float]], jump: float = 0.0) -> float:
    """Max |e_far| of the frames before a HOLD (the curve side's cs_pre_ef check); demo 51 (jump > 0) first drops frames
    whose e_far is >= jump away from the median (one ASG4 jump frame)."""
    e = [ef for _, ef in pre]
    if jump > 0.0 and len(e) >= 3:
        med = sorted(e)[len(e) // 2]
        e = [x for x in e if abs(x - med) < jump] or e
    return max(abs(x) for x in e)


class CurveSide:
    """Per-pipeline state of the demo 2 (basic version + curve side) rule; apply() runs after the mirror guard."""

    def __init__(self, cfg: MirrorGuardConfig):
        self.cfg = cfg
        self.votes: list[tuple[float, int, bool]] = []    # (t, side, is a turn cue) of the curve lane's readings
        self.side = 0                               # != 0: locked on this side for the rest of this HOLD
        self.t0 = 0.0
        self.fired = 0
        self.tracked: list[tuple[float, float, float]] = []   # (t, wheel, ASG4 e_far) of the last tracked frames
        self.in_hold = False
        self.pre_ok = False                             # decided on the first HOLD frame
        self.blip = 0                                   # demo 8: tracked frames in a row inside a HOLD
        self.blipping = False                           # demo 8: this frame is a blip with a fired side kept locked
        self.blips = 0                                  # demo 8: blips that kept a fired side

    def note(self, t: float, cr) -> None:
        c = self.cfg
        if cr is not None and (c.cs_anchor_z <= 0.0 or anchored(cr, c.cs_anchor_z, c.cs_anchor_x)):
            if cr.turn:
                self.votes.append((t, 1 if cr.turn > 0 else -1, True))
            elif cr.source in ("center", "edges") and cr.e_far is not None and abs(cr.e_far) >= c.cs_ef:
                self.votes.append((t, 1 if cr.e_far > 0.0 else -1, False))
        self.votes = [v for v in self.votes if t - v[0] <= c.cs_s]

    def apply(self, wheel: float, t: float, mode: str, tracked: bool = True, e_far: float = 0.0) -> tuple[float, bool]:
        c = self.cfg
        self.blipping = False
        if mode != "hold":
            if c.cs_blip_n > 0 and self.in_hold and tracked:
                self.blip += 1
                self.tracked.append((t, wheel, e_far))  # as in demo 7: a later HOLD's pre check sees these frames
                self.tracked = [x for x in self.tracked if t - x[0] <= c.cs_pre_s]
                if self.blip < c.cs_blip_n:            # a blip: the HOLD goes on
                    if self.side != 0 and t - self.t0 <= c.cs_max_s:
                        if self.blip == 1:
                            self.blips += 1
                        self.blipping = True
                        lock = c.wheel_right if self.side > 0 else c.wheel_left
                        return lock, lock != wheel
                    return wheel, False
                self.side, self.in_hold, self.blip = 0, False, 0   # cs_blip_n tracked frames in a row: HOLD over
                return wheel, False
            self.side, self.in_hold, self.blip = 0, False, 0
            if tracked:
                self.tracked.append((t, wheel, e_far))
                self.tracked = [x for x in self.tracked if t - x[0] <= c.cs_pre_s]
            return wheel, False
        self.blip = 0
        if not self.in_hold:                        # first HOLD frame: was the car already at a lock before it?
            self.in_hold = True
            pre = [(w, ef) for tw, w, ef in self.tracked if t - tw <= c.cs_pre_s + 0.15]
            self.pre_ok = c.cs_pre_s <= 0.0 or (
                bool(pre) and abs(sum(w for w, _ in pre) / len(pre) - 50.0) < c.cs_pre_d
                and _pre_ef(pre[-3:], c.cs_pre_ef_jump) < c.cs_pre_ef)
        if self.side == 0 and self.pre_ok:
            hold = wheel - 50.0
            recent = [(sd, turn) for tv, sd, turn in self.votes if t - tv <= c.cs_s]
            vote = sum(sd for sd, _ in recent)
            turn_ok = (not c.cs_need_turn or any(turn and sd * vote > 0 for sd, turn in recent)) and not any(
                turn and sd * hold > 0 for sd, turn in recent)
            if abs(hold) >= c.cs_d and abs(vote) >= c.cs_votes and vote * hold < 0.0 and turn_ok:
                self.side, self.t0 = (1 if vote > 0 else -1), t
                self.fired += 1
        if self.side == 0 or t - self.t0 > c.cs_max_s:
            return wheel, False
        lock = c.wheel_right if self.side > 0 else c.wheel_left
        return lock, lock != wheel

    @property
    def active(self) -> bool:
        return self.side != 0


class TurnBudget:
    """Per-pipeline state of the demo 5 turn budget; apply() runs after the curve side, note() after each step."""

    def __init__(self, cfg: MirrorGuardConfig):
        self.cfg = cfg
        self.hist: list[tuple[float, float, float]] = []   # (t, sent wheel, sent speed)
        self.in_hold = False
        self.side = 0                                       # != 0: locked on this side for the rest of this HOLD
        self.t0 = 0.0
        self.fired = 0

    def note(self, t: float, wheel: float, speed: float) -> None:
        self.hist.append((t, wheel, speed))
        keep = (self.cfg.tb_w if self.cfg.tb_acc else self.cfg.tb_s) + 0.5
        self.hist = [x for x in self.hist if t - x[0] <= keep]

    def turn(self, t: float, side: int) -> float:
        """Demo 6: steer to `side` (+1 right, -1 left) of the current turn, full-lock seconds (see tb_acc)."""
        c = self.cfg
        a = opp = 0.0
        h = self.hist
        for j in range(len(h) - 1, -1, -1):
            ta, w, s = h[j]
            if ta >= t:
                continue
            if t - ta > c.tb_w:
                break
            dt = (h[j + 1][0] if j + 1 < len(h) else t) - ta
            d = (w - 50.0) * side
            if d <= -c.tb_d:
                opp += dt
                if opp >= c.tb_gap:
                    break
            else:
                opp = 0.0
                if s > 0.0 and d >= c.tb_d:
                    a += d / 50.0 * dt
        return a

    def net_left(self, t: float) -> float:
        """Net left steer (full-lock seconds) of the sent wheel over the last tb_s; right counts negative."""
        n = 0.0
        for (ta, w, s), (tb, _, _) in zip(self.hist, self.hist[1:]):
            if t - self.cfg.tb_s <= ta < t and s > 0.0:
                n += (50.0 - w) / 50.0 * (tb - ta)
        return n

    def apply(self, wheel: float, t: float, mode: str) -> tuple[float, bool]:
        c = self.cfg
        if mode != "hold":
            self.side, self.in_hold = 0, False
            return wheel, False
        if c.tb_acc:                                # demo 6: every HOLD frame, both sides, whole turn
            hold = wheel - 50.0
            if self.side == 0 and abs(hold) >= c.cs_d:
                side = 1 if hold > 0.0 else -1
                budget = c.tb_right if side > 0 else c.tb_left
                first = not self.in_hold
                if budget > 0.0 and self.turn(t, side) >= budget:
                    self.side, self.t0 = -side, t
                    self.fired += 1
                elif first and side < 0 and c.tb_net_left > 0.0 and self.net_left(t) >= c.tb_net_left:
                    self.side, self.t0 = 1, t
                    self.fired += 1
            self.in_hold = True
        elif not self.in_hold:                      # the first HOLD frame decides
            self.in_hold = True
            hold = wheel - 50.0
            if abs(hold) >= c.cs_d:
                n = self.net_left(t)
                if hold < 0.0 and c.tb_left > 0.0 and n >= c.tb_left:
                    self.side, self.t0 = 1, t
                elif hold > 0.0 and c.tb_right > 0.0 and -n >= c.tb_right:
                    self.side, self.t0 = -1, t
                if self.side:
                    self.fired += 1
        if self.side == 0 or t - self.t0 > c.tb_max_s:
            return wheel, False
        lock = c.wheel_right if self.side > 0 else c.wheel_left
        return lock, lock != wheel

    @property
    def active(self) -> bool:
        return self.side != 0


class ContraGate:
    """Demo 7: physical-continuity gate on the first tracked frames after a blind turn (see gate_* in the config).
    apply() runs BEFORE AsgPipeline.hold_flip and returns (wheel, mode, tracked, e_far): while it rejects a frame,
    mode is "hold", tracked False and the wheel the lock of the turn's side, so the PD, the flip guard and the
    mirror guard all see the HOLD going on."""

    def __init__(self, cfg: MirrorGuardConfig):
        self.cfg = cfg
        self.run_side = 0                   # side of the sent wheel's current run (+1 right, -1 left, 0 near straight)
        self.run_t0 = 0.0
        self.side = 0                       # armed side
        self.armed_until = -1.0
        self.contra: list[float] = []       # times of the contra frames of this arming
        self.active = False
        self.fired = 0

    def _disarm(self) -> None:
        self.side, self.contra = 0, []

    def apply(self, wheel: float, t: float, mode: str, tracked: bool, e_far: float,
              sent_wheel: float) -> tuple[float, str, bool, float]:
        c = self.cfg
        self.active = False
        d = sent_wheel - 50.0
        s = (1 if d > 0.0 else -1) if abs(d) >= c.cs_d else 0
        if s != self.run_side:
            self.run_side, self.run_t0 = s, t
        if mode == "hold":
            run = t - self.run_t0
            if self.run_side and c.gate_hold_s <= run <= c.gate_run_max_s:
                if self.side != self.run_side:
                    self.contra = []
                self.side = self.run_side
                self.armed_until = t + c.gate_window_s
            elif self.run_side and run > c.gate_run_max_s:
                self._disarm()                       # turned too long: the other side is plausible now
            return wheel, mode, tracked, e_far
        if not tracked or self.side == 0:
            return wheel, mode, tracked, e_far
        if t > self.armed_until:
            self._disarm()
            return wheel, mode, tracked, e_far
        if e_far * self.side >= -c.gate_ef:          # not a contra reading: the line is where the turn went
            self._disarm()
            return wheel, mode, tracked, e_far
        self.contra = [x for x in self.contra if t - x <= c.gate_count_s] + [t]
        if len(self.contra) >= c.gate_n:             # persisted: a real line on the other side, believe it
            self._disarm()
            return wheel, mode, tracked, e_far
        if len(self.contra) == 1:
            self.fired += 1
        self.active = True
        lock = c.wheel_right if self.side > 0 else c.wheel_left
        return lock, "hold", False, 2.9 * self.side


class AdaptiveBalance(asg_engine.BoardBalance):
    """Demo 7: asg.view "wb" with gains that follow the board's colour during the run (see wb_* in the config)."""

    def __init__(self, base: asg_engine.BoardBalance, cfg: MirrorGuardConfig):
        super().__init__(base.frames, base.band, base.max_gain)
        self._samples, self.gains = list(base._samples), base.gains
        self.cfg = cfg
        self.v0: float | None = None
        self.updates = 0

    def update(self, frame):
        if self.gains is None:
            g = super().update(frame)
            if self.gains is not None:
                self.v0 = float(np.median(np.array(self._samples), axis=0).max())
            return g
        c = self.cfg
        m = np.maximum(self.board_colour(frame, self.band), 1.0)
        b = m * self.gains
        v = float(m.max())
        if (self.v0 is not None and b.max() / max(b.min(), 1.0) <= c.wb_ratio_max
                and c.wb_v_lo * self.v0 <= v <= c.wb_v_hi * self.v0):
            target = np.clip(m.max() / m, 1.0, self.max_gain)
            self.gains = (1.0 - c.wb_rate) * self.gains + c.wb_rate * target
            self.updates += 1
        return self.gains


class MirrorGuard:
    """Per-pipeline state; apply() runs right after AsgPipeline.hold_flip, before the spin guard and U logic."""

    def __init__(self, cfg: MirrorGuardConfig):
        self.cfg = cfg
        self.last_ef: float | None = None   # e_far of the last tracked (not HOLD) frame
        self.in_hold = False
        self.active = False
        self.side = 0
        self.t0 = 0.0
        self.fired = 0
        self.vetoed = 0
        self.bend: tuple[float, int] | None = None   # (t, side) of the last sharp bend the curve lane saw

    def note_bend(self, t: float, b) -> None:
        """b = AsgPipeline.sharp_last: (turn deg + = right, radius m, ...) or None."""
        c = self.cfg
        if b is not None and abs(b[0]) >= c.veto_deg and b[1] <= c.veto_r:
            self.bend = (t, 1 if b[0] > 0.0 else -1)

    def apply(self, wheel: float, t: float, mode: str, tracked: bool, e_far: float) -> tuple[float, bool]:
        """Returns (wheel, changed)."""
        c = self.cfg
        if mode != "hold":
            self.in_hold = self.active = False
            if tracked:
                self.last_ef = e_far
            return wheel, False
        if not self.in_hold:                         # the first HOLD frame decides
            self.in_hold = True
            p = self.last_ef
            if p is not None and p * e_far < 0.0 and abs(p) >= c.pre_ef and abs(e_far - p) >= c.jump:
                side = 1 if p > 0.0 else -1
                if c.veto_s > 0.0 and self.bend is not None and self.bend[1] == -side and t - self.bend[0] <= c.veto_s:
                    self.vetoed += 1                 # the ground bend says the other way: let the HOLD steer
                else:
                    self.active, self.side, self.t0 = True, side, t
                    self.fired += 1
        if not self.active:
            return wheel, False
        if t - self.t0 > c.max_s:
            self.active = False
            return wheel, False
        lock = c.wheel_right if self.side > 0 else c.wheel_left
        if (wheel - 50.0) * self.side < (lock - 50.0) * self.side:
            return lock, True
        return wheel, False


def load_demo17(path: str | Path) -> MirrorGuardConfig | None:
    """The "_demo17" section of a config file, or None if it has none."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    sec = data.get("_demo17")
    if not sec:
        return None
    mg = sec.get("mirror_guard", {})
    cfg = MirrorGuardConfig(**{k: v for k, v in mg.items() if not k.startswith("_")})
    return cfg if cfg.enabled else None


_installed: MirrorGuardConfig | None = None


def install(cfg: MirrorGuardConfig) -> None:
    """Add the mirror guard to AsgPipeline in THIS process only (run_demo17.py / the sim tools)."""
    global _installed
    if _installed is not None:
        _installed = cfg
        return
    _installed = cfg
    hold_flip = asg_engine.AsgPipeline.hold_flip
    step = asg_engine.AsgPipeline.step
    clamp = asg_engine.CurveAdapter.clamp
    step_v4 = asg_engine._step_v4

    def step_v4_ef(inner, outside, cad, frame, t):
        out = step_v4(inner, outside, cad, frame, t)
        cad.__dict__["_ef_now"] = float(out[0].cmd.e_far)   # ASG4's far point of this frame, for clamp_ac
        return out

    def clamp_ac(self, wheel, e_near, cr, t=0.0):
        wheel = clamp(self, wheel, e_near, cr, t)
        if _installed.ac_z > 0.0:
            wheel = anchored_clamp(self, wheel, e_near, cr, self.__dict__.get("_ef_now", 0.0))
        return wheel

    def hold_flip_mg(self, wheel, t, mode, tracked, e_far=0.0):
        if _installed.gate_hold_s > 0.0:
            cg = self.__dict__.get("_contra_gate")
            if cg is None:
                cg = self.__dict__["_contra_gate"] = ContraGate(_installed)
            wheel, mode, tracked, e_far = cg.apply(wheel, t, mode, tracked, e_far, self._last_wheel)
            if cg.active:
                self._set_history(t, wheel=wheel)
        wheel = hold_flip(self, wheel, t, mode, tracked, e_far)
        g = self.__dict__.get("_mirror")
        if g is None:
            g = self.__dict__["_mirror"] = MirrorGuard(_installed)
        wheel, changed = g.apply(wheel, t, mode, tracked, e_far)
        if changed:
            self._set_history(t, wheel=wheel)      # the delay model replays what is sent
        if _installed.side_s > 0.0 or _installed.wait_s > 0.0:
            hs = self.__dict__.get("_hold_side")
            if hs is None:
                hs = self.__dict__["_hold_side"] = HoldSide(_installed)
            wheel, changed = hs.apply(wheel, t, mode, tracked)
            if changed:
                self._set_history(t, wheel=wheel)
        if _installed.cs_s > 0.0:
            cs = self.__dict__.get("_curve_side")
            if cs is None:
                cs = self.__dict__["_curve_side"] = CurveSide(_installed)
            wheel, changed = cs.apply(wheel, t, mode, tracked, e_far)
            if changed:
                self._set_history(t, wheel=wheel)
        if _installed.tb_left > 0.0 or _installed.tb_right > 0.0:
            tb = self.__dict__.get("_turn_budget")
            if tb is None:
                tb = self.__dict__["_turn_budget"] = TurnBudget(_installed)
            wheel, changed = tb.apply(wheel, t, mode)
            if changed:
                self._set_history(t, wheel=wheel)
        return wheel

    def step_mg(self, frame, t, **kw):
        if _installed.wb_rate > 0.0 and self.balance is not None and not isinstance(self.balance, AdaptiveBalance):
            self.balance = AdaptiveBalance(self.balance, _installed)
        res = step(self, frame, t, **kw)
        cg = self.__dict__.get("_contra_gate")
        if cg is not None and cg.active:
            res.detection.source += "/gate"
            if res.command.state == "TRACKING":
                res.command.state = "HOLD"
            if kw.get("render", True):
                res.overlay = self._draw(res.frame, res)
        g = self.__dict__.get("_mirror")
        if g is not None and _installed.veto_s > 0.0:
            g.note_bend(t, getattr(self, "sharp_last", None))
        if g is not None and g.active:
            res.detection.source += "/mirror"
        hs = self.__dict__.get("_hold_side")
        if hs is None and _installed.side_s > 0.0:
            hs = self.__dict__["_hold_side"] = HoldSide(_installed)
        if hs is not None:
            if hs.tag:
                res.detection.source += "/" + hs.tag
            if _installed.side_s > 0.0:
                hs.note(t, res.curve)              # read every frame, HOLD included; used from the next frame
        if _installed.cs_s > 0.0:
            cs = self.__dict__.get("_curve_side")
            if cs is None:
                cs = self.__dict__["_curve_side"] = CurveSide(_installed)
            if cs.blipping and res.command.state == "TRACKING":   # demo 8: a 1-2 frame blip inside a curve-side HOLD
                res.detection.source += "/cside/blip"
                res.command.state = "HOLD"
                if kw.get("render", True):
                    res.overlay = self._draw(res.frame, res)
            elif cs.active and res.command.state == "HOLD":
                res.detection.source += "/cside"
            cs.note(t, res.curve)                  # read every frame, HOLD included; used from the next frame
        if _installed.tb_left > 0.0 or _installed.tb_right > 0.0:
            tb = self.__dict__.get("_turn_budget")
            if tb is None:
                tb = self.__dict__["_turn_budget"] = TurnBudget(_installed)
            if tb.active and res.command.state == "HOLD":
                res.detection.source += "/budget"
            tb.note(t, res.command.wheel, res.command.speed)   # what is sent; used from the next frame
        return res

    asg_engine.AsgPipeline.hold_flip = hold_flip_mg
    asg_engine.AsgPipeline.step = step_mg
    asg_engine.CurveAdapter.clamp = clamp_ac
    asg_engine._step_v4 = step_v4_ef
