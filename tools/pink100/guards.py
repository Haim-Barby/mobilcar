"""Demo 100 physics-based safety & recovery guards (active ONLY during blind HOLD or on-board LOST).

Zero interference during normal TRACKING — Demo 9's steering and anchored guards remain untouched.
Addresses the 3 exact failure modes proven across Demo 30 (17:27) and Demo 50 (19:44):

  1. EdgeShield (Board-Boundary Safety Guard):
     During blind HOLD, if the car is locked hard toward a side that has NO pink board left
     (brd_side < 0.30) while the OTHER side still has the pink board (brd_other - brd_side >= 0.35)
     for >= 2 consecutive frames, immediately flip full lock toward the pink board.
     -> Eliminates Demo 30's 54.16 s fatal exit (L=0.16, R=0.51) and Demo 50's 29.78 s exit (L=0.28, R=0.97),
        with 0 false triggers over all 6 clean laps of run 15:41.

  2. CurveHoldRescue (Anchored Center-Chain / Sharp-Turn Stale-HOLD Rescue):
     During blind HOLD, if CurveLane casts >= 2 anchored opposite-side votes within 0.35 s
     (high-confidence `center` dash chain >= 3 dashes with |e_far| >= 1.05, or anchored sharp-turn cue)
     with 0 conflicting votes for the HOLD's own side AND the pink board continues on the target side
     (brd_target >= 0.35), flip the stale HOLD to the curve side.
     -> Catches the stale-LEFT HOLD after the left U-turn (Demo 50 30.2 s & 52.4 s, Demo 20 6.3 s & 8.7 s).

  3. LostDeadlockBreaker (On-Board `tier3/stop` Recovery Creep):
     When ASG4 hits its 2.0 s HOLD timeout and freezes at Speed=0 (`LOST`) while the car is STILL
     safely ON the pink board (`board_frac >= 0.45`), creep slowly (Speed=19) turning toward the board
     interior / CurveLane direction for up to 2.5 s so the camera rotates ~20 deg and ASG4 re-locks `tier0`.
     Off-board (`board_frac < 0.45`) ALWAYS stays hard-stopped (`Speed=0`).
     -> Eliminates Demo 50's 5.06 s (11.0 s) and 7.60 s (54.3 s) freezes on the pink board.
"""

from __future__ import annotations

from dataclasses import dataclass

from tools.pink100.enhancer import EnhanceResult


@dataclass
class GuardConfig:
    # 1) EdgeShield
    edge_min_bot: float = 0.20          # only act while at least 20% of bottom strip is still pink board
    edge_empty_max: float = 0.30        # steering side must be mostly off-board (< 30%)
    edge_asym_min: float = 0.35         # opposite side must have >= 35% MORE pink board
    edge_frames: int = 2                # consecutive frames required before flipping
    edge_max_s: float = 1.6             # max lock duration per HOLD

    # 2) CurveHoldRescue (OFF by default after live run 200335: e_far from parallel lanes
    #    flipped 3 real full-lock turns off-board; Demo 9's anchored CurveSide handles this safely)
    cresc_enabled: bool = False
    cresc_window_s: float = 0.35        # voting window
    cresc_votes: int = 2                # minimum opposite-side votes
    cresc_min_chain: int = 3            # minimum dashes for center-chain e_far vote
    cresc_ef: float = 1.05              # minimum |e_far| for center-chain vote
    cresc_z_max: float = 0.24           # anchor distance from car (m)
    cresc_x_max: float = 0.12           # anchor lateral offset from car (m)
    cresc_turn_z_max: float = 0.22      # anchor distance for sharp-turn cue vote
    cresc_turn_x_max: float = 0.10      # anchor lateral offset for sharp-turn cue vote
    cresc_brd_min: float = 0.35         # target side must actually have pink board
    cresc_max_s: float = 1.8            # max lock duration per HOLD

    # 3) LostDeadlockBreaker
    unstick_bot_start: float = 0.45     # minimum bottom pink fraction to start on-board recovery
    unstick_bot_keep: float = 0.40      # hard stop immediately if pink drops below this
    unstick_max_s: float = 2.5          # hard stop if TRACKING not regained within 2.5 s
    unstick_speed: float = 19.0         # slow, safe recovery creep speed
    unstick_asym: float = 0.20          # board L/R difference that picks direction directly
    unstick_cr_ef: float = 0.35         # minimum CurveLane |e_far| to pick direction


@dataclass
class GuardOutcome:
    wheel: float
    speed: float
    state: str
    tag: str                            # "", "edge", "cresc", "unstick"
    changed: bool


class Demo100SafetyLayer:
    """Stateful per-run safety & recovery guards for Demo 100."""

    def __init__(self, cfg: GuardConfig | None = None):
        self.cfg = cfg or GuardConfig()
        self.reset()

    def reset(self) -> None:
        self._votes: list[tuple[float, int]] = []    # (t, side) anchored CurveLane votes
        self._edge_streak = 0
        self._edge_want = 0
        self._edge_lock_side = 0
        self._edge_lock_t0 = 0.0
        self._cresc_side = 0
        self._cresc_t0 = 0.0
        self._unstick_t0: float | None = None
        self._unstick_side = 0
        self._unstick_exhausted = False
        self._last_turn_side = 1                      # default right if no prior turn

        # Counters for telemetry & verification
        self.edge_fires = 0
        self.cresc_fires = 0
        self.unstick_fires = 0

    def _record_curve_vote(self, t: float, cr) -> None:
        c = self.cfg
        if cr is not None:
            chain = getattr(cr, "chain", None)
            has_chain = chain is not None and len(chain) > 0
            z0 = float(chain[0][1]) if has_chain else 9.9
            x0 = float(chain[0][0]) if has_chain else 9.9
            if getattr(cr, "turn", 0) and has_chain and z0 <= c.cresc_turn_z_max and abs(x0) <= c.cresc_turn_x_max:
                self._votes.append((t, 1 if cr.turn > 0 else -1))
            elif (
                getattr(cr, "source", "") == "center"
                and has_chain
                and len(chain) >= c.cresc_min_chain
                and z0 <= c.cresc_z_max
                and abs(x0) <= c.cresc_x_max
                and cr.e_far is not None
                and abs(float(cr.e_far)) >= c.cresc_ef
            ):
                self._votes.append((t, 1 if float(cr.e_far) > 0.0 else -1))
        self._votes = [v for v in self._votes if t - v[0] <= c.cresc_window_s]

    def _pick_unstick_side(self, enh: EnhanceResult, cr) -> int:
        c = self.cfg
        # 1) Strong pink-board asymmetry: always steer toward the board interior
        if enh.brd_right - enh.brd_left >= c.unstick_asym:
            return 1
        if enh.brd_left - enh.brd_right >= c.unstick_asym:
            return -1
        # 2) CurveLane sees the line (center / edges / one_edge)
        if cr is not None:
            if getattr(cr, "turn", 0):
                return 1 if cr.turn > 0 else -1
            if getattr(cr, "source", "none") != "none" and cr.e_far is not None and abs(float(cr.e_far)) >= c.unstick_cr_ef:
                return 1 if float(cr.e_far) > 0.0 else -1
        # 3) Sideways across dashes fully on the board: rotate in the last active turn direction
        return self._last_turn_side if self._last_turn_side != 0 else 1

    def apply(
        self,
        *,
        t: float,
        wheel: float,
        speed: float,
        state: str,
        enh: EnhanceResult,
        cr,
    ) -> GuardOutcome:
        c = self.cfg
        self._record_curve_vote(t, cr)

        if state == "TRACKING":
            if abs(wheel - 50.0) >= 20.0:
                self._last_turn_side = 1 if wheel > 50.0 else -1
            self._edge_streak = self._edge_want = self._edge_lock_side = 0
            self._cresc_side = 0
            self._unstick_t0 = None
            self._unstick_side = 0
            self._unstick_exhausted = False
            return GuardOutcome(wheel, speed, state, "", False)

        # ---- HOLD guards (EdgeShield + CurveHoldRescue) ----
        if state == "HOLD":
            self._unstick_t0 = None
            self._unstick_side = 0
            self._unstick_exhausted = False

            # Track active EdgeShield lock
            if self._edge_lock_side != 0:
                if t - self._edge_lock_t0 <= c.edge_max_s and enh.board_frac >= c.edge_min_bot:
                    # Keep turning back onto the pink board until TRACKING resumes (or target side empties)
                    tgt_brd = enh.brd_right if self._edge_lock_side > 0 else enh.brd_left
                    if tgt_brd >= 0.25:
                        lock_w = 100.0 if self._edge_lock_side > 0 else 0.0
                        self._last_turn_side = self._edge_lock_side
                        return GuardOutcome(lock_w, speed, state, "edge", lock_w != wheel)
                self._edge_lock_side = 0

            # Evaluate EdgeShield trigger
            want = 0
            if enh.board_frac >= c.edge_min_bot:
                if wheel <= 20.0 and enh.brd_left < c.edge_empty_max and (enh.brd_right - enh.brd_left) >= c.edge_asym_min:
                    want = 1
                elif wheel >= 80.0 and enh.brd_right < c.edge_empty_max and (enh.brd_left - enh.brd_right) >= c.edge_asym_min:
                    want = -1
            if want != 0 and want == self._edge_want:
                self._edge_streak += 1
            elif want != 0:
                self._edge_want, self._edge_streak = want, 1
            else:
                self._edge_want, self._edge_streak = 0, 0

            if self._edge_streak >= c.edge_frames:
                self._edge_lock_side = want
                self._edge_lock_t0 = t
                self.edge_fires += 1
                self._last_turn_side = want
                lock_w = 100.0 if want > 0 else 0.0
                return GuardOutcome(lock_w, speed, state, "edge", lock_w != wheel)

            # Track active CurveHoldRescue lock
            if self._cresc_side != 0:
                if t - self._cresc_t0 <= c.cresc_max_s and enh.board_frac >= c.edge_min_bot:
                    lock_w = 100.0 if self._cresc_side > 0 else 0.0
                    self._last_turn_side = self._cresc_side
                    return GuardOutcome(lock_w, speed, state, "cresc", lock_w != wheel)
                self._cresc_side = 0

            # Evaluate CurveHoldRescue trigger (disabled by default; see GuardConfig.cresc_enabled)
            if c.cresc_enabled:
                hold_side = 1 if wheel >= 80.0 else (-1 if wheel <= 20.0 else 0)
                if hold_side != 0:
                    opp = -hold_side
                    opp_votes = sum(1 for _, sd in self._votes if sd == opp)
                    own_votes = sum(1 for _, sd in self._votes if sd == hold_side)
                    tgt_brd = enh.brd_right if opp > 0 else enh.brd_left
                    if opp_votes >= c.cresc_votes and own_votes == 0 and tgt_brd >= c.cresc_brd_min:
                        self._cresc_side = opp
                        self._cresc_t0 = t
                        self.cresc_fires += 1
                        self._last_turn_side = opp
                        lock_w = 100.0 if opp > 0 else 0.0
                        return GuardOutcome(lock_w, speed, state, "cresc", lock_w != wheel)

            if abs(wheel - 50.0) >= 20.0:
                self._last_turn_side = 1 if wheel > 50.0 else -1
            return GuardOutcome(wheel, speed, state, "", False)

        # ---- LOST guard (On-Board Deadlock Breaker) ----
        self._edge_streak = self._edge_want = self._edge_lock_side = 0
        self._cresc_side = 0

        if state == "LOST" and not self._unstick_exhausted:
            if self._unstick_t0 is None:
                if enh.board_frac >= c.unstick_bot_start:
                    self._unstick_t0 = t
                    self._unstick_side = self._pick_unstick_side(enh, cr)
                    self.unstick_fires += 1
            if self._unstick_t0 is not None:
                elapsed = t - self._unstick_t0
                if enh.board_frac >= c.unstick_bot_keep and elapsed <= c.unstick_max_s:
                    # Update direction dynamically: strong board asymmetry first, else live CurveLane cue
                    if enh.brd_right - enh.brd_left >= c.unstick_asym:
                        self._unstick_side = 1
                    elif enh.brd_left - enh.brd_right >= c.unstick_asym:
                        self._unstick_side = -1
                    elif cr is not None:
                        if getattr(cr, "turn", 0):
                            self._unstick_side = 1 if cr.turn > 0 else -1
                        elif (
                            getattr(cr, "source", "none") != "none"
                            and cr.e_far is not None
                            and abs(float(cr.e_far)) >= 0.70
                        ):
                            self._unstick_side = 1 if float(cr.e_far) > 0.0 else -1
                    lock_w = 100.0 if self._unstick_side > 0 else 0.0
                    self._last_turn_side = self._unstick_side
                    return GuardOutcome(lock_w, c.unstick_speed, "HOLD", "unstick", True)
                # Timed out or approached board edge -> hard stop for safety
                self._unstick_exhausted = True
                self._unstick_t0 = None

        return GuardOutcome(wheel, speed, state, "", False)
