"""Map mode 19: track map built from the ROOM, display only (never changes a command).

Why (runs 2026-12-13 12:15 / 12:26 on the pink board): map 18 measured heading from the floor texture
(optical flow worked on 8 % of frames on the plain pink board) and fell back to a motion model of the OLD
car, which counted a real 360 deg lap as about 239 deg. It looked for the start in the floor only (11 SIFT
points on pink), so the lap never closed.

Mode 19 changes only how the car's position is measured:
  * heading  = horizontal flow of the room above the board (walls, desks: far away, so a pure rotation).
    Works on ~99 % of frames (agreement tolerance grows with the turn rate: blur and lens spread the points
    in fast turns). Angle = atan((u - cx) / ROOM_F_PX) x ROOM_YAW_GAIN, the car camera's self-calibration
    (config/topview/camera_selfcal.json: fx 292.42, cx 343.5, room gain 1.1935).
  * distance = ground flow corrected for room turn. Calibrate the delayed command model against
    recent ground flow, then use it to bridge short dropouts and reject implausible jumps.
  * a lap that cannot be closed (car lifted, heading off) or where the car left the board for 0.5 s or
    more (no line under it: the map would follow the car instead of the line; 12:55 and 13:01 lap 1)
    starts learning again at the start: the map comes from the first CLEAN lap.
  * start    = the whole camera image (room + board) matched to the first frame, closed at the best
    match (about 100 matching points at a real return, under 30 elsewhere).
  * a video freeze (no frame for more than 0.5 s: UDP reconnect, run 15:23:17 28.8-38.7 s): what was learned
    of this lap is dropped and nothing is counted blind across the freeze; the lap in progress can never be
    closed, and learning starts again at the next return to the start view (same start: a new start taken right
    after the freeze put every lap of run 14:43:57 through an exit, and it never closed).
Keep the rear axle trajectory even where the paint disappears. Only real lane observations
contribute to measured coverage.

All map work runs in its own thread, after the command was sent: the driving loop only hands over the
frame (a full queue drops the frame for the map, never for driving).
"""

from __future__ import annotations

import math
import queue
import threading
from collections import deque

import cv2
import numpy as np

from .demo18 import Demo18Drive, Demo18Map
from .lap_map import LapMap, Observation, rotation, wrap

# Wide-angle lens: with the lane model's focal length (278 px) the room flow counts a clean lap (between
# two whole-image start matches) as 296-320 deg, mean 314 (runs 12:15 x4, 12:26, 12:55 x4, 13:01 x2).
# x 1.15 makes them 360. (The first version used 1.51 with a strict agreement test that dropped the turn
# frames: that gain hid the missing frames and failed whenever a run had more of them, e.g. 13:01.)
# 2026-12-13: the camera self-calibration (config/topview/camera_selfcal.json) fitted the room gain 1.1935 TOGETHER
# with fx 292.42 and cx 343.5; the gain only means something with that fx. This RoomHeading over the three laps
# closed by the whole-image start match (13:23 frames 316-610, 13:25 0-296, 14:29 683-977; true 360 deg):
#   278.17 / 1.15 / 320    -> 368.1, 373.8, 365.4 deg (mean +7.1)
#   278.17 / 1.19 / 343.5  -> 376.9, 382.5, 370.2 deg (mean +16.5: the gain without its fx, worse)
#   292.42 / 1.1935 / 343.5 -> 364.1, 370.1, 358.0 deg (mean +4.1)  <- used
ROOM_F_PX = 292.42
ROOM_YAW_GAIN = 1.1935
ROOM_CX = 343.5


class RoomHeading:
    """Frame-to-frame turn of the car from the flow of the room above the horizon."""

    def __init__(self, top: int, f_px: float = ROOM_F_PX, cx: float = ROOM_CX):
        # Keep the mask strictly above the horizon/board edge (165 px) so nearby feet and board edges
        # never corrupt the far-room rotation estimate.
        self.top, self.f, self.cx = min(top, 165), f_px, cx
        self.gray = None
        self.ok = 0
        self.missed = 0

    def update(self, frame) -> float | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous, self.gray = self.gray, gray
        if previous is None or previous.shape != gray.shape:
            return None
        mask = np.zeros_like(gray)
        mask[8:self.top] = 255
        points = cv2.goodFeaturesToTrack(previous, 150, 0.01, 8, mask=mask, blockSize=5)
        if points is None or len(points) < 10:
            self.missed += 1
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(21, 21), maxLevel=4)
        good = status.ravel() == 1 if status is not None else np.zeros(len(points), bool)
        if good.sum() < 10:
            self.missed += 1
            return None
        # Pixels move right when the car turns left (+yaw = left, as in LapMap).
        turn = ROOM_YAW_GAIN * (np.arctan((tracked[good, 0, 0] - self.cx) / self.f)
                                - np.arctan((points[good, 0, 0] - self.cx) / self.f))
        median = np.median(turn)
        inliers = np.abs(turn - median) < max(0.0075, 0.3 * abs(median))
        if inliers.mean() < 0.5:                  # people walking dominate: no reading
            self.missed += 1
            return None
        self.ok += 1
        return float(np.median(turn[inliers]))


class GroundForward:
    """Forward travel of the rear axle from the marker flow 7-30 cm ahead, the turn taken from the room."""

    def __init__(self, project, top: int = 215, bottom: int = 352):
        self.project, self.top, self.bottom = project, top, bottom
        self.gray = None
        self.ok = 0
        self.missed = 0
        self.last_near = 0

    def update(self, frame, turn: float | None) -> float | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous, self.gray = self.gray, gray
        self.last_near = 0
        if previous is None or previous.shape != gray.shape or turn is None:
            return None
        mask = np.zeros_like(gray)
        mask[self.top:self.bottom] = 255
        points = cv2.goodFeaturesToTrack(previous, 150, 0.015, 5, mask=mask, blockSize=5)
        if points is None or len(points) < 4:
            self.missed += 1
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(17, 17), maxLevel=4)
        back, sb, _ = cv2.calcOpticalFlowPyrLK(gray, previous, tracked, None, winSize=(17, 17), maxLevel=4)
        fb_err = np.linalg.norm(back - points, axis=2).ravel() if back is not None else np.full(len(points), 99.0)
        good = ((status.ravel() == 1) & (sb.ravel() == 1) & (fb_err < 1.0)
                if status is not None and sb is not None else np.zeros(len(points), bool))
        if good.sum() < 4:
            self.missed += 1
            return None
        old, new = self.project(points[good, 0]), self.project(tracked[good, 0])
        near = (old[:, 0] > 0.07) & (old[:, 0] < 0.30) & (np.abs(old[:, 1]) < 0.15)
        n_near = int(near.sum())
        if n_near < 3:
            self.missed += 1
            return None
        forward = float(np.median((old[near] - new[near] @ rotation(turn).T)[:, 0]))
        if not -0.01 < forward < 0.05:            # 0.05 m a frame = 1.25 m/s: not this car
            self.missed += 1
            return None
        self.ok += 1
        self.last_near = n_near
        return forward


class TravelEstimate:
    """Learn the local ratio of visual travel to the vehicle model's integrated travel.

    Frame arrival times can bunch up. Fit over time windows, never from a single dx/dt.
    The vehicle model already includes the command delay, acceleration and coasting.
    """

    def __init__(self):
        self.predicted_m = 0.0
        self.predicted_frames = self.rejected = 0
        self.reset()

    def reset(self):
        self.ratios = deque(maxlen=7)
        self.visual_m = self.model_m = self.elapsed = 0.0

    @property
    def gain(self):
        return float(np.median(self.ratios)) if self.ratios else 1.0

    def update(self, dt, model_m, forward, on_board, reliable=True):
        predicted = max(0.0, model_m) * self.gain
        # Allow a delayed frame at the nominal 25 Hz even if packets arrive together.
        if forward is not None and (not math.isfinite(forward) or
                                    abs(forward) > max(0.030, 0.65 * dt)):
            forward = None
            self.rejected += 1
        if forward is None or not on_board or not reliable:
            self.visual_m = self.model_m = self.elapsed = 0.0
            if forward is None:
                if dt > 0:
                    self.predicted_frames += 1
                    self.predicted_m += predicted
                return predicted
        elif dt > 0:
            self.elapsed += dt
            self.model_m += model_m
            self.visual_m += forward
            if self.elapsed >= 0.4:
                if self.model_m >= 0.035:
                    self.ratios.append(max(0.5, min(1.8, self.visual_m / self.model_m)))
                self.visual_m = self.model_m = self.elapsed = 0.0
        return forward


class BoardCheck:
    """Is the car on the board? Board colour = the strip just ahead of the car in the first frame."""

    # Outer lane corners on the pink board run ~2 cm from the physical edge, so clean on-board turns
    # briefly drop the bottom strip's board fraction to 0.21-0.34 while real exits/pickups fall below 0.16.
    OFF_FRACTION = 0.18

    def __init__(self, top: int = 300, bottom: int = 352):
        self.top, self.bottom = top, bottom
        self.ref = None

    def _ensure_ref(self, hsv_bot) -> None:
        if self.ref is None:
            w = hsv_bot.shape[1]
            self.ref = np.median(hsv_bot[20:, w * 5 // 16:w * 11 // 16].reshape(-1, 3), axis=0).astype(int)

    def board_fractions(self, frame) -> tuple[float, float]:
        """(bottom strip 300..352 fraction, extended ground 240..352 fraction) matching the board colour."""
        mid_top = min(240, self.top)
        hsv_mid = cv2.cvtColor(frame[mid_top:self.bottom], cv2.COLOR_BGR2HSV)
        hsv_bot = hsv_mid[self.top - mid_top:]
        self._ensure_ref(hsv_bot)
        same_mid = self._same(hsv_mid)
        same_bot = same_mid[self.top - mid_top:]
        return float(same_bot.mean()), float(same_mid.mean())

    def on_board(self, frame) -> bool:
        p_bot, _ = self.board_fractions(frame)
        return bool(p_bot >= self.OFF_FRACTION)

    def _same(self, hsv):
        hue = np.abs((hsv[..., 0].astype(int) - self.ref[0] + 90) % 180 - 90)
        return (hue < 12) & (np.abs(hsv[..., 1].astype(int) - self.ref[1]) < 70)

    def footprint(self, frame, project):
        """Sparse nearby board pixels in rear axle coordinates. Avoid the noisy horizon."""
        hsv = cv2.cvtColor(frame[240:self.bottom:8, ::16], cv2.COLOR_BGR2HSV)
        y, x = np.nonzero(self._same(hsv))
        xy = project(np.column_stack([x * 16, y * 8 + 240]))
        return xy[(xy[:, 0] >= 0.07) & (xy[:, 0] <= 0.22) & (abs(xy[:, 1]) <= 0.17)]


def board_scale(points, board_cm):
    """One soft metric correction for both axes. Never stretch a lane to fill a board."""
    if board_cm is None or len(points) < 500:
        return 1.0, None
    _, _, angle = cv2.minAreaRect(np.float32(points))
    aligned = points @ rotation(math.radians(angle))
    lo, hi = np.percentile(aligned, [0.5, 99.5], axis=0)
    size = np.sort(hi - lo) * 100
    if size[0] <= 0:
        return 1.0, None
    ratios = np.sort(board_cm) / size
    # Incomplete views and different boards should not dictate the scale.
    if ratios.min() < 0.7 or ratios.max() > 1.5 or ratios.max() / ratios.min() > 1.25:
        return 1.0, size.tolist()
    gain = 1 + 0.75 * (math.sqrt(float(np.prod(ratios))) - 1)
    return min(1.18, max(0.88, gain)), size.tolist()


class StartView:
    """The whole first image (room + board): finds the start again from any lap."""

    MIN_INLIERS = 40

    def __init__(self, f_px: float = ROOM_F_PX, cx: float = ROOM_CX):
        self.sift = cv2.SIFT_create(800)
        self.matcher = cv2.BFMatcher()
        self.f, self.cx = f_px, cx
        self.ref = None

    def _detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 60:
            return None
        return np.float32([k.pt for k in keypoints]), descriptors

    def set_reference(self, frame) -> bool:
        self.ref = self._detect(frame)
        return self.ref is not None

    def match_features(self, current, ref) -> tuple[int, float] | None:
        """(inliers, turn from ref heading in rad, + = left) or None."""
        if current is None or ref is None:
            return None
        pts, desc = current
        ref_pts, ref_desc = ref
        pairs = [a for a, b in self.matcher.knnMatch(desc, ref_desc, k=2) if a.distance < 0.7 * b.distance]
        if len(pairs) < 12:
            return None
        src = pts[[m.queryIdx for m in pairs]]
        dst = ref_pts[[m.trainIdx for m in pairs]]
        _, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if inliers is None:
            return None
        keep = inliers.ravel().astype(bool)
        if keep.sum() < 4:
            return None
        # The room is far: the horizontal shift is the heading difference (+ = turned left of the start).
        shift = np.arctan((src[keep, 0] - self.cx) / self.f) - np.arctan((dst[keep, 0] - self.cx) / self.f)
        return int(keep.sum()), float(ROOM_YAW_GAIN * np.median(shift))

    def match(self, frame) -> tuple[int, float] | None:
        """(inliers, turn from the start heading in rad, + = left) or None."""
        if self.ref is None:
            return None
        return self.match_features(self._detect(frame), self.ref)


def circular_gaussian(line: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Gaussian smoothing of a closed polyline (rows = points), wrapping around the start."""
    if sigma_samples <= 0.0 or len(line) < 3:
        return line
    r = min(int(math.ceil(4 * sigma_samples)), (len(line) - 1) // 2)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    w /= w.sum()
    return sum(wk * np.roll(line, -k, axis=0) for k, wk in zip(range(-r, r + 1), w))


def _self_intersects(line: np.ndarray) -> bool:
    """True if any two non-adjacent segments of the closed polyline cross (detour / figure-8 lap)."""
    n = len(line)
    if n < 4:
        return False
    p = np.asarray(line, float)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        ax0, ax1 = (a[0], b[0]) if a[0] < b[0] else (b[0], a[0])
        ay0, ay1 = (a[1], b[1]) if a[1] < b[1] else (b[1], a[1])
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = p[j], p[(j + 1) % n]
            if ax1 < min(c[0], d[0]) or max(c[0], d[0]) < ax0:
                continue
            if ay1 < min(c[1], d[1]) or max(c[1], d[1]) < ay0:
                continue
            abx, aby = b[0] - a[0], b[1] - a[1]
            c1 = abx * (c[1] - a[1]) - aby * (c[0] - a[0])
            c2 = abx * (d[1] - a[1]) - aby * (d[0] - a[0])
            if c1 * c2 >= 0.0:
                continue
            cdx, cdy = d[0] - c[0], d[1] - c[1]
            c3 = cdx * (a[1] - c[1]) - cdy * (a[0] - c[0])
            c4 = cdx * (b[1] - c[1]) - cdy * (b[0] - c[0])
            if c3 * c4 < 0.0:
                return True
    return False


class RoomMap(Demo18Map):
    """Demo18Map with room heading and whole-image start recognition (positions only; same fitting)."""

    # The lap is verified by the whole-image start match and a 360 +- 90 deg room heading, and an unseen
    # stretch follows the car's own path (bridge_gaps) on a lap that stayed on the board, so the line may
    # stay unseen longer: U turns in HOLD were 26-28 cm per lap, 36 cm in run 13:25 (slower U; the clean
    # lap then maps to 3.5 cm of the traced board). Step noise up to 12 cm (12:26 lap 2: 9.5 cm).
    # Map 18: 22 / 9 cm.
    MAX_GAP_M = 0.60
    MAX_STEP_M = 0.12
    KEYFRAME_STEP_M = 0.35
    MAX_KEYFRAMES = 24
    MIN_LAP_DIST_M = 1.8
    MAX_LAP_DIST_M = 3.9

    def __init__(self, project, ground_row: int, ground_view=None):
        super().__init__(project, ground_row, ground_view)
        self.heading = RoomHeading(top=max(ground_row - 25, 40))
        self.forward = GroundForward(project)
        self.board = BoardCheck()
        self.travel = TravelEstimate()
        self.trail = deque(maxlen=3000)  # (time, progress, rear axle pose, board pixels, off_lines, reason)
        self.board_cm = None
        self.board_seen_cm = None
        self.metric_scale = 1.0
        self._lap_trail = []
        self.lap_path = None
        self.lap_off_lines = None          # per-sample bool mask along lap_path: where car went outside lines
        self.lap_off_lines_s = 0.0
        self.off_track_events: list[dict] = []
        self.lap_clean = True
        self.currently_off_lines = False
        self.off_lines_reason = ""
        self._blind_hold_dist = 0.0
        self._seen_lane_s = 0.0
        self._outside_streak = 0
        self._blind_trail_start = None
        self._lap_off_mask = None
        self.lap_distance = None
        self._board_points = []
        self._last_footprint = -math.inf
        self.off_board_s = 0.0             # cumulative off-board time while learning
        self.laps_off_board = 0
        self.start_view = StartView()
        self._peak = None                  # tracking mode: (inliers, est_pose, image_turn, t_best)
        self._learn_peak = None            # learning mode: (inliers, kf, est_pose, est_dist, est_obs, img_turn, t_best)
        self._keyframes: list[dict] = []   # rolling on-board anchors so a blocked/spun frame 0 can still close
        self._landmarks: list[dict] = []   # loop-closed visual landmarks along the learned lap for tracking
        self._last_kf_dist = -math.inf
        self._last_lm_t = -math.inf
        self._last_sift = None             # (t, (pts, desc)) cache shared between landmark & start matching
        self.landmark_fixes = 0
        self._last_rate = 0.0              # recent room angular rate (rad/s) for brief missed frames
        self._missed_run = 0
        self.last_inliers = 0
        self.relearned = 0
        self.last_failure = None
        self.freezes = 0
        self._broken_lap = False           # a freeze happened in this lap: it cannot be closed

    # ---- video freeze ----------------------------------------------------------------------------
    FREEZE_GAP_S = 0.5

    def _after_freeze(self, gap_s: float) -> None:
        """No frames for gap_s: the car moved unseen (and may have been put down elsewhere). Flow is never
        measured across the gap and the observations of this lap are dropped; the lap is broken until the next
        return to the start view, which then starts learning again (a learned map stays: it does not depend on
        where the car is now)."""
        self.freezes += 1
        self.heading.gray = None
        self.forward.gray = None
        if hasattr(self, "trail"):
            self.trail.clear()
            self.travel.reset()
            self._peak = None
        if hasattr(self, "_blind_hold_dist"):
            self._blind_hold_dist = 0.0
            self._seen_lane_s = 0.0
            self._outside_streak = 0
            self._blind_trail_start = None
            self.currently_off_lines = False
            self.off_lines_reason = ""
        if hasattr(self, "_last_rate"):
            self._last_rate = 0.0
            self._missed_run = 0
        if self.centerline is None:
            self.finish_status = f"video froze {gap_s:.1f} s"
            self.last_failure = self.finish_status
            self.observations = []
            self._last_observation = -math.inf
            self._broken_lap = True
            self._peak = None                  # a start match in progress was seen before the gap
            if hasattr(self, "_learn_peak"):
                self._learn_peak = None
            if hasattr(self, "_keyframes"):
                self._keyframes = []
                self._last_kf_dist = -math.inf

    # ---- position -------------------------------------------------------------------------------
    MAX_OFF_BOARD_S = 0.5
    OFF_EDGE_BOT = 0.36            # bottom strip pink below this = car over the outer edge of the board
    OFF_EDGE_MID = 0.28            # extended ground view pink below this while blind = off the track
    OFF_LANE_ENEAR = 1.15          # |e_near| > 1.15 for >=2 frames (or >1.35 immediately) = outside lane border
    OFF_LANE_ENEAR_HARD = 1.35
    BLIND_HOLD_DIST_M = 0.34       # distance driven blindly without sustained lane re-acquisition = off the lines
    SEEN_LANE_RESET_S = 0.25       # continuous tracking required to clear a blind-excursion accumulator

    def _classify_off_lines(self, p_bot: float, p_mid: float, on_board: bool,
                            line, cue, dt: float, step_m: float) -> tuple[bool, str]:
        """Detect when the car leaves the lane lines (without disqualifying the lap)."""
        state = cue[0] if cue is not None else ""
        e_near = abs(float(cue[1])) if cue is not None else 0.0
        has_line = (line is not None) or (self.centerline is not None and state == "TRACKING")
        if not has_line:
            self._seen_lane_s = 0.0
            if step_m > 0.0005:
                self._blind_hold_dist += step_m
            if self._blind_trail_start is None:
                self._blind_trail_start = len(self.trail)
        else:
            self._seen_lane_s += dt
            if step_m > 0.0005:
                self._blind_hold_dist = max(0.0, self._blind_hold_dist - 1.5 * step_m)
            if self._seen_lane_s >= self.SEEN_LANE_RESET_S or self._blind_hold_dist <= 0.0:
                self._blind_hold_dist = 0.0
                self._blind_trail_start = None
        if state == "TRACKING" and e_near > self.OFF_LANE_ENEAR:
            self._outside_streak += 1
        else:
            self._outside_streak = 0
        if not on_board:
            return True, "off_board"
        if p_bot < self.OFF_EDGE_BOT:
            return True, "board_edge"
        if p_mid < self.OFF_EDGE_MID and not has_line:
            return True, "off_edge_blind"
        if state == "TRACKING" and (e_near > self.OFF_LANE_ENEAR_HARD or self._outside_streak >= 2):
            return True, "outside_lane"
        if self._blind_hold_dist >= self.BLIND_HOLD_DIST_M and not has_line:
            return True, "blind_hold"
        return False, ""

    def observe(self, frame, t: float, line, tier: int = 3, command_motion=None, cue=None) -> None:
        if self._time is not None and t <= self._time:
            return
        if self._time is not None and t - self._time > self.FREEZE_GAP_S:
            self._after_freeze(t - self._time)
            command_motion = None
            self._time = None
        dt = 0.0 if self._time is None else min(max(t - self._time, 0.0), 0.2)
        self._time = t
        p_bot, p_mid = self.board.board_fractions(frame)
        on_board = p_bot >= self.board.OFF_FRACTION
        if self.centerline is None and not on_board:
            self.off_board_s += dt
        turn = self.heading.update(frame)
        if turn is not None and (not math.isfinite(turn) or abs(turn) > max(0.30, 5.0 * dt)):
            turn = None
        eff_turn = turn
        delta = np.zeros(3) if command_motion is None else np.array(command_motion, float)
        if turn is not None:
            delta[2] = turn
            self.motion_frames += 1
            self.gap = 0
            self._missed_run = 0
            if dt > 1e-3:
                rate = turn / dt
                self._last_rate = 0.6 * rate + 0.4 * self._last_rate if self._last_rate else rate
        else:
            self.missed_motion += 1
            self._missed_run += 1
            # Carry the room angular velocity across brief blurred-turn dropouts instead of dropping
            # back to the mismatched old-car command model (which lost 25-48 deg on sharp pink U-turns).
            if self._missed_run <= 3 and 0.0 < dt <= 0.15 and self._last_rate != 0.0:
                eff_turn = float(np.clip(self._last_rate * dt, -0.35, 0.35))
                delta[2] = eff_turn
        forward = self.forward.update(frame, eff_turn)
        step_hint = max(float(forward) if forward is not None else float(delta[0]), 0.0)
        off_lines, off_reason = self._classify_off_lines(p_bot, p_mid, on_board, line, cue, dt, step_hint)
        self.currently_off_lines = off_lines
        self.off_lines_reason = off_reason
        reliable_fwd = (not off_lines) and (self.forward.last_near >= 6)
        delta[:2] = self.travel.update(dt, delta[0], forward, on_board, reliable=reliable_fwd), 0.0
        self.pose[:2] += rotation(self.pose[2]) @ delta[:2]
        self.pose[2] += delta[2]
        travelled = max(float(delta[0]), 0.0)
        self.distance += travelled
        if self.centerline is not None:
            self._progress += travelled
            self._track_update(frame, t, on_board=on_board, off_lines=off_lines, cue=cue)
            return
        footprint = None
        if self.board_cm and on_board and not off_lines and t - self._last_footprint >= 0.10:
            footprint = self.board.footprint(frame, self.project)
            self._last_footprint = t
        # When a blind excursion is confirmed as a real exit, back-mark the preceding blind stretch
        # (up to 0.55 s) so the entire off-line arc renders red rather than only its tail.
        if off_lines and off_reason in ("off_board", "board_edge", "off_edge_blind", "blind_hold"):
            start_i = self._blind_trail_start
            if start_i is not None and 0 <= start_i < len(self.trail):
                for idx_t in range(start_i, len(self.trail)):
                    e = self.trail[idx_t]
                    if t - e[0] <= 0.55 and not (len(e) > 4 and e[4]):
                        self.trail[idx_t] = (e[0], e[1], e[2], e[3], True, off_reason)
        self.trail.append((t, self.distance, self.pose.copy(), footprint, off_lines, off_reason))
        if self.anchor is None and self.distance < 0.08 and self.start_view.set_reference(frame):
            self.anchor = True
            self.anchor_time = t
            self.anchor_pose = self.pose.copy()
        # Drop contaminated lane measurements when the car is outside the lane borders/edge so they
        # never kink the reconstructed lane centerline.
        lane_trustworthy = on_board and (off_reason not in ("off_board", "board_edge", "outside_lane"))
        if lane_trustworthy and line is not None and self.distance >= self._last_observation + self.STEP / 3:
            self.observations.append(Observation(self.distance, self.pose.copy(), line.copy(), tier))
            self._last_observation = self.distance
        # Record rolling on-board keyframes so any clean 360 deg lap closes even if frame 0 was
        # obstructed (legs/people) or followed by an early spin/exit/freeze.
        if on_board and not off_lines and (not self._keyframes or self.distance - self._last_kf_dist >= self.KEYFRAME_STEP_M):
            ref = self.start_view.ref if (not self._keyframes and self.anchor and self.distance < 0.08) else self.start_view._detect(frame)
            if ref is not None:
                self._keyframes.append({
                    "ref": ref,
                    "pose": self.pose.copy(),
                    "distance": self.distance,
                    "obs_idx": len(self.observations),
                    "t": t,
                    "off_board_s": self.off_board_s,
                    "is_start": (len(self._keyframes) == 0 and self.anchor is not None and self.distance < 0.08),
                })
                self._last_kf_dist = self.distance
                self._broken_lap = False
                # Prune keyframes that can no longer form a single lap
                self._keyframes = [
                    kf for kf in self._keyframes[-self.MAX_KEYFRAMES:]
                    if (self.distance - kf["distance"] <= self.MAX_LAP_DIST_M + 1.0
                        and self.off_board_s - kf["off_board_s"] < self.MAX_OFF_BOARD_S)
                ]
        self._check_learning_closure(frame, t)

    def _check_learning_closure(self, frame, t: float) -> None:
        """Check for visual return to any recent clean on-board keyframe and close at its exact peak."""
        if not self._keyframes or t - self._match_at < 0.08:
            return
        self._match_at = t
        current = self.start_view._detect(frame)
        if current is None:
            self.last_inliers = 0
            return

        # If tracking a peak for a specific keyframe, update or finalize it
        if self._learn_peak is not None:
            best, kf, est_pose, est_dist, est_obs, img_turn, t_best = self._learn_peak
            match = self.start_view.match_features(current, kf["ref"])
            inliers = match[0] if match else 0
            self.last_inliers = inliers
            if inliers >= StartView.MIN_INLIERS and inliers > best:
                self._learn_peak = (inliers, kf, self.pose.copy(), self.distance,
                                    len(self.observations), match[1], t)
                return
            if inliers > 0.6 * best and t - t_best < 0.8:
                return
            self._learn_peak = None
            self._try_close_keyframe(kf, est_pose, est_dist, est_obs, img_turn, t_best)
            return

        # Otherwise scan eligible keyframes (~360 deg and >= MIN_LAP_DIST_M behind, staying on board)
        best_hit = None
        max_inl = 0
        for kf in self._keyframes:
            lap_dist = self.distance - kf["distance"]
            if lap_dist < self.MIN_LAP_DIST_M or lap_dist > self.MAX_LAP_DIST_M:
                continue
            if self.off_board_s - kf["off_board_s"] >= self.MAX_OFF_BOARD_S:
                continue
            turns = (self.pose[2] - kf["pose"][2]) / (2 * math.pi)
            if not (0.75 <= abs(turns) <= 1.25):
                continue
            match = self.start_view.match_features(current, kf["ref"])
            inl = match[0] if match else 0
            if inl > max_inl:
                max_inl = inl
            if inl >= StartView.MIN_INLIERS and (best_hit is None or inl > best_hit[0]):
                best_hit = (inl, kf, match[1])
        self.last_inliers = max_inl
        if best_hit is not None:
            inl, kf, img_turn = best_hit
            self._learn_peak = (inl, kf, self.pose.copy(), self.distance,
                                len(self.observations), img_turn, t)

    def _try_close_keyframe(self, kf: dict, est_pose: np.ndarray, est_dist: float,
                            est_obs: int, img_turn: float, t_best: float) -> None:
        """Close the lap cleanly at the visual peak (zero overshoot past the start)."""
        lap_off = self.off_board_s - kf["off_board_s"]
        turns = (est_pose[2] - kf["pose"][2]) / (2 * math.pi)
        if lap_off >= self.MAX_OFF_BOARD_S:
            self.finish_status = f"car left the board {lap_off:.1f} s"
            self.last_failure = self.finish_status
            self.laps_off_board += 1
            self.relearned += 1
            return
        if not (0.75 <= abs(turns) <= 1.25):
            self.finish_status = f"lap heading {math.degrees(est_pose[2] - kf['pose'][2]):.0f} deg"
            self.last_failure = self.finish_status
            self.relearned += 1
            return

        laps = round(turns)
        true_yaw_peak = kf["pose"][2] + 2 * math.pi * laps + img_turn
        dyaw = true_yaw_peak - est_pose[2]
        match_at_peak = np.r_[kf["pose"][:2], true_yaw_peak]
        since = rotation(dyaw) @ (self.pose[:2] - est_pose[:2])
        aligned_now = np.r_[kf["pose"][:2] + since, self.pose[2] + dyaw]

        # Fit strictly on [kf.obs_idx : est_obs] so the end meets the start with 0 overshoot
        orig_obs = self.observations
        orig_pose = self.pose.copy()
        orig_dist = self.distance
        orig_anchor_pose = self.anchor_pose.copy()

        d0 = kf["distance"]
        seg_obs = [
            Observation(o.distance - d0, o.pose.copy(), o.line.copy(), o.tier)
            for o in orig_obs[kf["obs_idx"]:est_obs]
        ]
        self.observations = seg_obs
        self.pose = est_pose.copy()
        self.distance = est_dist - d0
        self.anchor_pose = kf["pose"].copy()

        lap_entries = [entry for entry in self.trail if kf["t"] <= entry[0] <= t_best]
        self._lap_trail = [(entry[1] - d0, entry[2], entry[3], entry[4]) for entry in lap_entries]
        self._finish(t_best, match_at_peak)
        self._lap_trail = []

        if self.centerline is not None:
            self.metric_scale, self.board_seen_cm = board_scale(self._board_points, self.board_cm)
            self.lap_distance = self.distance
            self.lap_off_lines = (self._lap_off_mask.copy() if self._lap_off_mask is not None
                                  else np.zeros(len(self.centerline), dtype=bool))
            self.off_track_events, self.lap_off_lines_s = self._summarize_off_events(lap_entries)
            self.lap_clean = len(self.off_track_events) == 0
            # Build a loop-closed visual landmark bank from the learning keyframes inside this lap
            # so tracking continuously re-anchors every ~35 cm instead of drifting open-loop.
            yaw_err = wrap(match_at_peak[2] - est_pose[2])
            lap_len = max(float(self.lap_distance), 1e-6)
            path_ref = self.lap_path if self.lap_path is not None and len(self.lap_path) else self.centerline
            n_path = len(path_ref)
            self._landmarks = []
            for cand in self._keyframes:
                if kf["t"] - 1e-6 <= cand["t"] <= t_best + 1e-6:
                    s = max(0.0, cand["distance"] - d0)
                    idx_lm = int(round(s / self.STEP)) % n_path
                    xy_cl = path_ref[idx_lm].copy()
                    yaw_cl = cand["pose"][2] + (s / lap_len) * yaw_err
                    self._landmarks.append({
                        "ref": cand["ref"],
                        "pose": np.r_[xy_cl, yaw_cl],
                        "idx": idx_lm,
                    })
            if not self._landmarks:
                self._landmarks.append({"ref": kf["ref"], "pose": np.r_[path_ref[0], kf["pose"][2]], "idx": 0})
            # Lock the start reference to the keyframe that closed the map and carry pose to now
            self.start_view.ref = kf["ref"]
            self.anchor = True
            self.anchor_time = kf["t"]
            self.anchor_pose = np.r_[path_ref[0], kf["pose"][2]]
            self.pose = aligned_now
            self.distance = orig_dist
            self._index = int(np.argmin(np.linalg.norm(self.centerline - aligned_now[:2], axis=1)))
            self._progress = 0.0
            self._keyframes = []
        else:
            self.lap_path = None
            self.lap_off_lines = None
            self._lap_off_mask = None
            # Keep the buffer so a nearby keyframe or the next lap can still close cleanly
            self.last_failure = self.finish_status
            self.relearned += 1
            self.observations = orig_obs
            self.pose = orig_pose
            self.distance = orig_dist
            self.anchor_pose = orig_anchor_pose
            self.finish_status = "awaiting visual return"
            # Drop the failed keyframe so we don't immediately re-trigger on it
            self._keyframes = [k for k in self._keyframes if k is not kf]

    @staticmethod
    def _summarize_off_events(entries) -> tuple[list[dict], float]:
        """Group consecutive off-line trail samples into human-readable events.
        Brief (<0.20 s) outside_lane-only wiggles are filtered so minor corner grazes
        do not flag an otherwise clean lap as off-lines."""
        events: list[dict] = []
        total_s = 0.0
        cur = None

        def _flush(item):
            nonlocal total_s
            dur = max(item["end_s"] - item["start_s"], 0.04)
            reasons = sorted(item["reasons"])
            if reasons == ["outside_lane"] and dur < 0.20:
                return
            total_s += item["dt_sum"]
            events.append({
                "start_s": round(item["start_s"], 2),
                "end_s": round(item["end_s"], 2),
                "duration_s": round(dur, 2),
                "reasons": reasons,
            })

        for idx, entry in enumerate(entries):
            t = float(entry[0])
            off = bool(entry[4]) if len(entry) > 4 else False
            reason = str(entry[5]) if len(entry) > 5 else ""
            dt = min(max(t - float(entries[idx - 1][0]), 0.0), 0.2) if idx > 0 else 0.0
            if off:
                if cur is None:
                    cur = {"start_s": t, "end_s": t, "dt_sum": dt,
                           "reasons": {reason} if reason else set()}
                else:
                    cur["end_s"] = t
                    cur["dt_sum"] += dt
                    if reason:
                        cur["reasons"].add(reason)
            elif cur is not None and t - cur["end_s"] >= 0.25:
                _flush(cur)
                cur = None
        if cur is not None:
            _flush(cur)
        return events, round(total_s, 2)

    def _motion_history(self):
        if not self._lap_trail or self._lap_trail[0][0] > 0:
            self._lap_trail = []
            return super()._motion_history()
        distances = np.asarray([e[0] for e in self._lap_trail])
        poses = np.asarray([e[1] for e in self._lap_trail])
        ids = np.searchsorted(distances, [o.distance for o in self.observations])
        return distances, poses, ids

    def _trajectory(self, samples, distances, poses):
        clouds = [entry[2] @ rotation(pose[2]).T + pose[:2]
                  for entry, pose in zip(self._lap_trail, poses)
                  if entry[2] is not None and len(entry[2])]
        self._board_points = np.vstack(clouds) if clouds else []
        if self._lap_trail and len(self._lap_trail[0]) > 3:
            off_raw = np.asarray([1.0 if entry[3] else 0.0 for entry in self._lap_trail], float)
            self._lap_off_mask = np.interp(samples, distances, off_raw) >= 0.5
        else:
            self._lap_off_mask = None
        return super()._trajectory(samples, distances, poses)

    def bridge_gaps(self, line, supported, trajectory):
        """An unseen stretch follows the car's own path on clean U-turns, or uses a smooth tangent Hermite
        spline when the car drifted outside the lines during the unseen stretch (so an off-line excursion
        does not pull the reconstructed lane off the track)."""
        measured = np.asarray(supported)
        n = len(line)
        self.lap_path = trajectory.copy()
        self.lap_off_lines = self._lap_off_mask.copy() if self._lap_off_mask is not None else None
        path = line.copy()
        off_mask = self._lap_off_mask
        for j, start in enumerate(measured):
            end = measured[(j + 1) % len(measured)]
            span = int((end - start) % n)
            if span < 2:
                continue
            u = (np.arange(1, span) / span)[:, None]
            indices = (start + np.arange(1, span)) % n
            offset = (1 - u) * (line[start] - trajectory[start]) + u * (line[end] - trajectory[end])
            traj_bridge = trajectory[indices] + offset
            gap_off = off_mask is not None and bool(off_mask[indices].any())
            if gap_off and len(measured) >= 6:
                # Estimate entry/exit unit tangents over k=3 measured steps (~6 cm) rather than a noisy
                # 1-step diff right at the dropout edge.
                k = min(3, len(measured) // 3)
                prev_idx = measured[j - k]
                next_idx = measured[(j + 1 + k) % len(measured)]
                a, b = line[start], line[end]
                t0 = a - line[prev_idx]
                t1 = line[next_idx] - b
                n0, n1 = float(np.linalg.norm(t0)), float(np.linalg.norm(t1))
                chord = b - a
                c_len = float(np.linalg.norm(chord))
                if n0 > 1e-6 and n1 > 1e-6 and c_len > 1e-6:
                    u0, u1 = t0 / n0, t1 / n1
                    # Only replace traj_bridge with a smooth cubic spline on gentle/moderate bends (<= 75 deg)
                    # where an off-track bulge occurred; on > 75 deg hairpin corners the car's room-heading
                    # arc is the only measurement of the corner apex and traj_bridge already follows it cleanly.
                    turn_rad = math.acos(float(np.clip(np.dot(u0, u1), -1.0, 1.0)))
                    if turn_rad <= math.radians(75.0):
                        tan_mag = c_len / max(math.cos(turn_rad / 4.0) ** 2, 0.5)
                        m0 = u0 * tan_mag
                        m1 = u1 * tan_mag
                        cubic = (a + (3 * u**2 - 2 * u**3) * chord
                                 + u * (1 - u)**2 * m0 - u**2 * (1 - u) * m1)
                        if float(np.max(np.linalg.norm(cubic - traj_bridge, axis=1))) <= 0.16:
                            path[indices] = cubic
                            continue
            path[indices] = traj_bridge
        return path

    # 2026-12-13: the map shown live is smoothed by a circular Gaussian of 5 cm along the line instead of only
    # LapMap's 1-2-1 filter (2 cm steps: sigma 1.4 cm). Turning jitter of the 13:23-14:29 maps was ~6x the traced
    # board's; 5 cm brought it to ~1.2-1.9x and lowered the shape error ~20 % (8-12 cm rounded the corners).
    # LapMap (maps 18/20/21) is unchanged: this is map 19 only, which never changes a command.
    SMOOTH_SIGMA_M = 0.05

    def _finish(self, t, match):
        # Demo18Map's "single-lap return" test assumes learning began at the start heading (yaw 0); here a
        # relearned lap begins wherever the start view peaked, so one lap is checked as 360 +- 90 deg above.
        LapMap._finish(self, t, match)
        if self.centerline is not None:
            # LapMap already applied 1-2-1 (= Gaussian sigma sqrt(0.5) steps): add the rest so the total is 5 cm
            extra = math.sqrt(max(self.SMOOTH_SIGMA_M ** 2 - 0.5 * self.STEP ** 2, 0.0))
            smooth = circular_gaussian(self.centerline, extra / self.STEP)
            if _self_intersects(smooth):
                self.centerline = None
                self.closed_at = None
                self.finish_status = "self-intersecting lap"
                return
            self.centerline = smooth
            self._index = int(np.argmin(np.linalg.norm(self.centerline - match[:2], axis=1)))

    def _relearn(self, pose) -> None:
        """This lap could not be closed: start learning again here, at the start."""
        self.last_failure = self.finish_status
        self.relearned += 1
        self.pose = np.r_[pose[:2], self.anchor_pose[2] + wrap(pose[2] - self.anchor_pose[2])]
        self.observations = []
        self.trail.clear()
        self.lap_path = None
        self.distance = 0.0
        self._last_observation = -math.inf
        self._peak = None
        self._learn_peak = None
        self._keyframes = []
        self._last_kf_dist = -math.inf
        self.off_board_s = 0.0
        self._blind_hold_dist = 0.0
        self._seen_lane_s = 0.0
        self._outside_streak = 0
        self._blind_trail_start = None
        self.currently_off_lines = False
        self.off_lines_reason = ""
        self._broken_lap = False
        self.finish_status = "awaiting visual return"

    # ---- tracking & localization --------------------------------------------------------------
    TRACK_DIST_M = 0.14              # max distance from learned lane to stay localized (display-only)
    TRACK_HEADING_RAD = 1.15         # ~66 deg: covers tight smoothed U-turns while rejecting opposite hairpin leg
    TRACK_GLOBAL_HEADING_RAD = 0.85  # ~49 deg: tighter heading gate for global re-acquisition
    LANDMARK_PERIOD_S = 0.15         # visual landmark check cadence during tracking
    LANDMARK_MIN_INLIERS = 28        # when already near the landmark & heading agrees
    LANDMARK_RECOVER_INLIERS = 35    # when recovering from lost position anywhere on the lap
    START_TRACK_MIN_INLIERS = 30     # post-closure start return threshold (40 stays for initial lap learning)

    def _detect_sift(self, frame, t: float):
        if self._last_sift is not None and self._last_sift[0] == t:
            return self._last_sift[1]
        feats = self.start_view._detect(frame)
        self._last_sift = (t, feats)
        return feats

    def _best_track_match(self, *, global_only: bool = False):
        """Find the nearest heading-consistent centerline sample (index, dist_m, heading_err_rad) or None."""
        line = self.centerline
        if line is None:
            return None
        n = len(line)
        if not global_only:
            predicted = self._index + round(self._progress / self.STEP)
            indices = (predicted + np.arange(-12, 18)) % n
            dists = np.linalg.norm(line[indices] - self.pose[:2], axis=1)
            tang = line[(indices + 2) % n] - line[(indices - 2) % n]
            herr = np.abs(wrap(np.arctan2(tang[:, 1], tang[:, 0]) - self.pose[2]))
            gated = (dists <= self.TRACK_DIST_M) & (herr <= self.TRACK_HEADING_RAD)
            if gated.any():
                valid = np.flatnonzero(gated)
                best = valid[int(np.argmin(dists[valid] + 0.05 * herr[valid]))]
                return int(indices[best]), float(dists[best]), float(herr[best])
        # Global heading-consistent fallback so a temporary slip never traps the index on the wrong leg.
        all_idx = np.arange(n)
        dists = np.linalg.norm(line - self.pose[:2], axis=1)
        tang = line[(all_idx + 2) % n] - line[(all_idx - 2) % n]
        herr = np.abs(wrap(np.arctan2(tang[:, 1], tang[:, 0]) - self.pose[2]))
        gated = (dists <= self.TRACK_DIST_M) & (herr <= self.TRACK_GLOBAL_HEADING_RAD)
        if not gated.any():
            return None
        valid = np.flatnonzero(gated)
        best = valid[int(np.argmin(dists[valid] + 0.08 * herr[valid]))]
        return int(best), float(dists[best]), float(herr[best])

    def local_course(self, *, update: bool = True) -> np.ndarray | None:
        """Display-only Map 19 track localization: wide local window + heading-gated global fallback."""
        if self.centerline is None or self.gap > 4:
            return None
        hit = self._best_track_match()
        if hit is None:
            return None
        idx, _, _ = hit
        if update:
            self._index = idx
            self._progress = 0.0
        line = self.centerline
        ahead = line[(idx + np.arange(21)) % len(line)]
        return (ahead - self.pose[:2]) @ rotation(self.pose[2])

    def _track_update(self, frame, t: float, *, on_board: bool, off_lines: bool, cue) -> None:
        """Keep pose locked to the learned map via periodic visual landmarks and gentle lateral damping."""
        line = self.centerline
        if line is None:
            return
        n = len(line)
        # 1) Periodic visual relocalization against the loop-closed landmark bank (~every 35 cm).
        if on_board and self._landmarks and t - self._last_lm_t >= self.LANDMARK_PERIOD_S:
            self._last_lm_t = t
            current = self._detect_sift(frame, t)
            if current is not None:
                near_hit = self._best_track_match()
                recovering = near_hit is None
                # Prefer landmarks whose stored heading is within +-55 deg; scan all when recovering.
                cands = [lm for lm in self._landmarks
                         if abs(wrap(lm["pose"][2] - self.pose[2])) <= 0.96]
                if recovering or not cands:
                    cands = self._landmarks
                best_lm = None
                for lm in cands:
                    match = self.start_view.match_features(current, lm["ref"])
                    if match is None:
                        continue
                    inl, img_turn = match
                    lm_yaw = lm["pose"][2] + img_turn
                    dyaw = wrap(lm_yaw - self.pose[2])
                    if not recovering:
                        if inl < self.LANDMARK_MIN_INLIERS:
                            continue
                        if abs(dyaw) > 0.70 or float(np.linalg.norm(lm["pose"][:2] - self.pose[:2])) > 0.22:
                            continue
                    else:
                        if inl < self.LANDMARK_RECOVER_INLIERS:
                            continue
                    if best_lm is None or inl > best_lm[0]:
                        best_lm = (inl, lm, dyaw)
                if best_lm is not None:
                    inl, lm, dyaw = best_lm
                    if recovering:
                        w = 0.85
                        self.pose[2] += w * dyaw
                        self.pose[:2] = (1.0 - w) * self.pose[:2] + w * lm["pose"][:2]
                    else:
                        # Yaw from distant room walls is parallax-free; along-track XY triggers over
                        # +-15 cm on straights, so apply strong yaw + moderate lateral + gentle along-track.
                        w_yaw = min(0.65, inl / 80.0)
                        w_lat = min(0.45, inl / 90.0)
                        w_along = min(0.15, inl / 250.0)
                        self.pose[2] += w_yaw * dyaw
                        diff = lm["pose"][:2] - self.pose[:2]
                        hy = lm["pose"][2]
                        t_hat = np.array([math.cos(hy), math.sin(hy)])
                        n_hat = np.array([-t_hat[1], t_hat[0]])
                        self.pose[:2] += (w_along * float(np.dot(diff, t_hat))) * t_hat
                        self.pose[:2] += (w_lat * float(np.dot(diff, n_hat))) * n_hat
                    # Keep index synced to the updated pose
                    hit_after = self._best_track_match()
                    if hit_after is not None:
                        self._index = hit_after[0]
                        self._progress = 0.0
                    self.landmark_fixes += 1
        # 2) Gentle lateral-only drift damping when the camera confirms we are cleanly inside the lane.
        if on_board and not off_lines and cue is not None and cue[0] == "TRACKING" and abs(float(cue[1])) <= 0.90:
            hit = self._best_track_match()
            if hit is not None and hit[1] <= 0.12 and hit[2] <= 0.75:
                idx = hit[0]
                tang = line[(idx + 2) % n] - line[(idx - 2) % n]
                tn = float(np.linalg.norm(tang))
                if tn > 1e-6:
                    t_hat = tang / tn
                    n_hat = np.array([-t_hat[1], t_hat[0]])
                    lat_err = float(np.dot(line[idx] - self.pose[:2], n_hat))
                    self.pose[:2] += 0.08 * lat_err * n_hat

    # ---- start --------------------------------------------------------------------------------
    def start_alignment(self, frame, t: float, *, pose_known: bool = True):
        """The pose at the best whole-image match of the start, carried to now. None until it passed."""
        if self.anchor is None or self.distance < 1.0 or t - self._match_at < 0.08:
            return None
        self._match_at = t
        current = self._detect_sift(frame, t)
        match = self.start_view.match_features(current, self.start_view.ref) if current is not None else None
        inliers = match[0] if match else 0
        self.last_inliers = inliers
        min_inl = self.START_TRACK_MIN_INLIERS if self.centerline is not None else StartView.MIN_INLIERS
        if inliers >= min_inl and (self._peak is None or inliers > self._peak[0]):
            self._peak = (inliers, self.pose.copy(), match[1], t)
            return None
        if self._peak is None:
            return None
        best, est, image_turn, t_best = self._peak
        if inliers > 0.6 * best and t - t_best < 0.8:
            return None                            # still near the best view: wait for it to pass
        self._peak = None
        # At t_best the car was at the start: correct the estimate there and carry the motion since.
        laps = round((est[2] - self.anchor_pose[2]) / (2 * math.pi))
        true_yaw = self.anchor_pose[2] + 2 * math.pi * laps + image_turn
        dyaw = true_yaw - est[2]
        since = rotation(dyaw) @ (self.pose[:2] - est[:2])
        return np.r_[self.anchor_pose[:2] + since, self.pose[2] + dyaw]


class RoomMapDrive(Demo18Drive):
    """Map 19: the RoomMap learner in a worker thread; commands are never touched."""

    LEARNER = RoomMap

    def __init__(self, learner, motion, *, accelerate=False):
        super().__init__(learner, motion, accelerate=False)
        self._jobs: queue.Queue = queue.Queue(maxsize=3)
        self._lock = threading.Lock()
        self.dropped = 0
        self._last_cue = None
        self._snapshot = (None, [], None, False, None, None, False, "", "learning")
        self._worker = threading.Thread(target=self._run, name="room-map", daemon=True)
        self._worker.start()

    # driving thread -------------------------------------------------------------------------------
    def measure(self, result):
        cmd = getattr(result, "command", None)
        if cmd is not None:
            self._last_cue = (
                getattr(cmd, "state", ""),
                float(getattr(cmd, "e_near", 0.0)),
                float(getattr(result, "confidence", 0.0)),
            )
        else:
            self._last_cue = None
        return super().measure(result)

    def submit(self, frame, t, line, tier, wheel, speed) -> None:
        try:
            self._jobs.put_nowait((frame, t, line, tier, wheel, speed, self._last_cue))
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        self._jobs.put(None)
        self._worker.join(timeout=10)

    def observe(self, frame, t, line, tier, *, cue=None):
        """Run one map step, forwarding the lane detector's (state, e_near, conf) cue if available."""
        if cue is None:
            cue = self._last_cue
        if self.last_frame_time is None:
            self.motion.t = t
        elif t - self.last_frame_time > 0.25:
            self.reset_motion(t)
            self.learner.motion = type(self.learner.motion)()
            self.learner.gap = 5
            if self.learner.centerline is not None:
                self.suspend()
        self.last_frame_time = t
        xy, yaw = self.motion.point(0), self.motion.psi
        while self.motion.t < t - 1e-9:
            self.motion.step(min(0.01, t - self.motion.t))
        delta = np.r_[(self.motion.point(0) - xy) @ rotation(yaw), self.motion.psi - yaw]
        fixes_before = self.learner.landmark_fixes
        self.learner.observe(frame, t, line, tier, command_motion=delta, cue=cue)
        if self.learner.centerline is not None and self.learner.landmark_fixes > fixes_before:
            self.localized = True
        self._count_lap(frame, t)
        self.tracking = (
            self.learner.centerline is not None and self.localized and self.learner.local_course() is not None
        )
        if self.tracking:
            self.tracked_frames += 1

    # map thread -----------------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            frame, t, line, tier, wheel, speed, cue = job
            try:
                self.observe(frame, t, line, tier, cue=cue)
                self.issued(t, wheel, speed)
            except Exception as exc:          # the map must never stop the drive
                print(f"map 19: {exc!r}")
            self._publish()

    def _path(self):
        m = self.learner
        if m.centerline is not None:
            return m.lap_path
        return np.asarray([e[2][:2] for e in m.trail]).reshape(-1, 2)

    def _path_off_lines(self):
        m = self.learner
        if m.centerline is not None:
            return m.lap_off_lines
        return np.asarray([bool(e[4]) if len(e) > 4 else False for e in m.trail], dtype=bool)

    def _publish(self) -> None:
        learner = self.learner
        if learner.centerline is not None:
            lines = [learner.centerline]
        else:
            lines = [obs.line @ rotation(obs.pose[2]).T + obs.pose[:2] for obs in learner.observations[-400:]]
        trail = self._path()
        off_mask = self._path_off_lines()
        phase_txt = self.phase
        with self._lock:
            self._snapshot = (
                learner.centerline, lines, learner.pose.copy(), self.tracking,
                trail, off_mask.copy() if off_mask is not None else None,
                learner.currently_off_lines, learner.off_lines_reason, phase_txt,
            )

    @property
    def phase(self):
        learner = self.learner
        if learner.centerline is None:
            return f"learning (start match {learner.last_inliers})" if learner._peak or learner._learn_peak or learner.last_inliers else "learning"
        return "tracking" if self.tracking else "position uncertain"

    def report(self):
        out = super().report()
        # Keep localization and the 2 cm progress grid in the camera's original
        # coordinate system. Convert both exported paths and distances together.
        m = self.learner
        scale = m.metric_scale
        closed = m.centerline is not None
        path = self._path()
        out.update(board_hint_cm=m.board_cm, visible_board_span_cm=m.board_seen_cm,
                   metric_scale=scale, vehicle_path_m=(path * scale).tolist(),
                   inferred_samples=m.inferred.tolist() if closed else None,
                   lap_clean=bool(m.lap_clean) if closed else None,
                   lap_off_lines_s=m.lap_off_lines_s if closed else None,
                   off_track_events=m.off_track_events if closed else [],
                   off_lines_samples=m.lap_off_lines.tolist() if (closed and m.lap_off_lines is not None) else None,
                   command_gain=m.travel.gain, predicted_frames=m.travel.predicted_frames,
                   predicted_m=m.travel.predicted_m * scale, rejected_steps=m.travel.rejected,
                   lap_distance_m=m.lap_distance * scale if (closed and m.lap_distance is not None) else None,
                   lap_start_s=m.anchor_time if closed else None)
        if closed:
            out["centerline_m"] = (m.centerline * scale).tolist()
            out["max_gap_m"] = m.max_gap_m * scale
        out.update(mode="display_only_room", relearned_laps=self.learner.relearned,
                   laps_off_board=self.learner.laps_off_board,
                   last_failed_lap=self.learner.last_failure, room_heading_frames=self.learner.heading.ok,
                   ground_forward_frames=self.learner.forward.ok, ground_forward_missed=self.learner.forward.missed,
                   room_heading_missed=self.learner.heading.missed, frames_dropped_by_map=self.dropped,
                   landmark_fixes=self.learner.landmark_fixes, landmarks_saved=len(self.learner._landmarks),
                   laps_seen=self.complete_laps, travelled_m=round(self.learner.distance * scale, 2),
                   video_freezes=self.learner.freezes)
        return out

    def save(self, path):
        super().save(path)
        image = self.map_image()
        if image is not None:
            cv2.imwrite(str(path.with_suffix(".png")), image)

    def map_image(self, size=480):
        learner = self.learner
        lines = ([learner.centerline] if learner.centerline is not None else
                 [obs.line @ rotation(obs.pose[2]).T + obs.pose[:2] for obs in learner.observations])
        trail = self._path()
        off_mask = self._path_off_lines()
        if not lines and not len(trail):
            return None
        img = np.full((size, size, 3), 25, np.uint8)
        pts = np.vstack([trail, *lines])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale = (size - 84) / max(float((hi - lo).max()), 0.2)

        def to_px(p):                          # top view: forward at the start = up, left = left
            p = np.asarray(p, float)
            return np.rint((0.5 * (lo + hi) - p)[..., ::-1] * scale + size / 2).astype(np.int32)

        closed = learner.centerline is not None
        blue, red, green, amber = (255, 164, 65), (65, 70, 255), (120, 235, 95), (35, 180, 255)
        if len(trail) >= 2:
            tpx = to_px(trail)
            if off_mask is not None and len(off_mask) == len(trail) and off_mask.any():
                for i in range(1, len(tpx)):
                    is_off = bool(off_mask[i] or off_mask[i - 1])
                    cv2.line(img, tuple(tpx[i - 1]), tuple(tpx[i]), red if is_off else blue,
                             3 if is_off else 2, cv2.LINE_AA)
            else:
                cv2.polylines(img, [tpx], False, blue, 2, cv2.LINE_AA)
        if closed:
            points = to_px(learner.centerline)
            for i, p in enumerate(points):
                color = amber if learner.inferred[i] or learner.inferred[i - 1] else green
                cv2.line(img, tuple(points[i - 1]), tuple(p), color, 2, cv2.LINE_AA)
        else:
            cv2.polylines(img, [to_px(line) for line in lines], False, green, 1, cv2.LINE_AA)
        legend = [("Car path", blue), ("Off-lines", red), ("Lane", green), ("Inferred", amber)]
        for i, (name, color) in enumerate(legend):
            cv2.putText(img, name, (10 + i * (size // 4), size - 12), cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, cv2.LINE_AA)
        cv2.circle(img, tuple(to_px(learner.anchor_pose[:2])), 6, (255, 255, 255), 2)
        header = learner.finish_status
        if closed:
            n_ev = len(learner.off_track_events)
            header = f"{header} (clean)" if n_ev == 0 else f"{header} ({n_ev} off-line exit{'s' if n_ev != 1 else ''}, {learner.lap_off_lines_s:.1f}s)"
        cv2.putText(img, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .52,
                    (230, 230, 230) if (not closed or learner.lap_clean) else red, 1, cv2.LINE_AA)
        return img

    def draw_overlay(self, image, *, inset=True):
        with self._lock:
            centerline, lines, pose, tracking, trail, off_mask, off_now, off_reason, phase_txt = self._snapshot
        out = image.copy()
        hud = f"MAP 19 {phase_txt.upper()}  |  DEMO 17 CONTROL"
        if off_now:
            hud += f"  |  OFF-LINES ({off_reason})"
        cv2.putText(out, hud, (8, 57), cv2.FONT_HERSHEY_SIMPLEX, .48,
                    (65, 70, 255) if off_now else (0, 233, 255), 1, cv2.LINE_AA)
        if not inset or trail is None or (not lines and not len(trail)):
            return out
        pane = out[83:204, -160:-8]
        points = np.vstack([trail, *lines])
        lo, hi = points.min(axis=0), points.max(axis=0)
        scale = min(102 / max(hi[0] - lo[0], .16), 134 / max(hi[1] - lo[1], .16))
        center = (lo + hi) / 2
        pane[:] = (25, 25, 25)

        def pixel(p):
            return np.rint((center - p)[..., ::-1] * scale + [76, 60]).astype(np.int32)

        if len(trail) >= 2:
            tpx = pixel(trail)
            if off_mask is not None and len(off_mask) == len(trail) and off_mask.any():
                for i in range(1, len(tpx)):
                    is_off = bool(off_mask[i] or off_mask[i - 1])
                    cv2.line(pane, tuple(tpx[i - 1]), tuple(tpx[i]),
                             (65, 70, 255) if is_off else (255, 164, 65),
                             2 if is_off else 1, cv2.LINE_AA)
            else:
                cv2.polylines(pane, [tpx], False, (255, 164, 65), 1, cv2.LINE_AA)
        cv2.polylines(pane, [pixel(line) for line in lines], centerline is not None,
                      (160, 240, 70) if centerline is not None else (0, 210, 245), 1, cv2.LINE_AA)
        if tracking and pose is not None:
            rear = pixel(pose[:2])
            nose = pixel(pose[:2] + .07 * np.array([math.cos(pose[2]), math.sin(pose[2])]))
            cv2.circle(pane, tuple(rear), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.arrowedLine(pane, tuple(rear), tuple(nose), (255, 255, 255), 2, cv2.LINE_AA, tipLength=.45)
        return out
