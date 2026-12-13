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
  * distance = flow of the marker on the board near the car, after removing the room's turn (~99 % of
    frames; 2.52-2.69 m on every clean lap). The command model only fills the rare frames without it.
  * a lap that cannot be closed (car lifted, heading off) or where the car left the board for 0.5 s or
    more (no line under it: the map would follow the car instead of the line; 12:55 and 13:01 lap 1)
    starts learning again at the start: the map comes from the first CLEAN lap.
  * start    = the whole camera image (room + board) matched to the first frame, closed at the best
    match (about 100 matching points at a real return, under 30 elsewhere).
  * a video freeze (no frame for more than 0.5 s: UDP reconnect, run 15:23:17 28.8-38.7 s): what was learned
    of this lap is dropped and nothing is counted blind across the freeze; the lap in progress can never be
    closed, and learning starts again at the next return to the start view (same start: a new start taken right
    after the freeze put every lap of run 14:43:57 through an exit, and it never closed).
Lane observations, closure correction and the centreline fit are the unchanged LapMap / Demo18Map code.

All map work runs in its own thread, after the command was sent: the driving loop only hands over the
frame (a full queue drops the frame for the map, never for driving).
"""

from __future__ import annotations

import math
import queue
import threading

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

    def update(self, frame, turn: float | None) -> float | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous, self.gray = self.gray, gray
        if previous is None or previous.shape != gray.shape or turn is None:
            return None
        mask = np.zeros_like(gray)
        mask[self.top:self.bottom] = 255
        points = cv2.goodFeaturesToTrack(previous, 120, 0.02, 5, mask=mask, blockSize=5)
        if points is None or len(points) < 4:
            self.missed += 1
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(15, 15), maxLevel=3)
        good = status.ravel() == 1
        if good.sum() < 4:
            self.missed += 1
            return None
        old, new = self.project(points[good, 0]), self.project(tracked[good, 0])
        near = (old[:, 0] > 0.07) & (old[:, 0] < 0.30) & (np.abs(old[:, 1]) < 0.15)
        if near.sum() < 3:
            self.missed += 1
            return None
        forward = float(np.median((old[near] - new[near] @ rotation(turn).T)[:, 0]))
        if not -0.01 < forward < 0.05:            # 0.05 m a frame = 1.25 m/s: not this car
            self.missed += 1
            return None
        self.ok += 1
        return forward


class BoardCheck:
    """Is the car on the board? Board colour = the strip just ahead of the car in the first frame."""

    # Outer lane corners on the pink board run ~2 cm from the physical edge, so clean on-board turns
    # briefly drop the bottom strip's board fraction to 0.21-0.34 while real exits/pickups fall below 0.16.
    OFF_FRACTION = 0.18

    def __init__(self, top: int = 300, bottom: int = 352):
        self.top, self.bottom = top, bottom
        self.ref = None

    def on_board(self, frame) -> bool:
        hsv = cv2.cvtColor(frame[self.top:self.bottom], cv2.COLOR_BGR2HSV)
        if self.ref is None:
            w = hsv.shape[1]
            self.ref = np.median(hsv[20:, w * 5 // 16:w * 11 // 16].reshape(-1, 3), axis=0).astype(int)
        hue = np.abs((hsv[..., 0].astype(int) - self.ref[0] + 90) % 180 - 90)
        same = (hue < 12) & (np.abs(hsv[..., 1].astype(int) - self.ref[1]) < 70)
        return bool(same.mean() >= self.OFF_FRACTION)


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
        self.off_board_s = 0.0             # cumulative off-board time while learning
        self.laps_off_board = 0
        self.start_view = StartView()
        self._peak = None                  # tracking mode: (inliers, est_pose, image_turn, t_best)
        self._learn_peak = None            # learning mode: (inliers, kf, est_pose, est_dist, est_obs, img_turn, t_best)
        self._keyframes: list[dict] = []   # rolling on-board anchors so a blocked/spun frame 0 can still close
        self._last_kf_dist = -math.inf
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

    def observe(self, frame, t: float, line, tier: int = 3, command_motion=None) -> None:
        if self._time is not None and t - self._time > self.FREEZE_GAP_S:
            self._after_freeze(t - self._time)
        dt = 0.0 if self._time is None else min(max(t - self._time, 0.0), 0.2)
        self._time = t
        on_board = self.board.on_board(frame)
        if self.centerline is None and not on_board:
            self.off_board_s += dt
        turn = self.heading.update(frame)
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
        if forward is not None:
            delta[:2] = forward, 0.0    # the rear axle moves straight ahead (no side slip)
        self.pose[:2] += rotation(self.pose[2]) @ delta[:2]
        self.pose[2] += delta[2]
        travelled = max(float(delta[0]), 0.0)
        self.distance += travelled
        if self.centerline is not None:
            self._progress += travelled
            return
        if self.anchor is None and self.distance < 0.08 and self.start_view.set_reference(frame):
            self.anchor = True
            self.anchor_time = t
            self.anchor_pose = self.pose.copy()
        if line is not None and self.distance >= self._last_observation + self.STEP / 3:
            self.observations.append(Observation(self.distance, self.pose.copy(), line.copy(), tier))
            self._last_observation = self.distance
        # Record rolling on-board keyframes so any clean 360 deg lap closes even if frame 0 was
        # obstructed (legs/people) or followed by an early spin/exit/freeze.
        if on_board and (not self._keyframes or self.distance - self._last_kf_dist >= self.KEYFRAME_STEP_M):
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
                # Prune keyframes that can no longer form a clean single lap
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

        self._finish(t_best, match_at_peak)

        if self.centerline is not None:
            # Lock the start reference to the keyframe that closed the map and carry pose to now
            self.start_view.ref = kf["ref"]
            self.anchor = True
            self.anchor_time = kf["t"]
            self.anchor_pose = kf["pose"].copy()
            self.pose = aligned_now
            self.distance = orig_dist
            self._index = int(np.argmin(np.linalg.norm(self.centerline - aligned_now[:2], axis=1)))
            self._progress = 0.0
            self._keyframes = []
        else:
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

    def bridge_gaps(self, line, supported, trajectory):
        """An unseen stretch (the line runs across the image in a U turn) follows the car's own path
        through it, shifted to meet the measured line at both ends, instead of a straight chord."""
        measured = np.asarray(supported)
        n = len(line)
        path = line.copy()
        for j, start in enumerate(measured):
            end = measured[(j + 1) % len(measured)]
            span = int((end - start) % n)
            if span < 2:
                continue
            u = (np.arange(1, span) / span)[:, None]
            indices = (start + np.arange(1, span)) % n
            offset = (1 - u) * (line[start] - trajectory[start]) + u * (line[end] - trajectory[end])
            path[indices] = trajectory[indices] + offset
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
        self.distance = 0.0
        self._last_observation = -math.inf
        self._peak = None
        self._learn_peak = None
        self._keyframes = []
        self._last_kf_dist = -math.inf
        self.off_board_s = 0.0
        self._broken_lap = False
        self.finish_status = "awaiting visual return"

    # ---- start --------------------------------------------------------------------------------
    def start_alignment(self, frame, t: float, *, pose_known: bool = True):
        """The pose at the best whole-image match of the start, carried to now. None until it passed."""
        if self.anchor is None or self.distance < 1.0 or t - self._match_at < 0.08:
            return None
        self._match_at = t
        match = self.start_view.match(frame)
        inliers = match[0] if match else 0
        self.last_inliers = inliers
        if inliers >= StartView.MIN_INLIERS and (self._peak is None or inliers > self._peak[0]):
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
        self._snapshot = (None, [], None, False)
        self._worker = threading.Thread(target=self._run, name="room-map", daemon=True)
        self._worker.start()

    # driving thread -------------------------------------------------------------------------------
    def submit(self, frame, t, line, tier, wheel, speed) -> None:
        try:
            self._jobs.put_nowait((frame, t, line, tier, wheel, speed))
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        self._jobs.put(None)
        self._worker.join(timeout=10)

    # map thread -----------------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            frame, t, line, tier, wheel, speed = job
            try:
                self.observe(frame, t, line, tier)
                self.issued(t, wheel, speed)
            except Exception as exc:          # the map must never stop the drive
                print(f"map 19: {exc!r}")
            self._publish()

    def _publish(self) -> None:
        learner = self.learner
        if learner.centerline is not None:
            lines = [learner.centerline]
        else:
            lines = [obs.line @ rotation(obs.pose[2]).T + obs.pose[:2] for obs in learner.observations[-400:]]
        with self._lock:
            self._snapshot = (learner.centerline, lines, learner.pose.copy(), self.tracking)

    @property
    def phase(self):
        learner = self.learner
        if learner.centerline is None:
            return f"learning (start match {learner.last_inliers})" if learner._peak or learner._learn_peak or learner.last_inliers else "learning"
        return "tracking" if self.tracking else "position uncertain"

    def report(self):
        out = super().report()
        out.update(mode="display_only_room", relearned_laps=self.learner.relearned,
                   laps_off_board=self.learner.laps_off_board,
                   last_failed_lap=self.learner.last_failure, room_heading_frames=self.learner.heading.ok,
                   ground_forward_frames=self.learner.forward.ok, ground_forward_missed=self.learner.forward.missed,
                   room_heading_missed=self.learner.heading.missed, frames_dropped_by_map=self.dropped,
                   laps_seen=self.complete_laps, travelled_m=round(self.learner.distance, 2),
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
        if not lines:
            return None
        img = np.full((size, size, 3), 25, np.uint8)
        pts = np.vstack(lines)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale = (size - 40) / max(float((hi - lo).max()), 0.2)

        def to_px(p):                          # top view: forward at the start = up, left = left
            p = np.asarray(p, float)
            return np.rint(np.stack([(hi[1] - p[..., 1]) * scale + 20,
                                     size - 20 - (p[..., 0] - lo[0]) * scale], axis=-1)).astype(np.int32)

        closed = learner.centerline is not None
        color = (70, 240, 160) if closed else (0, 210, 245)
        for line in lines:
            cv2.polylines(img, [to_px(line)], closed, color, 2 if closed else 1, cv2.LINE_AA)
        cv2.circle(img, tuple(to_px(learner.anchor_pose[:2])), 6, (255, 255, 255), 2)
        cv2.putText(img, learner.finish_status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (230, 230, 230), 1, cv2.LINE_AA)
        return img

    def draw_overlay(self, image, *, inset=True):
        with self._lock:
            centerline, lines, pose, tracking = self._snapshot
        out = image.copy()
        cv2.putText(out, f"MAP 19 {self.phase.upper()}  |  DEMO 17 CONTROL", (8, 57),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 233, 255), 1, cv2.LINE_AA)
        if not inset or not lines:
            return out
        pane = out[83:204, -160:-8]
        points = np.vstack(lines)
        lo, hi = points.min(axis=0), points.max(axis=0)
        scale = min(102 / max(hi[0] - lo[0], .16), 134 / max(hi[1] - lo[1], .16))
        center = (lo + hi) / 2
        pane[:] = (25, 25, 25)

        def pixel(p):
            return np.rint((center - p)[..., ::-1] * scale + [76, 60]).astype(np.int32)

        cv2.polylines(pane, [pixel(line) for line in lines], centerline is not None,
                      (160, 240, 70) if centerline is not None else (0, 210, 245), 1, cv2.LINE_AA)
        if tracking and pose is not None:
            rear = pixel(pose[:2])
            nose = pixel(pose[:2] + .07 * np.array([math.cos(pose[2]), math.sin(pose[2])]))
            cv2.circle(pane, tuple(rear), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.arrowedLine(pane, tuple(rear), tuple(nose), (255, 255, 255), 2, cv2.LINE_AA, tipLength=.45)
        return out
