"""Obstacle detection in the camera image with ground-plane projection to bird's-eye view.

Detects road obstacles (e.g. orange/red traffic cones) in the cropped camera
frame, finds both endpoints of the obstacle's base where it touches the road,
projects those base endpoints into bird's-eye coordinates through Roi.frame_to_bird(),
confirms detections across consecutive frames, and marks whether each obstacle
overlaps the planned driving corridor.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import ObstacleConfig
from .lane_detector import Detection
from .roi import Roi


@dataclass
class Obstacle:
    bird_x: float                                  # center x of base in bird's-eye pixels
    bird_y: float                                  # y of base in bird's-eye pixels (ground contact)
    width_px: float                                # estimated base width in bird's-eye pixels
    left_x: float                                  # left base endpoint x in bird's-eye pixels
    right_x: float                                 # right base endpoint x in bird's-eye pixels
    confidence: float                              # 0..1 detection confidence
    base_left_frame: tuple[float, float] = (0.0, 0.0)   # left base endpoint in cropped camera frame
    base_right_frame: tuple[float, float] = (0.0, 0.0)  # right base endpoint in cropped camera frame
    bbox_frame: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h) in cropped camera frame
    frames_seen: int = 1                           # consecutive confirmed frames
    in_path: bool = False                          # True if base overlaps the driving corridor


@dataclass
class _Track:
    obs: Obstacle
    frames_seen: int
    missed: int = 0


class ObstacleDetector:
    def __init__(self, cfg: ObstacleConfig, vehicle_half_corridor_px: float = 65.0):
        self.cfg = cfg
        self.vehicle_half_corridor_px = float(vehicle_half_corridor_px)
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        self._tracks.clear()

    def cone_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Binary mask of orange/red obstacle pixels (rejects grey/white paint and shadows)."""
        c = self.cfg
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        hue_ok = (h <= c.h_low_max) | (h >= c.h_high_min)
        mask = (hue_ok & (s >= c.s_min) & (v >= c.v_min)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return mask

    def _raw_detections(self, frame_bgr: np.ndarray, roi: Roi, horizon_row: int) -> list[Obstacle]:
        c = self.cfg
        fh, fw = frame_bgr.shape[:2]
        bw, bh = roi.bird_size
        mask = self.cone_mask(frame_bgr)
        min_ground_y = max(roi.top_row, int(horizon_row))

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        found: list[Obstacle] = []

        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < c.min_area_px:
                continue
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if h < c.min_height_px:
                continue
            if w / max(h, 1) > c.max_aspect_ratio:
                continue

            # Base of the obstacle = where it touches the road (bottom of the component).
            y_base = y0 + h - 1
            if y_base < min_ground_y or y_base >= fh:
                continue

            # Measure base width from the lowest 25% of rows of this blob.
            comp = labels[y0:y0 + h, x0:x0 + w] == i
            base_band_start = max(0, int(h * 0.75))
            _, bx = np.nonzero(comp[base_band_start:])
            if len(bx) == 0:
                continue
            x_left_f = float(x0 + int(bx.min()))
            x_right_f = float(x0 + int(bx.max()))
            y_base_f = float(y_base)

            # Project BOTH base endpoints onto the bird's-eye ground plane.
            bird_pts = roi.frame_to_bird(np.array([[x_left_f, y_base_f], [x_right_f, y_base_f]], dtype=np.float32))
            bx_l = float(min(bird_pts[0, 0], bird_pts[1, 0]))
            bx_r = float(max(bird_pts[0, 0], bird_pts[1, 0]))
            by = float(0.5 * (bird_pts[0, 1] + bird_pts[1, 1]))
            width_bird = bx_r - bx_l
            center_bird = 0.5 * (bx_l + bx_r)

            if not (0.0 <= by < bh):
                continue
            if not (c.min_width_bird_px <= width_bird <= c.max_width_bird_px):
                continue
            if not (-bw <= center_bird <= 2.0 * bw):
                continue

            mean_s = float(np.mean(hsv[y0:y0 + h, x0:x0 + w, 1][comp]))
            area_score = min(1.0, area / max(c.min_area_px * 4.0, 1.0))
            sat_score = min(1.0, max(0.0, (mean_s - c.s_min) / 100.0))
            conf = float(np.clip(0.55 + 0.30 * area_score + 0.15 * sat_score, 0.0, 1.0))

            found.append(Obstacle(
                bird_x=center_bird,
                bird_y=by,
                width_px=width_bird,
                left_x=bx_l,
                right_x=bx_r,
                confidence=conf,
                base_left_frame=(x_left_f, y_base_f),
                base_right_frame=(x_right_f, y_base_f),
                bbox_frame=(x0, y0, w, h),
                frames_seen=1,
                in_path=False,
            ))
        return found

    def _overlaps_path(self, obs: Obstacle, det: Detection | None) -> bool:
        """True if the obstacle's ground base overlaps the current lane / driving corridor."""
        if det is None or det.poly is None:
            return False
        y = obs.bird_y
        xc = float(np.polyval(det.poly, y))
        xl = float(np.polyval(det.left_poly, y)) if det.left_poly is not None else (xc - det.half_lane)
        xr = float(np.polyval(det.right_poly, y)) if det.right_poly is not None else (xc + det.half_lane)
        # Reject obstacles completely outside the lane boundaries (e.g. off-road cones).
        if obs.right_x < xl or obs.left_x > xr:
            return False
        # Check overlap with the vehicle corridor centered on the planned lane center.
        corr_l = xc - self.vehicle_half_corridor_px
        corr_r = xc + self.vehicle_half_corridor_px
        return obs.right_x >= corr_l and obs.left_x <= corr_r

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi: Roi,
        det: Detection | None,
        horizon_row: int = 0,
    ) -> list[Obstacle]:
        """Detect, project, confirm across frames, and evaluate path overlap."""
        c = self.cfg
        if not c.enabled:
            self._tracks.clear()
            return []

        raw = self._raw_detections(frame_bgr, roi, horizon_row)

        # Associate raw detections with existing tracks (nearest in bird's-eye space).
        matched_tracks: set[int] = set()
        new_tracks: list[_Track] = []
        for obs in raw:
            best_idx = None
            best_dist = c.match_dist_bird_px
            for idx, tr in enumerate(self._tracks):
                if idx in matched_tracks:
                    continue
                dx = obs.bird_x - tr.obs.bird_x
                dy = obs.bird_y - tr.obs.bird_y
                # As the car drives forward, bird_y increases; tolerate slightly more dy than dx.
                dist = float(np.hypot(dx, 0.5 * dy))
                if dist <= best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                matched_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                frames_seen = tr.frames_seen + 1
                obs.frames_seen = frames_seen
                obs.confidence = float(min(1.0, obs.confidence + 0.05 * min(frames_seen - 1, 4)))
                new_tracks.append(_Track(obs, frames_seen, missed=0))
            else:
                new_tracks.append(_Track(obs, 1, missed=0))

        # Keep briefly missed tracks so single-frame flicker doesn't drop confirmation.
        for idx, tr in enumerate(self._tracks):
            if idx not in matched_tracks and tr.missed < c.track_memory_frames:
                new_tracks.append(_Track(tr.obs, tr.frames_seen, missed=tr.missed + 1))

        self._tracks = new_tracks

        confirmed: list[Obstacle] = []
        for tr in self._tracks:
            if tr.frames_seen >= c.confirm_frames and tr.missed == 0:
                tr.obs.in_path = self._overlaps_path(tr.obs, det)
                confirmed.append(tr.obs)
        confirmed.sort(key=lambda o: -o.bird_y)  # nearest (largest bird_y) first
        return confirmed
