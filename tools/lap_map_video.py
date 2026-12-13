"""Side-by-side demonstration of the lane measurements and the learned map."""
import math

import cv2
import numpy as np

from mobilcar.lap_map import rotation


INK = (225, 233, 241)
MUTED = (163, 180, 199)
GOLD = (67, 201, 250)
TEAL = (186, 226, 63)
PANEL = (30, 26, 22)
GRID = (56, 49, 42)
WIDTH, HEIGHT = 1280, 720


def label(frame, title, x, y, size=0.52, color=INK, weight=1):
    cv2.putText(frame, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


class LapMapVideo:
    def __init__(self, run_label):
        self.run_label = run_label.replace("_", " ").upper()
        self.start_image = None
        self.match_image = None
        self._match_pixels = None
        self.match_time = None
        self._anchor_time = None
        self._closure_image_saved = False
        self._learner = None
        self._closed_bounds = None
        self._cache = []

    def render(self, fpv, raw, learner, t, laps, resets, hint, localized, *, tracker=None):
        frame = np.full((HEIGHT, WIDTH, 3), (23, 20, 17), dtype=np.uint8)
        label(frame, f"{self.run_label}  /  ONE-LAP TRACK MAPPING", 24, 37, 0.73, weight=2)
        label(frame, f"SIMULATION   {t:05.2f} s    |    Laps {laps}    |    Resets {resets}", 773, 36, 0.55, MUTED)
        label(frame, "CAR CAMERA", 24, 72, 0.55, GOLD, 2)
        label(frame, "LEARNED CENTRELINE", 684, 72, 0.55, TEAL, 2)
        frame[83:443, 24:664] = cv2.resize(fpv, (640, 360))
        frame[83:599, 684:1256] = PANEL
        marker_visible = tracker.tracking if tracker is not None and learner.centerline is not None else localized
        self._draw_map(frame[83:599, 684:1256], learner, marker_visible, show_inferred=tracker is not None)

        if self._learner is not learner:
            self._learner = learner
            self.start_image = self.match_image = None
            self.match_time = None
            self._match_pixels = None
            self._anchor_time = None
            self._closure_image_saved = False
        if learner.anchor_time is not None and self._anchor_time != learner.anchor_time:
            self.start_image = raw.copy()
            self._anchor_time = learner.anchor_time
        if (learner.match_pixels is not None and learner.match_pixels is not self._match_pixels
                and not self._closure_image_saved):
            self.match_image = raw.copy()
            self._match_pixels = learner.match_pixels
            self.match_time = t
            self._closure_image_saved = tracker is not None and learner.closed_at is not None
        self._draw_match(frame, learner.closed_at is not None)

        if learner.closed_at is not None:
            word = f"MAP CLOSED AT {learner.closed_at:.2f} s"
            explanation = "Visual return confirmed. Drift corrected across the lap."
            if not localized:
                explanation = "Simulator reset. Saved map retained; hints paused."
            elif hint is not None:
                direction, distance = hint
                explanation = f"Map preview: {'left' if direction > 0 else 'right'} turn in {distance * 100:.0f} cm."
            color = TEAL
        elif learner.closure_hits:
            word = f"VERIFYING RETURN   {min(learner.closure_hits, 3)} / 3"
            explanation = "Matching road features to the start image."
            color = GOLD
        else:
            word = f"LEARNING   {len(learner.observations)} CAMERA SAMPLES"
            explanation = "Each visible line is placed using estimated vehicle motion."
            color = GOLD
        if learner.relocalized_at is not None and t - learner.relocalized_at < 2.0:
            explanation = "Simulator reset. Position recovered from earlier camera images."
        if tracker is not None and learner.closed_at is not None:
            status = "TRACKING ON SAVED MAP" if tracker.tracking else "WAITING FOR POSITION"
            word = f"{status}   |   LAP {laps + 1}"
            explanation = f"Map saved at {learner.closed_at:.2f} s. Demo 17 controls the car."
        elif tracker is not None and learner.finish_status != "awaiting visual return":
            explanation = f"Waiting for a verified map: {learner.finish_status}."
        label(frame, word, 684, 631, 0.68, color, 2)
        label(frame, explanation, 684, 657, 0.47, MUTED)
        footer = ("WHITE ARROW  /  ESTIMATED CAR POSITION      GOLD  /  INTERPOLATED SEGMENTS"
                  if tracker is not None else
                  "1  SAVE START IMAGE      2  ACCUMULATE LANE SAMPLES      3  VERIFY RETURN AND CLOSE MAP")
        label(frame, footer, 24, 700, 0.61, INK, 1)
        return frame

    def _draw_map(self, pane, learner, localized, *, show_inferred=False):
        if getattr(self, "_map_learner", None) is not learner:
            self._map_learner = learner
            self._cache = []
            self._closed_bounds = None
        for obs in learner.observations[len(self._cache):]:
            self._cache.append(obs.line @ rotation(obs.pose[2]).T + obs.pose[:2])
        closed = learner.centerline is not None
        lines = [learner.centerline] if closed else self._cache
        # Rotate the local map so the vehicle initially faces the top of the panel.
        points = np.vstack([np.zeros((1, 2)), *lines])
        if self._closed_bounds is None:
            lo, hi = points.min(axis=0), points.max(axis=0)
            centre = (lo + hi) / 2
            spans = np.maximum(hi - lo + .16, .45)
            if closed:
                self._closed_bounds = centre, spans
        else:
            centre, spans = self._closed_bounds
        height, width = pane.shape[:2]
        scale = min((height - 32) / spans[0], (width - 32) / spans[1])

        def px(p):
            return np.rint((centre - p)[..., ::-1] * scale + [width / 2, height / 2]).astype(np.int32)

        for x in range(int(px(np.zeros(2))[0] % (scale / 10)), width, max(1, round(scale / 10))):
            cv2.line(pane, (x, 0), (x, height), GRID)
        for y in range(int(px(np.zeros(2))[1] % (scale / 10)), height, max(1, round(scale / 10))):
            cv2.line(pane, (0, y), (width, y), GRID)
        if lines:
            cv2.polylines(pane, [px(line) for line in lines], closed, TEAL if closed else (124, 148, 161),
                          3 if closed else 1, cv2.LINE_AA)
        if closed and show_inferred and learner.inferred is not None:
            points = px(learner.centerline)
            for i in np.flatnonzero(learner.inferred | np.roll(learner.inferred, -1)):
                cv2.line(pane, tuple(points[i]), tuple(points[(i + 1) % len(points)]), GOLD, 3, cv2.LINE_AA)
        if self._cache and not closed:
            cv2.polylines(pane, [px(self._cache[-1])], False, GOLD, 3, cv2.LINE_AA)
        origin = px(np.zeros(2))
        cv2.circle(pane, tuple(origin), 8, GOLD, 2, cv2.LINE_AA)
        label(pane, "START", min(origin[0] + 13, width - 67), max(origin[1] - 9, 18), 0.43, GOLD, 1)
        if localized:
            xy, angle = learner.pose[:2], learner.pose[2]
            front = xy + np.array([math.cos(angle), math.sin(angle)]) * 0.055
            cv2.arrowedLine(pane, tuple(px(xy)), tuple(px(front)), (255, 255, 255), 2, cv2.LINE_AA, tipLength=.38)

    def _draw_match(self, frame, closed):
        left, right, top = 24, 352, 474
        label(frame, "SAVED START", left, 466, 0.48, MUTED)
        label(frame, "RETURN FRAME", right, 466, 0.48, MUTED)
        for x, img in ((left, self.start_image), (right, self.match_image)):
            if img is None:
                cv2.rectangle(frame, (x, top), (x + 312, top + 175), PANEL, -1)
            else:
                frame[top:top + 175, x:x + 312] = cv2.resize(img, (312, 175))
        if self._match_pixels is not None and self.match_image is not None:
            saved, found = self._match_pixels
            for a, b in zip(saved, found):
                a = np.rint(a * [312 / 640, 175 / 360] + [left, top]).astype(int)
                b = np.rint(b * [312 / 640, 175 / 360] + [right, top]).astype(int)
                color = TEAL if closed else GOLD
                cv2.line(frame, tuple(a), tuple(b), color, 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(a), 3, color, 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(b), 3, color, 1, cv2.LINE_AA)
            label(frame, f"{len(saved)} consistent feature matches   |   return image {self.match_time:.2f} s",
                  left, 674, 0.48, MUTED)
