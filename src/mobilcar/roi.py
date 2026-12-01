"""Region of interest (REQ-03).

The road ahead is a trapezoid in the camera image (near = wide, far = narrow).
We warp that trapezoid to a rectangle - a "bird's-eye" (top-down) view - so
that the lane lines become roughly parallel and easy to measure. Everything
outside the trapezoid (room, furniture, people) is thrown away.

v0.2: the trapezoid reaches close to the horizon, so the far road is seen too.
Because the camera tilts a lot (the horizon moves between ~45% and ~80% of the
frame height), the road's far end is found in every frame (find_horizon) and
everything above it is blanked before the warp.

v0.3 (road crop): the camera frame itself is cut. find_road_end() finds the row
where the road ends, crop_to_road() keeps the full width from a few pixels
above that row down to the bottom, and Roi.for_crop() rebuilds the trapezoid
in the coordinates of the cropped image. The people, room and furniture above
the road are not in the cropped frame at all (no black fill, no pixel mask).
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from .config import RoiConfig


def road_like(frame_bgr: np.ndarray) -> np.ndarray:
    """Pixels that look like the track mat: dark, or blue (OpenCV hue 100-130)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (v <= 60) | ((h >= 100) & (h <= 130) & (s >= 30) & (v <= 170))


def _longest_run(row: np.ndarray) -> int:
    """Length of the longest run of True values in a 1-D bool array."""
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int((ends - starts).max()) if len(starts) else 0


def paint_like(frame_bgr: np.ndarray) -> np.ndarray:
    """White paint (bright, unsaturated) or red curb pixels: the bands that can
    cut the road into pieces (start line, curb, a white line across the road)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (v >= 150) & (s <= 50)
    return white | red_like(hsv)


def red_like(hsv: np.ndarray) -> np.ndarray:
    """Red curb pixels (HSV image)."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 8) | (h >= 170)) & (s >= 110) & (v >= 90)


def _bottom_component(road: np.ndarray, cfg: RoiConfig):
    """Connected components of the mask (8-connected, NO morphological close)
    and the biggest one touching the bottom with area >= crop_min_area."""
    h = road.shape[0]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
    best, best_area = None, 0
    for i in range(1, n):
        top, height, area = stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        if area >= cfg.crop_min_area and top + height - 1 >= h - 12 and area > best_area:
            best, best_area = i, int(area)
    return lab, stats, best


def bottom_component_end(road: np.ndarray, cfg: RoiConfig) -> int | None:
    """Top row of the biggest road-like component touching the bottom (or None)."""
    _, stats, b = _bottom_component(road, cfg)
    return None if b is None else int(stats[b, cv2.CC_STAT_TOP])


def road_region(frame_bgr: np.ndarray, road: np.ndarray, cfg: RoiConfig) -> np.ndarray | None:
    """The road seen from the car: the bottom component, grown over thin paint
    bands (checkered start line, curb, white line across the road) to the road
    piece just above them. A piece is added only if
      - it is at most crop_bridge_rows above the region, in at least
        crop_bridge_contact_px columns,
      - the rows between are mostly (>= crop_bridge_fill) paint or road-like
        (so a beige wall or a gap of room is never bridged), and a band
        thicker than crop_bridge_white_rows also has >= crop_bridge_marked
        red-curb or road-like (checker) pixels (a light floor is not paint),
      - its area is >= crop_min_area.
    Returns a bool mask, or None if there is no road at the bottom."""
    lab, stats, b = _bottom_component(road, cfg)
    if b is None:
        return None
    h, w = road.shape
    fill = paint_like(frame_bgr) | (road > 0)
    marked = red_like(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)) | (road > 0)   # not just "light"
    inreg = np.zeros(stats.shape[0], bool)
    inreg[b] = True
    ys = np.arange(h)[:, None]
    for _ in range(3):
        reg = inreg[lab]
        has = reg.any(axis=0)
        top = np.where(has, reg.argmax(axis=0), h)
        band = (ys < top[None, :]) & (ys >= top[None, :] - cfg.crop_bridge_rows)
        labs = np.where(band, lab, 0)
        best, best_ok = None, 0
        for j in np.unique(labs):
            if j == 0 or inreg[j] or stats[j, cv2.CC_STAT_AREA] < cfg.crop_min_area:
                continue
            cols = np.flatnonzero((labs == j).any(axis=0))
            if len(cols) < cfg.crop_bridge_contact_px:
                continue
            ok, gaps, mark = 0, [], 0
            for x in cols[::4]:                     # every 4th contact column
                rows = np.flatnonzero(lab[:top[x], x] == j)
                y_a, y_b = rows[-1] + 1, top[x]
                gap = fill[y_a:y_b, x]
                if len(gap) == 0 or gap.mean() >= cfg.crop_bridge_fill:
                    ok += 4
                    gaps.append(len(gap))
                    mark += int(marked[y_a:y_b, x].sum())
            # a thick band must show the track (red curb or the black squares of
            # the start line), not only something light: a light floor or wall
            # between the road and the furniture looks like white paint
            thick = bool(gaps) and float(np.median(gaps)) > cfg.crop_bridge_white_rows
            if thick and mark < cfg.crop_bridge_marked * max(1, sum(gaps)):
                continue
            if ok >= cfg.crop_bridge_contact_px and ok > best_ok:
                best, best_ok = j, ok
        if best is None:
            break
        inreg[best] = True
    return inreg[lab]


def wide_rows_end(region: np.ndarray, cfg: RoiConfig) -> int | None:
    """Scan the road region up from the bottom; a row is road if at least
    crop_trim_min_px of its pixels are in the region; the road ends after
    crop_trim_gap_rows non-road rows. This drops narrow paths through which the
    region leaks into the room (a person, a door frame, a chair leg)."""
    counts = region.sum(axis=1)
    miss, last = 0, None
    for y in range(region.shape[0] - 1, -1, -1):
        if counts[y] >= cfg.crop_trim_min_px:
            last, miss = y, 0
        else:
            miss += 1
            if miss >= cfg.crop_trim_gap_rows:
                break
    return last


def road_end_candidates(frame_bgr: np.ndarray, cfg: RoiConfig) -> tuple[int | None, int | None]:
    """(top row of the road region, its wide-rows end) for one frame, or Nones."""
    road = road_like(frame_bgr).astype(np.uint8)
    region = road_region(frame_bgr, road, cfg)
    if region is None:
        return None, None
    rows = np.flatnonzero(region.any(axis=1))
    return int(rows[0]), wide_rows_end(region, cfg)


def wideband_end(road: np.ndarray, cfg: RoiConfig) -> int | None:
    """Wideband scan of the whole road_like mask: a row is road if it has a
    run of at least crop_wide_run_px road-like pixels; the road ends after
    crop_gap_rows non-road rows. Last resort when there is no road region."""
    h = road.shape[0]
    miss, last = 0, None
    for y in range(h - 1, -1, -1):
        if _longest_run(road[y]) >= cfg.crop_wide_run_px:
            last, miss = y, 0
        else:
            miss += 1
            if miss >= cfg.crop_gap_rows:
                return last
    return None


def raw_road_end(frame_bgr: np.ndarray, cfg: RoiConfig) -> tuple[int | None, str]:
    end, src, _ = raw_road_info(frame_bgr, cfg)
    return end, src


def raw_road_info(frame_bgr: np.ndarray, cfg: RoiConfig) -> tuple[int | None, str, int | None]:
    """Road end of ONE frame and how sure we are ("cc", "bridge", "trim", "fallback").

    cc:       the region top, when it does not reach the top of the frame and
              its wide-rows end is at most crop_leak_px lower (no leak).
    bridge:   like cc, but the top comes from a road piece joined over a paint
              band (start line, curb): the paint is extra proof of road, so
              RoadCropper keeps this end even when only one frame saw it.
    trim:     the region leaked into the room through a narrow path: its
              wide-rows end is used.
    fallback: the region reaches the top of the frame (wide-rows end), or there
              is no region (wideband scan of the whole mask). Not trusted to
              move the line up.
    None if nothing usable (at/above crop_bad_end_px, or no road).
    raw_road_info() also returns the region top row (None if no region)."""
    top = None
    road = road_like(frame_bgr).astype(np.uint8)
    region = road_region(frame_bgr, road, cfg)
    if region is None:
        end, src = wideband_end(road, cfg), "fallback"
    else:
        _, stats, b = _bottom_component(road, cfg)
        own_top = int(stats[b, cv2.CC_STAT_TOP])
        top = int(np.flatnonzero(region.any(axis=1))[0])
        trimmed = wide_rows_end(region, cfg)
        if top > cfg.crop_top_touch_px and trimmed is not None and trimmed - top <= cfg.crop_leak_px:
            end, src = top, ("bridge" if top < own_top else "cc")
        elif top > cfg.crop_top_touch_px:
            end, src = trimmed, "trim"
        else:
            end, src = trimmed, "fallback"
    if end is not None and end <= cfg.crop_bad_end_px:
        end = None
    return end, src, top


def find_road_end(frame_bgr: np.ndarray, cfg: RoiConfig, prev_end: int | None = None,
                  hold_end: int | None = None) -> int:
    """Road end row for one frame of a run; see road_end_step()."""
    return road_end_step(frame_bgr, cfg, prev_end, hold_end)[0]


def road_end_step(frame_bgr: np.ndarray, cfg: RoiConfig, prev_end: int | None = None,
                  hold_end: int | None = None) -> tuple[int, bool]:
    """Row of the (full, resized) frame where the road ends, for this frame.

    The raw end (raw_road_end) is checked against prev_end, the previous
    frame's value from this function:
    - nothing usable, or a "fallback" end (the road region reaches the top
      of the frame, so it may include the room), never moves the crop: it keeps hold_end, the end
      the crop used on the previous frame (prev_end when not given). Holding
      the USED end, not prev_end, stops one low "trim" value from becoming
      the new end while the fallback frames follow;
    - a move UP by more than crop_max_jump_px: a "cc"/"bridge" end is trusted and kept
      (keep the road); a "trim" end may move up at most crop_max_jump_px per
      frame;
    - a "trim" end LOWER than prev_end while the region still reaches up to
      prev_end keeps hold_end (a thin far road is cut by the trim, not a leak);
    - other moves DOWN are NOT limited here and are never "confirmed" by the
      wideband: RoadCropper keeps the highest recent end (see RoadCropper),
      so a road that was just seen is not cut by one bad frame.
    With no usable value and no prev_end the configured trapezoid top is used.
    Returns (end, sure): sure is True for a "bridge" end (see RoadCropper).
    """
    h = frame_bgr.shape[0]
    end, src, top = raw_road_info(frame_bgr, cfg)
    sure = src == "bridge" and end is not None
    if prev_end is None:
        end = end if end is not None else int(round(cfg.top_y * h))
    elif end is None or src == "fallback":
        end = hold_end if hold_end is not None else prev_end
    elif src == "trim" and end > prev_end and top is not None and top <= prev_end:
        # the trim cut a road region that still reaches above prev_end: the
        # cut road may be a thin far road, not a leak, so do not walk down
        end = hold_end if hold_end is not None else prev_end
    elif end < prev_end - cfg.crop_max_jump_px:
        if src == "trim":
            end = prev_end - cfg.crop_max_jump_px
    return int(min(end, h - 1)), sure


def crop_to_road(frame: np.ndarray, end: int, margin_px: int) -> tuple[np.ndarray, int]:
    """Keep the full width from margin_px above the road end down to the bottom.
    Returns (crop, y0) with crop = frame[y0:]. No pixel is blanked."""
    y0 = max(0, int(end) - int(margin_px))
    return frame[y0:], y0


class RoadCropper:
    """Crops consecutive frames of one run; keeps the recent road ends (hold).
    Shared by the live reader thread and the pipeline, so it is locked."""

    def __init__(self, cfg: RoiConfig):
        self.cfg = cfg
        self.prev_end: int | None = None        # last find_road_end() value
        self.recent: list[tuple[int, bool]] = [] # (end, sure) of the last frames
        self.end: int | None = None              # end used by the last crop
        self._lock = threading.Lock()

    def crop(self, frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        """Returns (cropped frame, y0, road_end) in full-frame rows. road_end is
        the HIGHEST (smallest row) end seen in at least crop_keep_seen of the
        last crop_keep_frames frames, so the crop keeps a road that was seen a
        moment ago instead of walking down over it when one frame loses the far
        road, while a one-frame leak into the room (a bag joined to the road)
        is not kept for crop_keep_frames frames. An end found over a paint band
        ("bridge") is kept even if only one recent frame saw it."""
        if not self.cfg.crop_enabled:
            return frame, 0, 0
        with self._lock:
            step, sure = road_end_step(frame, self.cfg, self.prev_end, self.end)
            self.prev_end = step
            self.recent = (self.recent + [(step, sure)])[-max(1, self.cfg.crop_keep_frames):]
            seen = max(1, self.cfg.crop_keep_seen)
            ends = sorted(e for e, _ in self.recent)
            end = ends[min(len(ends), seen) - 1]
            end = min([end] + [e for e, s in self.recent if s])   # paint-bridged: once is enough
            self.end = end
        crop, y0 = crop_to_road(frame, end, self.cfg.crop_margin_px)
        return crop, y0, end


def _x_at(p_top, p_bottom, y: float) -> float:
    t = (y - p_top[1]) / (p_bottom[1] - p_top[1])
    return float(p_top[0] + t * (p_bottom[0] - p_top[0]))


class Roi:
    def __init__(self, cfg: RoiConfig, frame_width: int, frame_height: int,
                 src: np.ndarray | None = None):
        self.cfg = cfg
        w, h = frame_width, frame_height
        self.frame_size = (w, h)
        self.bird_size = (cfg.bird_width, cfg.bird_height)
        # Corners in the camera frame: top-left, top-right, bottom-right, bottom-left.
        if src is None:
            src = np.float32([
                [cfg.top_left_x * w, cfg.top_y * h],
                [cfg.top_right_x * w, cfg.top_y * h],
                [cfg.bottom_right_x * w, cfg.bottom_y * h],
                [cfg.bottom_left_x * w, cfg.bottom_y * h],
            ])
        self.src = np.float32(src)
        bw, bh = self.bird_size
        self.dst = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
        self.to_bird = cv2.getPerspectiveTransform(self.src, self.dst)
        self.to_frame = cv2.getPerspectiveTransform(self.dst, self.src)
        self.top_row = int(round(float(self.src[0, 1])))
        self.bottom_row = min(int(round(float(self.src[2, 1]))), h) - 1

    @classmethod
    def for_crop(cls, cfg: RoiConfig, frame_width: int, full_height: int, y0: int, end: int) -> "Roi":
        """Trapezoid for the crop frame[y0:] of a full frame of full_height rows.

        The side lines are the configured ones (full-frame coordinates, they
        point at the vanishing point of a straight road). The top edge is at
        the road end, but never above crop_trap_top_min x full_height: the
        side lines meet at the vanishing point (about y=0.514 with the default
        trapezoid), so a road end above it can not be a trapezoid, and pulling
        the top closer than 0.58 to it made detection worse on the course
        videos. The bottom edge stays at bottom_y. Corners are then expressed
        in crop coordinates (y - y0). With y0 = 0 and the road end above the
        old top this is exactly the v0.2 trapezoid."""
        w, H = frame_width, full_height
        tl = (cfg.top_left_x * w, cfg.top_y * H)
        tr = (cfg.top_right_x * w, cfg.top_y * H)
        bl = (cfg.bottom_left_x * w, cfg.bottom_y * H)
        br = (cfg.bottom_right_x * w, cfg.bottom_y * H)
        # vanishing point row of the two side lines
        dl = (bl[0] - tl[0]) / (bl[1] - tl[1])
        dr = (br[0] - tr[0]) / (br[1] - tr[1])
        vp_y = tl[1] + (tr[0] - tl[0]) / (dl - dr) if dl != dr else -1e9
        top = max(float(end), cfg.crop_trap_top_min * H, vp_y + 4.0)
        top = min(top, bl[1] - 2.0)
        src = np.float32([
            [_x_at(tl, bl, top), top - y0],
            [_x_at(tr, br, top), top - y0],
            [br[0], bl[1] - y0],
            [bl[0], bl[1] - y0],
        ])
        return cls(cfg, w, H - y0, src)

    # ---------------- horizon ----------------
    def row_span(self, y: float) -> tuple[int, int]:
        """x range of the trapezoid at frame row y (clipped to the frame)."""
        (tlx, ty), (trx, _), (brx, by), (blx, _) = self.src
        t = 0.0 if by == ty else (y - ty) / (by - ty)
        xl = tlx + t * (blx - tlx)
        xr = trx + t * (brx - trx)
        w = self.frame_size[0]
        return max(0, int(xl)), min(w, int(xr) + 1)

    def find_horizon(self, frame: np.ndarray) -> int:
        """Frame row where the road ends (scan up from the bottom of the ROI).
        Returns the top row of the ROI if the road reaches it."""
        if not self.cfg.horizon_auto:
            return self.top_row
        road = road_like(frame)
        run = 0
        for y in range(self.bottom_row, self.top_row - 1, -1):
            xl, xr = self.row_span(y)
            frac = float(road[y, xl:xr].mean()) if xr > xl else 0.0
            if frac < self.cfg.horizon_road_frac:
                run += 1
                if run >= self.cfg.horizon_run_rows:
                    return min(self.bottom_row, y + run - 1 - self.cfg.horizon_margin_px)
            else:
                run = 0
        return self.top_row

    def visible_top_bird(self, horizon_row: int) -> int:
        """Bird's-eye row that matches the frame row of the horizon."""
        if horizon_row <= self.top_row:
            return 0
        xl, xr = self.row_span(horizon_row)
        p = cv2.perspectiveTransform(np.float32([[[(xl + xr) / 2.0, horizon_row]]]), self.to_bird)[0, 0]
        return int(np.clip(round(p[1]), 0, self.bird_size[1] - 1))

    # ---------------- warp ----------------
    def warp(self, frame: np.ndarray, horizon_row: int | None = None) -> np.ndarray:
        """Camera frame -> bird's-eye image of the trapezoid only. Rows above
        horizon_row (if given) are blanked first."""
        if horizon_row is not None and horizon_row > self.top_row:
            frame = frame.copy()
            frame[:horizon_row] = 0
        return cv2.warpPerspective(frame, self.to_bird, self.bird_size, flags=cv2.INTER_LINEAR)

    def bird_to_frame(self, points: np.ndarray) -> np.ndarray:
        """Convert Nx2 bird's-eye points to camera-frame points."""
        if len(points) == 0:
            return np.zeros((0, 2), np.float32)
        pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.to_frame).reshape(-1, 2)

    def outline(self) -> np.ndarray:
        """Trapezoid corners in the camera frame (int, for drawing)."""
        return self.src.astype(np.int32)
