"""v0.3 road crop: the frame is cut to the road (no black fill, no pixel mask)."""

import cv2
import numpy as np
import pytest

from mobilcar import pipeline
from mobilcar.config import load_config
from mobilcar.pipeline import Cropped, FrameReader, LanePipeline
from mobilcar.recorder import Recorder
from mobilcar.roi import Roi, RoadCropper, crop_to_road, find_road_end, road_like
from synthetic import make_frame

DARK = (20, 20, 20)   # dark clothes / bag / chair: road_like() says "road"


@pytest.fixture
def cfg():
    return load_config()


def test_road_end_on_synthetic_frame(cfg):
    frame = make_frame(cfg)
    end = find_road_end(frame, cfg.roi)
    top = int(round(cfg.roi.top_y * frame.shape[0]))      # the synthetic road starts here
    assert abs(end - top) <= 2 and end > 20
    crop, y0 = crop_to_road(frame, end, cfg.roi.crop_margin_px)
    assert y0 == end - cfg.roi.crop_margin_px
    assert crop.shape[0] < 360 and crop.shape[1] == 640
    assert np.array_equal(crop, frame[y0:])                # a real cut, nothing blanked


def test_dark_person_above_the_road_is_cut(cfg):
    frame = make_frame(cfg)
    top = int(round(cfg.roi.top_y * 360))
    # a dark "person" standing just above the road end, 1 row of wall in between
    cv2.rectangle(frame, (290, 40), (350, top - 2), DARK, -1)
    road = road_like(frame).astype(np.uint8)
    closed = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(closed, connectivity=8)
    assert lab[50, 320] == lab[355, 250] != 0              # a 3 px close would connect them
    end = find_road_end(frame, cfg.roi)
    assert abs(end - top) <= 2                             # close=1: the road ends at the road
    crop, y0 = crop_to_road(frame, end, cfg.roi.crop_margin_px)
    # only the margin rows above the road end are kept, not the 160-row person
    assert y0 >= top - cfg.roi.crop_margin_px - 2 and crop.shape[0] < 360 - 150


def test_fallback_never_returns_top_when_road_leaks_to_the_top(cfg):
    frame = make_frame(cfg)
    top = int(round(cfg.roi.top_y * 360))
    # dark column (door / panel) from y=0 to the bottom, joined to the road at the bottom
    frame[:, 0:60] = DARK
    end = find_road_end(frame, cfg.roi)                   # wideband: 60 px is not a road row
    assert abs(end - top) <= 3
    # a very wide dark column: the wideband also reaches the top -> hold the previous end
    frame[:, 0:200] = DARK
    assert find_road_end(frame, cfg.roi, prev_end=205) == 205
    assert find_road_end(frame, cfg.roi) > 20             # no history: the trapezoid top, never 0


def test_fallback_frames_keep_the_end_the_crop_used(cfg):
    """Fallback frames (road region reaches y=0) hold the end the crop USED,
    not a low single-frame value: no walk down after one bad frame."""
    frame = make_frame(cfg)
    leak = frame.copy()
    leak[:, 0:200] = DARK                                  # region reaches the top -> fallback
    assert find_road_end(leak, cfg.roi, prev_end=250, hold_end=180) == 180
    assert find_road_end(leak, cfg.roi, prev_end=250) == 250   # no hold given: prev_end
    top = int(round(cfg.roi.top_y * 360))
    cropper = RoadCropper(cfg.roi)
    cropper.crop(frame)
    cropper.prev_end = top + 60                            # one low value (e.g. a bad trim)
    ends = [cropper.crop(leak)[2] for _ in range(cfg.roi.crop_keep_frames + 3)]
    assert all(abs(e - top) <= 2 for e in ends)


def test_hold_trusts_the_road_component_moving_up(cfg):
    frame = make_frame(cfg)
    top = int(round(cfg.roi.top_y * 360))
    # previous end was lower (camera bounced): a clean road component moves the line up at once
    assert find_road_end(frame, cfg.roi, prev_end=top + 80) == top
    cropper = RoadCropper(cfg.roi)
    ends = [cropper.crop(frame)[2] for _ in range(3)]
    assert ends == [top, top, top]


def _split_by_white_band(cfg, y0=300, y1=308):
    """The road cut in two by a white band across the whole width (start line / curb)."""
    frame = make_frame(cfg)
    frame[y0:y1, :] = (235, 235, 235)
    return frame


def test_white_band_across_the_road_is_bridged(cfg):
    frame = _split_by_white_band(cfg)
    top = int(round(cfg.roi.top_y * 360))
    road = road_like(frame).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
    assert st[lab[355, 250], cv2.CC_STAT_TOP] >= 300   # the bottom component alone ends at the band
    assert abs(find_road_end(frame, cfg.roi) - top) <= 2  # the road above the band is kept


def test_no_walk_down_over_the_visible_road(cfg):
    """v0.3 bug: consecutive frames whose bottom component was cut short walked
    the end down 30 px per frame until the crop was 18 rows tall."""
    top = int(round(cfg.roi.top_y * 360))
    cropper = RoadCropper(cfg.roi)
    frames = [make_frame(cfg)] * 3
    frames += [_split_by_white_band(cfg, y, y + 8) for y in (330, 315, 300, 285, 270, 255, 240, 230)]
    ends = [cropper.crop(f)[2] for f in frames]
    assert max(ends) <= top + 2, ends                     # the whole road stays in every crop
    # a gap that is NOT paint (light floor across the road) is not bridged, but
    # the crop keeps the road seen in crop_keep_seen of the last crop_keep_frames
    gap = make_frame(cfg)
    gap[290:320, :] = (150, 160, 170)
    n = cfg.roi.crop_keep_frames - cfg.roi.crop_keep_seen
    ends = [cropper.crop(gap)[2] for _ in range(n)]
    assert max(ends) <= top + 2, ends


def test_one_frame_leak_is_not_kept(cfg):
    """A bag joined to the road in ONE frame must not put the room into the
    next crop_keep_frames crops."""
    top = int(round(cfg.roi.top_y * 360))
    leak = make_frame(cfg)
    leak[60:top + 1, 250:380] = DARK                       # dark bag standing on the road
    assert find_road_end(leak, cfg.roi) < top - 100        # alone, it looks like road
    cropper = RoadCropper(cfg.roi)
    ends = [cropper.crop(f)[2] for f in [make_frame(cfg)] * 3 + [leak] + [make_frame(cfg)] * 5]
    assert all(abs(e - top) <= 2 for e in ends), ends


def test_short_strip_when_only_near_road_is_seen(cfg):
    """Camera tilted up: only a near strip of road, the rest is room -> short crop."""
    frame = np.full((360, 640, 3), (170, 185, 195), np.uint8)   # beige room
    frame[290:] = (60, 45, 40)                                    # near road strip
    cropper = RoadCropper(cfg.roi)
    for _ in range(cfg.roi.crop_keep_frames + 1):
        crop, y0, end = cropper.crop(frame)
    assert end == 290 and crop.shape[0] == 360 - 290 + cfg.roi.crop_margin_px


def test_trapezoid_rebuilt_on_crop(cfg):
    end, y0 = 230, 218
    roi = Roi.for_crop(cfg.roi, 640, 360, y0, end)
    full = Roi(cfg.roi, 640, 360)
    assert roi.frame_size == (640, 360 - y0)
    assert roi.top_row == end - y0 and roi.bottom_row == 360 - y0 - 1
    # same side lines as the configured trapezoid (full-frame coordinates)
    xl, xr = full.row_span(end)
    assert abs(roi.src[0, 0] - xl) <= 1 and abs(roi.src[1, 0] - xr) <= 1
    assert np.allclose(roi.src[2:], full.src[2:] - [0, y0])
    # road end above the configured top: the top stays at top_y (vanishing point)
    roi2 = Roi.for_crop(cfg.roi, 640, 360, 168, 180)
    assert np.allclose(roi2.src + [0, 168], full.src, atol=0.5)


def test_crop_disabled_keeps_full_frame(cfg):
    cfg.roi.crop_enabled = False
    pipe = LanePipeline(cfg)
    res = pipe.step(make_frame(cfg), 0.0)
    assert res.y0 == 0 and res.frame.shape == (360, 640, 3) and res.overlay.shape == (360, 640, 3)


def test_pipeline_works_on_the_crop(cfg):
    pipe = LanePipeline(cfg)
    res = pipe.step(make_frame(cfg, shift=20.0), 0.0)
    assert res.overlay.shape == res.frame.shape and res.frame.shape[0] < 360
    assert res.detection.found
    again = pipe.redraw(make_frame(cfg, shift=20.0))
    assert again.shape == res.overlay.shape


def _gradient(h, w=640):
    """Rows go from bright (top) to darker (bottom): a black pad would be easy to see."""
    col = np.linspace(220, 60, h).astype(np.uint8)
    img = np.repeat(col[:, None], w, axis=1)
    return cv2.merge([img, img, img])


def test_recorder_scales_crops_to_one_size(tmp_path):
    rec = Recorder(tmp_path, 20.0)
    heights = [160, 200, 180, 160]
    for h in heights:
        rec.write_original(_gradient(h))
        rec.write_overlay(_gradient(h))
    rec.close()
    assert rec.sizes == {"original.mp4": (640, 200), "overlay.mp4": (640, 200)}
    assert rec.crop_heights == heights
    assert not list(tmp_path.glob(".*.raw"))              # spool files removed
    for name in ("original.mp4", "overlay.mp4"):
        cap = cv2.VideoCapture(str(tmp_path / name))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        assert len(frames) == len(heights)
        assert {f.shape for f in frames} == {(200, 640, 3)}
        short = frames[0]                                  # the 160-row crop, scaled to 200
        assert short[0:3].mean() > 180                     # top rows are the bright image, not a black pad
        assert short[-3:].mean() < 100


def test_live_reader_saves_cropped_original(cfg, tmp_path, monkeypatch):
    cfg.video.reconnect_delay_s = 0.0
    frames = [cv2.resize(make_frame(cfg, shift=float(i)), (1280, 720)) for i in range(5)]
    rec = Recorder(tmp_path, 25.0)
    pipe = LanePipeline(cfg)
    holder = {}

    class FakeCap:
        def __init__(self, url):
            self.i = 0

        def set(self, *a):
            pass

        def isOpened(self):
            return True

        def read(self):
            if self.i < len(frames):
                self.i += 1
                return True, frames[self.i - 1]
            holder["reader"].running = False
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", FakeCap)
    reader = FrameReader("rtsp://fake", cfg, rec, pipe)
    holder["reader"] = reader
    reader.run()                                           # synchronous: reads all 5 frames
    latest, pending = reader.take()
    assert len(pending) == 5 and isinstance(latest[2], Cropped)
    assert latest[2].frame.shape[0] < 360
    res = pipe.step(latest[2], latest[1])
    rec.write_overlay(res.overlay)
    rec.close()
    assert rec.sizes["original.mp4"][0] == 640 and rec.sizes["original.mp4"][1] < 360
    assert len(rec.crop_heights) == 5 and max(rec.crop_heights) < 360
    cap = cv2.VideoCapture(str(tmp_path / "original.mp4"))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 5
