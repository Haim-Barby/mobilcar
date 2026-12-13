"""v0.4 fixed crop: every frame is cut at one row, crop_margin_px above the
trapezoid top (no black fill, no pixel mask, the same size for every frame)."""

import time

import cv2
import numpy as np
import pytest

from mobilcar import pipeline
from mobilcar.config import load_config
from mobilcar.pipeline import Cropped, FrameReader, LanePipeline
from mobilcar.recorder import Recorder
from mobilcar.roi import Roi, crop_row
from synthetic import make_frame


@pytest.fixture
def cfg():
    return load_config()


def test_crop_row_is_margin_above_trapezoid_top(cfg):
    top = int(round(cfg.roi.top_y * 360))
    y0 = crop_row(cfg.roi, 360)
    assert top - cfg.roi.crop_margin_px - 1 <= y0 <= top - cfg.roi.crop_margin_px
    assert (360 - y0) % 2 == 0                             # even height for the mp4 encoder
    cfg.roi.crop_enabled = False
    assert crop_row(cfg.roi, 360) == 0


def test_crop_is_a_plain_cut_with_constant_size(cfg):
    pipe = LanePipeline(cfg)
    y0 = crop_row(cfg.roi, 360)
    shapes = set()
    for shift in (-30.0, 0.0, 25.0):
        frame = make_frame(cfg, shift=shift)
        c = pipe.crop(frame)
        assert c.y0 == y0
        assert np.array_equal(c.frame, frame[y0:])         # a real cut, nothing blanked
        shapes.add(c.frame.shape)
    big = cv2.resize(make_frame(cfg), (1280, 720))         # any input size -> same crop size
    shapes.add(pipe.crop(big).frame.shape)
    assert shapes == {(360 - y0, 640, 3)}


def test_trapezoid_is_the_full_frame_one_moved_up(cfg):
    y0 = crop_row(cfg.roi, 360)
    full = Roi(cfg.roi, 640, 360)
    roi = Roi.cropped(cfg.roi, 640, 360)
    assert roi.frame_size == (640, 360 - y0)
    assert np.allclose(roi.src, full.src - [0, y0])
    assert roi.top_row == int(round(cfg.roi.top_y * 360)) - y0 and roi.bottom_row == 360 - y0 - 1


def test_crop_loses_nothing_for_detection(cfg):
    """Nothing above the trapezoid top reaches the detector, so the crop and
    the full frame give the same lane and the same command."""
    frames = [make_frame(cfg, shift=s, curve=c) for s, c in ((0, 0), (15, 60), (-20, -80))]
    full_cfg = load_config()
    full_cfg.roi.crop_enabled = False
    a, b = LanePipeline(cfg), LanePipeline(full_cfg)
    for i, f in enumerate(frames):
        ra, rb = a.step(f, i / 25), b.step(f, i / 25)
        assert ra.detection.source == rb.detection.source
        assert np.allclose(ra.detection.poly, rb.detection.poly, atol=1e-3)
        assert ra.command.wheel == pytest.approx(rb.command.wheel, abs=1e-3)
        assert ra.command.speed == pytest.approx(rb.command.speed, abs=1e-3)


def test_crop_costs_almost_nothing(cfg):
    pipe = LanePipeline(cfg)
    frame = make_frame(cfg)
    t = time.perf_counter()
    for _ in range(200):
        pipe.crop(frame)
    assert (time.perf_counter() - t) / 200 < 0.001       # < 1 ms per frame (a slice)


def test_crop_disabled_keeps_full_frame(cfg):
    cfg.roi.crop_enabled = False
    pipe = LanePipeline(cfg)
    res = pipe.step(make_frame(cfg), 0.0)
    assert res.y0 == 0 and res.frame.shape == (360, 640, 3) and res.overlay.shape == (360, 640, 3)


def test_pipeline_works_on_the_crop(cfg):
    pipe = LanePipeline(cfg)
    res = pipe.step(make_frame(cfg, shift=20.0), 0.0)
    assert res.overlay.shape == res.frame.shape and res.frame.shape[0] == 360 - crop_row(cfg.roi, 360)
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
    assert latest[2].frame.shape[0] == 360 - crop_row(cfg.roi, 360)
    res = pipe.step(latest[2], latest[1])
    rec.write_overlay(res.overlay)
    rec.close()
    h = 360 - crop_row(cfg.roi, 360)
    assert rec.sizes["original.mp4"] == (640, h)
    assert rec.crop_heights == [h] * 5
    cap = cv2.VideoCapture(str(tmp_path / "original.mp4"))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 5


def test_recorder_encodes_while_recording_and_closes_instantly(tmp_path):
    """v0.7: same size and fps -> the mp4 written during the run is just finalized."""
    rec = Recorder(tmp_path, 25.0)
    for _ in range(6):
        rec.write_original(_gradient(164))
    assert (tmp_path / ".original.part.mp4").exists()     # encoding already started
    rec.close()
    assert rec.sizes["original.mp4"] == (640, 164)
    assert not list(tmp_path.glob(".*"))                   # no raw / part file left
    cap = cv2.VideoCapture(str(tmp_path / "original.mp4"))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 6
