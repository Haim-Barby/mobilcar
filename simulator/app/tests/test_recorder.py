"""RaceRecorder + overlay + run_video: To Do #9 CSV contract and frame sync."""
import csv
import json

import cv2
import numpy as np
import pytest

from app.telemetry.overlay import draw_overlay
from app.telemetry.recorder import TELEMETRY_HEADER, RaceRecorder
from app.tests.synthetic_road import road_frame
from app.vision.lane_detector import DetectorConfig

SIZE = (160, 90)


def frames(n):
    for i in range(n):
        yield np.full((SIZE[1], SIZE[0], 3), (i * 20) % 255, np.uint8)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def record(tmp_path, n=5, times=None, **kw):
    times = times or [10.0 + 0.04 * i for i in range(n)]
    with RaceRecorder(tmp_path, 25.0, SIZE, **kw) as rec:
        for i, f in enumerate(frames(n)):
            rec.write(i, times[i], 50 + i * 30, 40 - i * 20, original=f, overlay=f, debug={"ms_total": 5.0, "tier": 0})
        return rec.close({"mode": "test"})


def test_telemetry_contract(tmp_path):
    record(tmp_path, n=5, times=[3.0, 3.04, 3.10, 3.12, 3.20])  # variable frame rate
    rows = read_csv(tmp_path / "telemetry.csv")
    assert rows[0] == TELEMETRY_HEADER == ["time", "frame", "wheel", "speed"]
    body = rows[1:]
    assert len(body) == 5
    assert [int(r[1]) for r in body] == list(range(5))
    t = [float(r[0]) for r in body]
    assert t == pytest.approx([0.0, 0.04, 0.10, 0.12, 0.20])     # real per-frame times, from 0
    for _, _, w, s in body:
        assert 0.0 <= float(w) <= 100.0
        assert 0.0 <= float(s) <= 100.0                          # forward only (clipped)


def test_videos_have_one_frame_per_row(tmp_path):
    summary = record(tmp_path, n=7)
    for name in ("original.mp4", "overlay.mp4"):
        cap = cv2.VideoCapture(str(tmp_path / name))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 7, name
        cap.release()
    assert summary["frames"] == 7 == len(read_csv(tmp_path / "telemetry.csv")) - 1
    assert len(read_csv(tmp_path / "debug.csv")) == 8
    assert json.loads((tmp_path / "summary.json").read_text())["mode"] == "test"


def test_original_copied_from_source(tmp_path):
    src = tmp_path / "src.mp4"
    src.write_bytes(b"not really a video")
    out = tmp_path / "race"
    with RaceRecorder(out, 25.0, SIZE, original_src=src) as rec:
        rec.write(0, 0.0, 50, 30, overlay=next(frames(1)))
    assert (out / "original.mp4").read_bytes() == src.read_bytes()


def test_frames_must_be_in_order(tmp_path):
    with RaceRecorder(tmp_path, 25.0, SIZE) as rec:
        with pytest.raises(ValueError):
            rec.write(1, 0.0, 50, 30, original=next(frames(1)), overlay=next(frames(1)))


def test_overlay_draws_yellow_centre_line():
    from app.vision.lane_detector import LaneDetector
    cfg = DetectorConfig.from_yaml()
    img, _ = road_frame(cfg)
    st = LaneDetector(cfg).detect(img, 0.0).state
    assert st is not None
    out = draw_overlay(img, st, 62.0, 40.0, (cfg.proc_w, cfg.proc_h), cfg.scan_top * cfg.proc_h)
    yellow = (out[..., 2] > 200) & (out[..., 1] > 200) & (out[..., 0] < 60)
    assert yellow[int(cfg.proc_h * 0.7):].sum() > 50          # the line, below the HUD
    assert out.shape == img.shape and not np.shares_memory(out, img)


def test_run_video_end_to_end(tmp_path):
    from app.run_video import run
    cfg = DetectorConfig.from_yaml()
    src = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (cfg.proc_w, cfg.proc_h))
    for i in range(12):
        w.write(road_frame(cfg, centre_shift=0.03 * i)[0])
    w.release()
    s = run(src, tmp_path / "race")
    rows = read_csv(tmp_path / "race" / "telemetry.csv")
    assert rows[0] == TELEMETRY_HEADER and len(rows) == 13 == s["frames"] + 1
    assert [int(r[1]) for r in rows[1:]] == list(range(12))
    assert all(float(r[2]) != 50.0 or float(r[3]) > 0 for r in rows[1:])  # it drives
