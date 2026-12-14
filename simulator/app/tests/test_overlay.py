"""Demo overlay (S8c): the info panel and detector points draw without changing the default overlay."""
import numpy as np

from app.telemetry.overlay import draw_overlay
from app.tests.synthetic_road import road_frame
from app.vision.bev import Sanity
from app.vision.lane_detector import LaneDetector


def test_demo_overlay_adds_panel_and_points_only_when_asked():
    det = LaneDetector()
    img, _ = road_frame(det.cfg, size=(1280, 720))
    d = det.detect(img)
    size, y_top = (det.cfg.proc_w, det.cfg.proc_h), det.cfg.scan_top * det.cfg.proc_h
    plain = draw_overlay(img, d.state, 50.0, 40.0, size, y_top)
    again = draw_overlay(img, d.state, 50.0, 40.0, size, y_top, info=None)
    assert np.array_equal(plain, again)
    info = {"det": d, "active": "pp", "trust": 0.8, "sanity": Sanity(ok=False, angle=0.2, width_change=0.1),
            "lines": ["true CTE +1.0 cm", "exits 0   laps 1"]}
    rich = draw_overlay(img, d.state, 50.0, 40.0, size, y_top, info=info)
    assert rich.shape == plain.shape
    diff = np.any(rich != plain, axis=2)
    assert diff[:200, -400:].sum() > 500          # top-right panel
    assert diff[400:, :].sum() > 50               # detector points on the road
    untestable = draw_overlay(img, None, 50.0, 40.0, size, y_top, info={"sanity": Sanity(ok=None), "active": "pd"})
    assert untestable.shape == plain.shape


def test_hud_shows_wheel_and_speed_values():
    """REQ-31 / REQ-32: the wheel and speed values are drawn on their own HUD lines."""
    img = np.full((720, 1280, 3), 90, np.uint8)
    size, y_top = (640, 360), 160.0
    base = draw_overlay(img, None, 50.0, 40.0, size, y_top)
    wheel_rows, speed_rows = slice(12, 47), slice(50, 80)
    w = np.any(draw_overlay(img, None, 73.0, 40.0, size, y_top) != base, axis=2)
    s = np.any(draw_overlay(img, None, 50.0, 88.0, size, y_top) != base, axis=2)
    assert w[wheel_rows, :340].sum() > 20 and s[speed_rows, :340].sum() > 20
    assert w[speed_rows, :340].sum() == 0 and s[wheel_rows, :340].sum() == 0
