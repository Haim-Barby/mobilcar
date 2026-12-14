"""v3.0 ASG4 engine adapter: config loading, the outside-line shift, the straight-speed mode, demo configs."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mobilcar.asg_engine import AsgPipeline, OutsideLine, StraightSpeed, make_pipeline  # noqa: E402
from mobilcar.config import AsgConfig, Config, load_config  # noqa: E402
from mobilcar.udp_video import use_vendor  # noqa: E402

use_vendor()
pytest.importorskip("yaml")

DEMOS = ("real_car_v3_lap", "archive/real_car_v3_regular", "archive/real_car_v3_fast")   # v3.0 (2 archived)


def _state(center_poly, lane_width=60.0, conf=0.9, curv=(0.0, 0.0, 0.0), lat=0.0):
    from app.vision.lane_state import LaneState
    return LaneState(t=0.0, center_poly=np.asarray(center_poly, float), left_poly=None, right_poly=None,
                     lane_width=lane_width, lateral_err=lat, heading_err=0.0,
                     curvature_ahead=np.asarray(curv, float), visible=(True, True, True),
                     fallback_tier=0, confidence=conf)


def _board_frame(offset_px: float = 0.0) -> np.ndarray:
    """A synthetic white board with a dashed centre line and two edge lines, seen from the car."""
    img = np.full((360, 640, 3), 225, np.uint8)
    img[:185] = (90, 110, 130)                               # floor / wall above the board
    vp = (320, 179)
    for x_bottom, dashed in ((-180, False), (320 + offset_px, True), (820, False)):
        p0 = np.array([x_bottom, 360.0])
        p1 = np.array([vp[0] + (x_bottom - vp[0]) * 0.08, 190.0])
        if not dashed:
            cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (20, 20, 20), 6)
        else:
            for k in range(0, 10, 2):
                a, b = p0 + (p1 - p0) * k / 10, p0 + (p1 - p0) * (k + 1) / 10
                cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (20, 20, 20), 5)
    return img


@pytest.mark.parametrize("name", DEMOS)
def test_demo_configs_load_and_build(name):
    cfg = load_config(ROOT / "config" / f"{name}.json")
    assert cfg.asg.enabled and cfg.car.command_map == "asg4" and cfg.stream.source == "udp"
    pipe = make_pipeline(cfg)
    assert isinstance(pipe, AsgPipeline)
    c = pipe.inner.controller.cfg
    assert c.k_inside == 6.0 and c.inside_max_share == 0.0 and c.inside_cap == 0.0   # keep lane centre
    assert c.v_min == 20.0 and c.lat_comp == 1.0
    assert pipe.latency_s() == pytest.approx(0.18)


def test_demo_speed_profiles_order():
    s = [load_config(ROOT / "config" / f"{n}.json").asg.straight_speed for n in DEMOS]
    assert s[0] == 0.0 and 0.0 < s[1] < s[2]


def test_asg_needs_asg_command_map():
    cfg = Config()
    cfg.asg.enabled = True
    with pytest.raises(ValueError):
        make_pipeline(cfg)


def test_pipeline_steps_on_a_board_frame_and_draws():
    cfg = Config()
    cfg.asg.enabled = True
    cfg.car.command_map = "asg4"
    pipe = make_pipeline(cfg)
    res = None
    for k in range(10):
        res = pipe.step(_board_frame(), 0.04 * k)
    assert 0.0 <= res.command.wheel <= 100.0 and res.command.speed >= 0.0
    assert res.overlay.shape == (360, 640, 3)
    assert pipe.redraw(pipe.crop(_board_frame()), None).shape == (360, 640, 3)
    assert pipe.render_result(res).shape == (360, 640, 3)


def test_set_latency_changes_the_delay_model():
    cfg = Config()
    cfg.asg.enabled = True
    cfg.car.command_map = "asg4"
    pipe = make_pipeline(cfg)
    pipe.set_latency(0.35)
    assert pipe.latency_s() == pytest.approx(0.35)


def test_outside_line_shift_is_linear_in_lane_widths():
    cfg = AsgConfig(outside_max=0.5, outside_max_right=0.0, outside_ef_lo=0.5, outside_ef_hi=1.0, outside_rate=100.0)
    near, far, vp, cam = 335.0, 245.0, 179.3, 320.0
    o = OutsideLine(cfg, near, far, vp, cam)
    w = 60.0
    w_far = w * (far - vp) / (near - vp)
    # centre line through (cam_x at near) bending left: 2 lane widths left at the far row -> a left bend
    x_far = cam - 2.0 * w_far
    slope = (x_far - cam) / (far - near)
    s = _state([0.0, slope, cam - slope * near], lane_width=w)
    o.apply(s, 0.0)
    s2 = o.apply(s, 0.1)
    assert o.o == pytest.approx(0.5)                         # left bend -> shift right by outside_max
    for y in (near, far, 300.0):
        wy = w * (y - vp) / (near - vp)
        assert s2.center_x(y) - s.center_x(y) == pytest.approx(0.5 * wy)
    # a right bend: outside_max_right 0 -> no shift
    o.reset()
    x_far_r = cam + 2.0 * w_far
    slope_r = (x_far_r - cam) / (far - near)
    sr = _state([0.0, slope_r, cam - slope_r * near], lane_width=w)
    o.apply(sr, 0.0)
    assert o.apply(sr, 0.1) is sr and o.o == 0.0


def test_outside_line_off_by_default():
    o = OutsideLine(AsgConfig(), 335.0, 245.0, 179.3, 320.0)
    s = _state([0.0, -3.0, 1300.0])
    assert o.apply(s, 0.0) is s


def test_straight_speed_waits_ramps_and_brakes():
    cfg = AsgConfig(straight_speed=55.0, straight_confirm_s=0.2, straight_ramp_per_s=100.0, brake_s=0.15,
                    brake_drop=10.0)
    near, far, vp, cam = 335.0, 245.0, 179.3, 320.0
    st = StraightSpeed(cfg, (far - vp) / (near - vp), far, cam)
    straight = _state([0.0, 0.0, cam])
    out = [st.apply(straight, 0.04 * k, 22.0, 0.5) for k in range(30)]
    assert out[0] == 22.0 and out[3] == 22.0                 # not before straight_confirm_s
    assert max(out) == 55.0 and out[-1] == 55.0              # ramped up to the straight speed
    w = 60.0
    w_far = w * (far - vp) / (near - vp)
    slope = (cam - 2.0 * w_far - cam) / (far - near)
    bend = _state([0.0, slope, cam - slope * near])
    t = 0.04 * 30
    assert st.apply(bend, t, 22.0, 0.5) == 0.0               # bend: brake first ...
    assert st.apply(bend, t + 0.1, 22.0, 0.5) == 0.0
    assert st.apply(bend, t + 0.2, 22.0, 0.5) == 22.0        # ... then the PD's bend speed
    assert st.apply(_state([0.0, 0.0, cam], conf=0.2), t + 0.3, 22.0, 0.5) == 22.0   # untrusted: no straight


def test_straight_speed_off_passes_through():
    st = StraightSpeed(AsgConfig(), 0.4, 245.0, 320.0)
    assert st.apply(_state([0.0, 0.0, 320.0]), 1.0, 17.0, 0.5) == 17.0


def test_old_demo_configs_still_load_with_our_engine():
    for name in ("real_car_slow", "archive/real_car_ff", "default"):
        cfg = load_config(ROOT / "config" / f"{name}.json")
        assert not cfg.asg.enabled and cfg.car.command_map == "linear" and cfg.stream.source == "rtsp"


# Root launchers: file -> (config or None, drives the real car)
LAUNCHERS = {
    "demo_run/simulator/demo1_sim_warren.command": (None, False),
    "demo_run/simulator/demo2_sim_mini_monaco.command": ("sim_mini_monaco", False),
    "demo_run/simulator/demo3_sim_universal.command": ("universal", False),
    "demo_run/pink_board/demo1_basic_version.command": ("universal_pink", True),   # base version (21:32)
    "demo_run/pink_board/demo9_anchor.command": ("universal_pink_anchor", True),   # demo 8 + anchored curve side + clamp
    "demo_run/pink_board/demo30_detection.command": ("universal_pink_anchor", True),
    "demo_run/white_board/demo1_universal_white.command": ("universal", True),
    "demo_run/white_board/demo2_universal_watch.command": ("universal", False),   # watch only
    "demo_run/white_board/demo3_unique_u_demo13.command": ("real_car_v8_uturnin", True),
    "demo_run/white_board/demo4_unique_u_demo17.command": ("real_car_v12_mirror", True),
    "demo_run/black_white_board/demo1_universal_black_white.command": ("universal_black_white", True),
    "demo_run/black_yellow_board/demo1_universal_black_yellow.command": ("universal_black_yellow", True),
}
ARCHIVED = ("demo3_sim_generated_track", "demo5_real_car_regular", "demo6_real_car_fast", "demo7_real_car_watch",
            "demo8_real_car_turnfix", "demo10_real_car_regular", "demo11_real_car_fast", "demo12_real_car_curve",
            "old_demo9_real_car_ff", "old_demo10_real_car_metric") + tuple(
    f"old1213_{n}" for n in ("demo4_real_car_slow", "demo5_real_car_v3_base", "demo6_real_car_leftcap16",
                             "demo7_real_car_leftcap18", "demo8_real_car_fast_straights", "demo9_real_car_curve_ramp",
                             "demo10_real_car_watch", "demo11_real_car_rightcap", "demo12_real_car_uentry",
                             "demo13_real_car_uturnin", "demo14_real_car_uinside", "demo15_real_car_xguard",
                             "demo16_real_car_wide", "demo17_real_car_mirror", "demo18_real_car_lap_map",
                             "demo20_real_car_norecord", "demo21_real_car_map_speed")) + tuple(
    f"old1213pm_{n}" for n in ("pink_board_demo2_pink_fliplock", "pink_board_demo3_pink_holdside",
                               "pink_board_demo4_pink_map", "pink_board_demo5_pink_topview",
                               "pink_board_demo6_pink_paper140", "pink_board_demo7_pink_bend_veto")) + tuple(
    f"old1214_pink_board_{n}" for n in ("demo1.1_live_map", "demo2_curve_side", "demo3_motion_map",
                                        "demo4_curve_guard", "demo5_left_budget", "demo6_turn_budget",
                                        "demo7_steady", "demo8_blip", "demo11_anchor_smooth",
                                        "demo20_optimal_lap", "demo21_pink_1215_exact", "demo31_detection_slow",
                                        "demo50_split_detection", "demo51_pre_jump", "demo100_final",
                                        "demo200_robust"))


def test_root_has_the_expected_launchers():
    assert not list(ROOT.glob("demo*.command"))          # 2026-12-13: all demos live in demo_run/<board>/
    assert sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("demo_run/*/demo*.command")) == sorted(LAUNCHERS)


@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_launcher_config_drive_flag_and_executable(name):
    import os
    path = ROOT / name
    text = path.read_text()
    cfg, drives = LAUNCHERS[name]
    assert os.access(path, os.X_OK) and text.startswith("#!/bin/bash\n# Demo ")
    assert 'cd "$(dirname "$0")/../.." || exit 1' in text  # runs from the project folder
    assert ("--drive" in text) == drives
    if cfg is not None:
        assert f"config/{cfg}.json" in text and (ROOT / "config" / f"{cfg}.json").exists()


def test_demo_1_1_adds_only_display_mapping_to_base_command():
    def commands(path):
        return [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    base = commands(ROOT / "demo_run/pink_board/demo1_basic_version.command")
    mapped = commands(ROOT / "archive/demos/old1214_pink_board_demo1.1_live_map.command")
    assert "--map-drive" not in base[1]
    assert mapped[1:] == [base[1] + " --map-drive 19 --board-cm 70 100", *base[2:]]


def test_demo_8_is_demo_7_with_blip_config_and_room_map():
    arch = ROOT / "archive" / "demos"
    def commands(name):
        return [line for line in (arch / name).read_text().splitlines() if line and not line.startswith("#")]
    d7, d8 = commands("old1214_pink_board_demo7_steady.command"), commands("old1214_pink_board_demo8_blip.command")
    assert d8 == [d7[0], d7[1].replace("universal_pink_steady", "universal_pink_blip"), *d7[2:]]
    c7 = json.loads((ROOT / "config/universal_pink_steady.json").read_text())
    c8 = json.loads((ROOT / "config/universal_pink_blip.json").read_text())
    mg8 = dict(c8["_demo17"]["mirror_guard"])
    assert mg8.pop("cs_blip_n") == 2
    assert mg8 == c7["_demo17"]["mirror_guard"]
    assert {k: v for k, v in c8.items() if k not in ("_comment", "_demo17")} == \
        {k: v for k, v in c7.items() if k not in ("_comment", "_demo17")}


def test_demo_9_is_demo_8_with_anchor_and_demo_11_adds_share():
    def commands(path):
        return [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    d8 = commands(ROOT / "archive/demos/old1214_pink_board_demo8_blip.command")
    d9 = commands(ROOT / "demo_run/pink_board/demo9_anchor.command")
    d11 = commands(ROOT / "archive/demos/old1214_pink_board_demo11_anchor_smooth.command")
    assert d9[1:] == [d8[1].replace("universal_pink_blip", "universal_pink_anchor"), *d8[2:]]
    assert d11[1:] == [d8[1].replace("universal_pink_blip", "universal_pink_anchor_smooth"), *d8[2:]]
    c8 = json.loads((ROOT / "config/universal_pink_blip.json").read_text())
    c9 = json.loads((ROOT / "config/universal_pink_anchor.json").read_text())
    c11 = json.loads((ROOT / "config/universal_pink_anchor_smooth.json").read_text())
    mg9 = dict(c9["_demo17"]["mirror_guard"])
    added = {k: mg9.pop(k) for k in ("cs_anchor_z", "cs_anchor_x", "ac_z", "ac_x", "ac_allow", "ac_e_max", "ac_ef")}
    assert added == {"cs_anchor_z": 0.13, "cs_anchor_x": 0.05, "ac_z": 0.13, "ac_x": 0.05, "ac_allow": 5.0,
                     "ac_e_max": 0.5, "ac_ef": 0.8}
    assert mg9 == c8["_demo17"]["mirror_guard"]
    rest = lambda c: {k: v for k, v in c.items() if k not in ("_comment", "_demo17")}
    assert rest(c9) == rest(c8)
    assert c11["_demo17"] == c9["_demo17"]
    pd11 = dict(c11["asg"]["pd"])
    assert pd11.pop("inside_max_share") == 2.0 and c9["asg"]["pd"]["inside_max_share"] == 0.0
    assert pd11 == {k: v for k, v in c9["asg"]["pd"].items() if k != "inside_max_share"}
    assert {k: v for k, v in rest(c11).items() if k != "asg"} == {k: v for k, v in rest(c9).items() if k != "asg"}


def test_curve_side_blip_keeps_the_lock_only_with_cs_blip_n():
    from types import SimpleNamespace
    from mobilcar import demo17
    cfg7 = demo17.load_demo17(ROOT / "config/universal_pink_steady.json")
    cfg8 = demo17.load_demo17(ROOT / "config/universal_pink_blip.json")
    def run(cfg, n_blip):
        cs, t, out = demo17.CurveSide(cfg), 0.0, []
        for _ in range(8):                             # tracked, wheel 20 (not a lock), curve lane sees a right turn
            t += 0.033; cs.note(t, SimpleNamespace(turn=80, source="center", e_far=0.9)); cs.apply(20.0, t, "track", True, -0.6)
        seq = ["hold"] * 3 + ["track"] * n_blip + ["hold"] * 3 + ["track"] * 3
        for m in seq:
            t += 0.033
            cs.note(t, SimpleNamespace(turn=80, source="center", e_far=0.9))
            w, _ = cs.apply(0.0 if m == "hold" else 5.0, t, m, True, -0.6)
            out.append(w)
        return out
    assert run(cfg7, 1)[3] == 5.0                     # demo 7: one tracked frame ends the curve side
    assert run(cfg8, 1)[:7] == [100.0] * 7            # demo 8: the blip and the HOLD after it stay right
    assert run(cfg8, 2)[3:5] == [100.0, 5.0]          # 2 tracked frames in a row end it


def test_watch_launcher_runs_the_universal_pipeline_without_driving():
    text = (ROOT / "demo_run/white_board/demo2_universal_watch.command").read_text()
    assert "run_demo17.py --rtsp --record --config config/universal.json" in text and "--drive" not in text
    assert load_config(ROOT / "config" / "universal.json").stream.source == "udp"


def test_sim_launcher_drives_the_universal_config_on_a_chosen_track():
    text = (ROOT / "demo_run/simulator/demo3_sim_universal.command").read_text()
    assert "tools/sim_lap.py" in text and "--track" in text and "--latency 0.24" in text and "--video" in text
    assert 'open "$OUT"' in text


@pytest.mark.parametrize("name", ARCHIVED)
def test_archived_launchers_run_from_the_repo_root(name):
    text = (ROOT / "archive" / "demos" / f"{name}.command").read_text()
    assert 'cd "$(dirname "$0")/../.." || exit 1' in text   # archive/demos/ -> the project folder
    for cfg in (w[len("config/"):].rstrip(",.;)") for w in text.split() if w.startswith("config/")):
        assert (ROOT / "config" / cfg).exists()


def test_v3_base_config_keeps_the_rtsp_fallback():
    assert json.loads((ROOT / "config" / f"{DEMOS[0]}.json").read_text())["stream"]["udp_fallback_rtsp"] is True


# ---- v5.0 left-turn speed cap (demo14) ----
DEMO14 = "real_car_v5_leftcap"


def _asg_pipe(**asg):
    cfg = Config()
    cfg.asg.enabled = True
    cfg.car.command_map = "asg4"
    for k, v in asg.items():
        setattr(cfg.asg, k, v)
    return make_pipeline(cfg)


def _history(pipe):
    h = pipe.inner.selector.history
    assert h is not None                                   # lat_comp is on in the tuned yaml
    return h


def test_left_cap_off_by_default_and_in_demo9():
    assert AsgConfig().left_cap_speed == 0.0
    assert load_config(ROOT / "config" / f"{DEMOS[0]}.json").asg.left_cap_speed == 0.0
    pipe = _asg_pipe()
    h = _history(pipe)
    h.push(1.0, 10.0, 28.0)
    assert pipe.left_cap(28.0, -1.5, 1.0) == 28.0         # deep in a left turn: untouched when off
    assert h._q[-1] == (1.0, 10.0, 28.0)


def test_left_cap_caps_only_left_turns_and_moving_car():
    pipe = _asg_pipe(left_cap_speed=16.0, left_cap_ef=-0.4)
    assert pipe.left_cap(22.0, -0.4, 1.0) == 16.0          # at the threshold
    assert pipe.left_cap(22.0, -1.2, 1.0) == 16.0
    assert pipe.left_cap(22.0, -0.39, 1.0) == 22.0         # not far enough into the turn
    assert pipe.left_cap(22.0, 0.9, 1.0) == 22.0           # right turn: no cap
    assert pipe.left_cap(0.0, -1.0, 1.0) == 0.0            # stopped / braking stays stopped
    assert pipe.left_cap(14.0, -1.0, 1.0) == 14.0          # never raises a lower speed


def test_left_cap_is_what_the_delay_model_replays():
    pipe = _asg_pipe(left_cap_speed=18.0, left_cap_ef=-0.4)
    h = _history(pipe)
    h.push(2.0, 5.0, 28.0)
    assert pipe.left_cap(28.0, -0.8, 2.0) == 18.0
    assert h._q[-1] == (2.0, 5.0, 18.0)                    # wheel kept, speed capped
    h.push(3.0, 50.0, 25.0)
    pipe.left_cap(25.0, -0.8, 3.5)                         # not this frame's entry: left alone
    assert h._q[-1] == (3.0, 50.0, 25.0)


def test_left_cap_applies_in_the_pipeline_step():
    pipe = _asg_pipe(left_cap_speed=12.0, left_cap_ef=10.0)   # threshold above any e_far: every moving frame
    moved = False
    for k in range(15):
        t = 0.04 * k
        res = pipe.step(_board_frame(), t, render=False)
        assert res.command.speed <= 12.0
        if res.command.speed > 0.0:
            moved = True
            assert _history(pipe)._q[-1] == (t, pytest.approx(res.command.wheel), 12.0)
    assert moved


def test_demo14_is_demo9_plus_lock_floor_and_left_cap():
    d9 = json.loads((ROOT / "config" / f"{DEMOS[0]}.json").read_text())
    d14 = json.loads((ROOT / "config" / f"{DEMO14}.json").read_text())
    assert d14["asg"].pop("left_cap_speed") == 16.0 and d14["asg"].pop("left_cap_ef") == -0.4
    assert d14["asg"]["pd"].pop("lock_v_floor") == 20.0
    d9.pop("_comment"), d14.pop("_comment")
    assert d14 == d9                                       # nothing else differs (no curve lane)
    cfg = load_config(ROOT / "config" / f"{DEMO14}.json")
    pipe = make_pipeline(cfg)
    assert pipe.curve is None and pipe.inner.controller.cfg.lock_v_floor == 20.0


def _strip(d):
    d = json.loads(json.dumps(d))
    d.pop("_comment")
    return d


def test_demo7_is_demo6_with_cap_18():
    d6 = _strip(json.loads((ROOT / "config" / f"{DEMO14}.json").read_text()))
    d7 = _strip(json.loads((ROOT / "config" / "real_car_v5_leftcap18.json").read_text()))
    assert d7["asg"].pop("left_cap_speed") == 18.0
    d6["asg"].pop("left_cap_speed")
    assert d7 == d6


def test_demo8_is_demo6_plus_the_v3_regular_straight_speed():
    d6 = _strip(json.loads((ROOT / "config" / f"{DEMO14}.json").read_text()))
    d8 = _strip(json.loads((ROOT / "config" / "real_car_v5_leftcap_fast.json").read_text()))
    reg = json.loads((ROOT / "config" / "archive" / "real_car_v3_regular.json").read_text())["asg"]
    assert d8["asg"].pop("straight_speed") == reg["straight_speed"] == 40.0
    assert d8["asg"].pop("brake_s") == reg["brake_s"] == 0.1
    assert d8 == d6
    cfg = load_config(ROOT / "config" / "real_car_v5_leftcap_fast.json")
    assert cfg.asg.left_cap_speed == 16.0 and cfg.asg.straight_speed == 40.0


ACTIVE_CONFIGS = ("default", "sim_mini_monaco", "real_car_slow", "real_car_slow_v11", "real_car_v3_lap",
                  "real_car_v5_leftcap", "real_car_v5_leftcap18", "real_car_v5_leftcap_fast", "real_car_v42_ramp",
                  "real_car_v6_rightcap", "real_car_v7_uentry",
                  "real_car_v8_uturnin", "real_car_v9_uinside",
                  "real_car_v10_xguard", "real_car_v11_wide", "real_car_v12_mirror",
                  "universal", "universal_pink", "universal_black_white", "universal_black_yellow",
                  "universal_paper140", "universal_pink_veto", "universal_pink_fliplock",
                  "universal_pink_holdside", "universal_pink_curveside",
                  "universal_pink_leftbudget", "universal_pink_turnbudget", "universal_pink_steady", "universal_pink_blip",
                  "universal_pink_anchor", "universal_pink_anchor_smooth", "universal_pink_prejump")


def test_config_folder_holds_only_the_active_configs():
    assert sorted(p.stem for p in (ROOT / "config").glob("*.json")) == sorted(ACTIVE_CONFIGS)
    used = {c for c, _ in LAUNCHERS.values() if c is not None}
    assert used <= set(ACTIVE_CONFIGS)
    for p in (ROOT / "config" / "archive").glob("*.json"):
        if "demo10" not in json.loads(p.read_text()):    # demo10_real_car.json: run_demo10.py's own loader
            load_config(p)                                 # archived configs still load


def test_demo11_is_demo6_with_right_cap_throttle_shift_and_spin_guard():
    from mobilcar.car_link import asg4_bytes
    d6 = _strip(json.loads((ROOT / "config" / f"{DEMO14}.json").read_text()))
    d11 = _strip(json.loads((ROOT / "config" / "real_car_v6_rightcap.json").read_text()))
    car = d11["car"]
    assert car.pop("asg_steer_right_max") == car.pop("asg_steer_right_sat") == 60
    assert car.pop("asg_throttle_deadzone") == 16
    assert d11["asg"].pop("lock_guard_s") == 4.5
    assert d11 == d6
    cfg = load_config(ROOT / "config" / "real_car_v6_rightcap.json").car
    assert asg4_bytes(cfg, 100.0, 0.0)[0] == 0xBC          # full right between 0xB7 (v6.0, spun) and 0xE0
    assert asg4_bytes(cfg, 0.0, 0.0)[0] == 0x01            # full left unchanged
    assert asg4_bytes(cfg, 50.0, 0.0)[0] == 0x80
    assert asg4_bytes(cfg, 50.0, 16.0)[1] == 148           # left-turn cap: 146 in demo 6
    assert asg4_bytes(cfg, 50.0, 0.0)[1] == 0x80           # stop stays stop


def test_lock_guard_off_by_default():
    assert AsgConfig().lock_guard_s == 0.0
    pipe = _asg_pipe()
    assert all(pipe.lock_guard(100.0, 0.1 * i) == 100.0 for i in range(200))


def test_lock_guard_eases_only_a_lock_longer_than_the_limit():
    pipe = _asg_pipe(lock_guard_s=4.0)
    out = [pipe.lock_guard(100.0, 0.04 * i) for i in range(151)]      # 6 s of full right
    assert all(w == 100.0 for w, i in zip(out, range(151)) if 0.04 * i <= 4.0)
    assert out[-1] == 65.0 and pipe.guard_active
    assert pipe.lock_guard(95.0, 6.1) == 65.0                         # still on that side: stays eased
    assert pipe.lock_guard(60.0, 6.2) == 60.0 and not pipe.guard_active   # engine let go: free again
    assert pipe.lock_guard(100.0, 6.3) == 100.0                       # a new lock starts a new count


def test_lock_guard_side_change_and_stop_reset_the_count():
    pipe = _asg_pipe(lock_guard_s=4.0)
    for i in range(90):
        pipe.lock_guard(0.0, 0.04 * i)                                # 3.6 s full left: a real turn
    assert pipe.lock_guard(0.0, 3.9) == 0.0
    assert pipe.lock_guard(100.0, 4.0) == 100.0                       # straight into a right lock: new count
    assert pipe.lock_guard(100.0, 7.9) == 100.0
    assert pipe.lock_guard(100.0, 8.1) == 65.0
    assert pipe.lock_guard(100.0, 8.2, moving=False) == 100.0         # stopped: no guard, count restarts
    assert pipe.lock_guard(100.0, 12.0) == 100.0
    pipe2 = _asg_pipe(lock_guard_s=4.0)
    for i in range(80):
        pipe2.lock_guard(10.0 if i % 2 else 0.0, 0.04 * i)            # flicker inside the lock still counts
    assert pipe2.lock_guard(5.0, 4.5) == 35.0


def test_demo12_is_demo11_with_u_entry_hold_flip_and_gap_guard():
    d11 = _strip(json.loads((ROOT / "config" / "real_car_v6_rightcap.json").read_text()))
    d12 = _strip(json.loads((ROOT / "config" / "real_car_v7_uentry.json").read_text()))
    new = {k: d12["asg"].pop(k) for k in ("lock_guard_gap_s", "hold_flip_s", "u_after_right_s", "u_speed", "u_offset")}
    assert new == {"lock_guard_gap_s": 0.3, "hold_flip_s": 0.3, "u_after_right_s": 1.5, "u_speed": 13.0,
                   "u_offset": 0.15}
    assert d12 == d11
    from mobilcar.car_link import asg4_bytes
    cfg = load_config(ROOT / "config" / "real_car_v7_uentry.json")
    assert asg4_bytes(cfg.car, 50.0, cfg.asg.u_speed)[1] == 147           # one byte under demo 11's 148


def test_v7_features_off_by_default():
    a = AsgConfig()
    assert a.lock_guard_gap_s == 0.0 and a.hold_flip_s == 0.0 and a.u_after_right_s == 0.0
    pipe = _asg_pipe()
    assert pipe.hold_flip(0.0, 1.0, "hold", False) == 0.0
    assert pipe.u_entry(50.0, 20.0, -1.0, 1.0) == 20.0 and pipe.outside.extra == 0.0


def test_lock_guard_gap_keeps_counting_through_short_dips():
    pipe = _asg_pipe(lock_guard_s=4.5, lock_guard_gap_s=0.3)
    t, out = 0.0, []
    for i in range(160):                                   # run 20:58: full right with single frames at 74 / 20
        t = 0.04 * i
        out.append(pipe.lock_guard(74.0 if i in (40, 80, 120) else 100.0, t))
    assert out[-1] == 65.0 and pipe.guard_active          # demo 11 (gap 0) would have restarted at each dip
    pipe0 = _asg_pipe(lock_guard_s=4.5)
    assert [pipe0.lock_guard(74.0 if i in (40, 80, 120) else 100.0, 0.04 * i) for i in range(160)][-1] == 100.0
    pipe.lock_guard(60.0, t + 0.04)
    assert pipe.lock_guard(60.0, t + 0.5) == 60.0 and not pipe.guard_active   # a real release ends it


def test_hold_flip_keeps_the_tracked_turn_after_a_folded_fit():
    pipe = _asg_pipe(hold_flip_s=0.3)
    # run 20:58 lap 3 (live): right lobe tracked, a folded fit (e_far -2.42), then HOLD full left
    for t, w, ef in ((36.05, 71, 1.95), (36.08, 87, 1.46), (36.15, 75, 1.09), (36.18, 72, 0.99), (36.21, 100, -2.42)):
        assert pipe.hold_flip(w, t, "pass", True, ef) == w
    assert pipe.hold_flip(0.0, 36.25, "hold", False) == 75 and pipe.flip_active   # 72 is under hold_flip_min
    assert pipe.hold_flip(0.0, 36.5, "hold", False) == 75
    assert pipe.hold_flip(30.0, 36.6, "pass", True, -0.5) == 30.0 and not pipe.flip_active


def test_hold_flip_lets_a_turn_that_was_ending_change_side():
    pipe = _asg_pipe(hold_flip_s=0.3)
    # S waist (run 20:41 10.0 s): left lobe ending (|e_far| < 0.6), HOLD to the right = the right lobe: allowed
    for t, w, ef in ((9.95, 17, -0.95), (9.99, 36, -0.67), (10.03, 43, -0.54)):
        pipe.hold_flip(w, t, "pass", True, ef)
    assert pipe.hold_flip(100.0, 10.06, "hold", False) == 100.0 and not pipe.flip_active
    pipe2 = _asg_pipe(hold_flip_s=0.3)
    pipe2.hold_flip(90.0, 1.0, "pass", True, 1.2)
    assert pipe2.hold_flip(0.0, 1.5, "hold", False) == 0.0     # too long ago


def test_u_entry_slows_and_shifts_only_after_a_long_right_lock():
    pipe = _asg_pipe(u_after_right_s=1.5, u_speed=13.0, u_offset=0.15)
    assert pipe.u_entry(100.0, 21.0, 1.0, 0.0) == 21.0      # a spike, not a lobe
    assert pipe.u_entry(60.0, 21.0, 0.2, 0.04) == 21.0 and not pipe.u_active
    for i in range(20):                                     # 0.8 s right lobe
        assert pipe.u_entry(100.0, 21.0, 1.2, 1.0 + 0.04 * i) == 21.0
    assert pipe.u_entry(70.0, 21.0, 0.4, 1.84) == 13.0 and pipe.u_active
    assert pipe.outside.extra == 0.15                       # before the U: aim right of the line
    assert pipe.u_entry(20.0, 16.0, -0.6, 1.9) == 13.0 and pipe.outside.extra == 0.0   # U starts: shift off
    for i in range(60):                                     # 2.4 s in the U (past the 1.5 s window)
        assert pipe.u_entry(0.0, 16.0, -1.5, 1.95 + 0.04 * i) == 13.0
    assert pipe.u_entry(50.0, 20.0, 0.1, 4.4) == 13.0       # within u_left_hold_s
    assert pipe.u_entry(50.0, 20.0, 0.1, 4.8) == 20.0 and not pipe.u_active
    assert pipe.u_entry(20.0, 16.0, -0.8, 5.0) == 16.0      # a later left turn: not armed


def test_u_entry_window_expires_without_a_left_turn():
    pipe = _asg_pipe(u_after_right_s=1.5, u_speed=13.0)
    for i in range(20):
        pipe.u_entry(100.0, 21.0, 1.2, 0.04 * i)
    assert pipe.u_entry(50.0, 21.0, 0.0, 1.0) == 13.0
    assert pipe.u_entry(50.0, 21.0, 0.0, 2.5) == 21.0 and not pipe.u_active


def test_demo13_is_demo12_with_u_turn_in():
    d12 = _strip(json.loads((ROOT / "config" / "real_car_v7_uentry.json").read_text()))
    d13 = _strip(json.loads((ROOT / "config" / "real_car_v8_uturnin.json").read_text()))
    assert d13["asg"].pop("u_offset") == 0.0 and d12["asg"].pop("u_offset") == 0.15
    assert d13["asg"].pop("u_speed") == 9.0 and d12["asg"].pop("u_speed") == 13.0
    new = {k: d13["asg"].pop(k) for k in ("u_turn_in", "u_early_ef", "u_lock_wheel", "u_exit_s", "u_lock_max_s",
                                          "u_right_speed", "u_stall_motion", "u_stall_s", "u_stall_speed")}
    assert new["u_turn_in"] is True and new["u_lock_wheel"] == 0.0 and new["u_right_speed"] == 13.0
    assert d13 == d12
    from mobilcar.car_link import asg4_bytes
    cfg = load_config(ROOT / "config" / "real_car_v8_uturnin.json")
    assert [asg4_bytes(cfg.car, 50.0, v)[1] for v in (cfg.asg.u_speed, cfg.asg.u_right_speed,
                                                     cfg.asg.u_stall_speed)] == [146, 147, 148]


def _u13(**kw):
    base = dict(u_after_right_s=1.5, u_speed=9.0, u_turn_in=True, u_early_ef=0.4, u_lock_wheel=0.0,
                u_exit_s=0.25, u_lock_max_s=4.0, u_right_speed=13.0)
    base.update(kw)
    return _asg_pipe(**base)


def _drive(pipe, wheel, e_far, t, tracked=True, speed=21.0):
    sp = pipe.u_entry(wheel, speed, e_far, t)
    return pipe.u_turn(wheel, sp, e_far, t, tracked)


def _hump(pipe, t0=0.0):
    for i in range(20):                                      # 0.8 s right lock
        w, sp = _drive(pipe, 100.0, 1.2, t0 + 0.04 * i)
        assert w == 100.0 and sp == 13.0                     # slow already in the hump (byte 147)
    return t0 + 0.8


def test_u_turn_in_starts_early_and_holds_full_left_until_the_exit():
    pipe = _u13()
    t = _hump(pipe)
    w, sp = _drive(pipe, 77.0, 0.55, t + 0.04)               # lock released, far point still right
    assert w == 77.0 and not pipe.u_lock
    w, sp = _drive(pipe, 57.0, 0.36, t + 0.08)               # falling and <= 0.4: the U starts now
    assert w == 0.0 and sp == 9.0 and pipe.u_lock
    w, _ = _drive(pipe, 100.0, -0.65, t + 0.12)              # run 22:45: the wrong-way frame at turn-in
    assert w == 0.0
    for i in range(30):                                      # HOLD through the U
        assert _drive(pipe, 0.0, -3.1, t + 0.16 + 0.04 * i, tracked=False)[0] == 0.0
    t1 = t + 1.4
    assert _drive(pipe, 61.0, -0.29, t1)[0] == 0.0           # one relock frame: still held (lap 4 58.4 s)
    assert _drive(pipe, 60.0, 0.3, t1 + 0.04)[0] == 0.0
    assert _drive(pipe, 60.0, 0.3, t1 + 0.2)[0] == 0.0
    assert _drive(pipe, 60.0, 0.3, t1 + 0.32)[0] == 60.0 and not pipe.u_lock   # exit seen 0.25 s: free


def test_u_turn_in_exit_needs_the_u_seen_first_and_has_a_time_limit():
    pipe = _u13()
    t = _hump(pipe)
    _drive(pipe, 77.0, 0.55, t + 0.04)
    _drive(pipe, 57.0, 0.36, t + 0.08)
    for i in range(10):                                       # far point stays > -0.4: not an exit yet
        assert _drive(pipe, 40.0, -0.2, t + 0.12 + 0.04 * i)[0] == 0.0
    pipe2 = _u13(u_lock_max_s=1.0)
    t = _hump(pipe2)
    _drive(pipe2, 77.0, 0.55, t + 0.04)
    _drive(pipe2, 57.0, 0.36, t + 0.08)
    assert _drive(pipe2, 30.0, -2.0, t + 0.5, tracked=False)[0] == 0.0
    assert _drive(pipe2, 30.0, -2.0, t + 1.2, tracked=False)[0] == 30.0


def test_u_turn_in_lets_go_when_the_road_clearly_turns_right():
    pipe = _u13()
    t = _hump(pipe)
    _drive(pipe, 77.0, 0.55, t + 0.04)
    _drive(pipe, 57.0, 0.36, t + 0.08)
    assert _drive(pipe, 90.0, 1.4, t + 0.12)[0] == 0.0
    assert _drive(pipe, 95.0, 1.5, t + 0.16)[0] == 95.0      # 2 frames: wrong guess, free


def test_u_turn_in_does_not_lock_out_of_a_hold_or_without_a_hump():
    pipe = _u13()
    t = _hump(pipe)
    _drive(pipe, 100.0, 3.2, t + 0.04, tracked=False)        # HOLD
    assert _drive(pipe, 60.0, -0.5, t + 0.08)[0] == 60.0 and not pipe.u_lock   # jump out of HOLD: no lock
    pipe2 = _u13()
    _drive(pipe2, 60.0, 0.5, 0.0)
    assert _drive(pipe2, 40.0, 0.2, 0.04)[0] == 40.0 and not pipe2.u_lock     # no right lock before


def test_u_stall_check_raises_the_speed_when_the_picture_stops():
    pipe = _u13(u_stall_motion=2.5, u_stall_s=0.3, u_stall_speed=16.0)
    still = np.full((360, 640, 3), 128, np.uint8)
    t = 0.0
    for i in range(5):
        _, sp = pipe.u_turn(100.0, 21.0, 1.2, t + 0.04 * i, True, still)
    assert sp == 13.0 and not pipe.u_stalled
    for i in range(5, 15):
        _, sp = pipe.u_turn(100.0, 21.0, 1.2, 0.04 * i, True, still)
    assert pipe.u_stalled and sp == 16.0
    _, sp = pipe.u_turn(50.0, 21.0, 0.0, 0.7, True, still)    # no cap any more: reset
    assert sp == 21.0 and not pipe.u_stalled


def test_u_turn_off_by_default():
    a = AsgConfig()
    assert not a.u_turn_in and a.u_right_speed == 0.0 and a.u_stall_motion == 0.0
    pipe = _asg_pipe(u_after_right_s=1.5, u_speed=13.0)       # demo 12 settings: u_turn changes nothing
    for i in range(20):
        assert pipe.u_turn(100.0, 21.0, 1.2, 0.04 * i, True) == (100.0, 21.0)


def test_demo14_is_demo13_with_inside_release_rearm_and_post_turn():
    d13 = _strip(json.loads((ROOT / "config" / "real_car_v8_uturnin.json").read_text()))
    d14 = _strip(json.loads((ROOT / "config" / "real_car_v9_uinside.json").read_text()))
    new = {k: d14["asg"].pop(k) for k in ("u_inside_en", "u_inside_back", "u_inside_wheel", "u_inside_max_s",
                                          "u_arm_sent", "u_rearm_s", "u_post_min_s", "u_post_window_s")}
    assert new == {"u_inside_en": 0.8, "u_inside_back": 0.4, "u_inside_wheel": 50.0, "u_inside_max_s": 0.8,
                   "u_arm_sent": True, "u_rearm_s": 3.0, "u_post_min_s": 0.9, "u_post_window_s": 1.5}
    assert d14 == d13


def _u14(**kw):
    base = dict(u_inside_en=0.8, u_inside_back=0.4, u_inside_wheel=50.0, u_inside_max_s=0.8,
                u_arm_sent=True, u_rearm_s=3.0, u_post_min_s=0.9, u_post_window_s=1.5)
    base.update(kw)
    return _u13(**base)


def _drive14(pipe, wheel, e_far, t, e_near=0.0, tracked=True, speed=21.0):
    sp = pipe.u_entry(wheel, speed, e_far, t)
    return pipe.u_turn(wheel, sp, e_far, t, tracked, e_near=e_near)


def _turn_in(pipe):
    t = _hump(pipe)
    _drive14(pipe, 77.0, 0.55, t + 0.04, 0.4)
    w, _ = _drive14(pipe, 57.0, 0.36, t + 0.08, 0.45)
    assert w == 0.0 and pipe.u_lock
    return t + 0.08


def test_u_inside_straightens_until_back_near_the_line_or_time_limit():
    pipe = _u14()
    t = _turn_in(pipe)
    assert _drive14(pipe, 90.0, 0.3, t + 0.04, 0.85)[0] == 50.0 and pipe.u_inside   # inside: straight, not right
    assert _drive14(pipe, 30.0, 0.2, t + 0.08, 1.2)[0] == 30.0                       # PD left is kept
    assert _drive14(pipe, 100.0, 1.5, t + 0.12, 1.6)[0] == 50.0                      # far right while inside:
    assert _drive14(pipe, 100.0, 1.6, t + 0.16, 1.7)[0] == 50.0 and pipe._u_left     # not an abort
    assert _drive14(pipe, 100.0, 3.5, t + 0.2, 1.8, tracked=False)[0] == 50.0        # HOLD keeps the state
    assert _drive14(pipe, 80.0, 0.1, t + 0.24, 0.3)[0] == 0.0 and pipe.u_lock        # back near the line: hold
    assert _drive14(pipe, 90.0, 0.2, t + 0.28, 0.9)[0] == 50.0                       # inside again
    assert _drive14(pipe, 90.0, 0.2, t + 1.2, 0.9)[0] == 0.0 and not pipe.u_inside   # > 0.8 s: hold again
    assert _drive14(pipe, 90.0, 0.2, t + 1.24, 0.9)[0] == 0.0                        # needs e_near back first


def test_u_inside_off_keeps_demo13_hold():
    pipe = _u13()
    t = _hump(pipe)
    _drive14(pipe, 77.0, 0.55, t + 0.04, 0.4)
    _drive14(pipe, 57.0, 0.36, t + 0.08, 0.45)
    assert _drive14(pipe, 90.0, 0.3, t + 0.12, 2.0)[0] == 0.0


def _through_u(pipe):
    t = _turn_in(pipe)
    for i in range(20):                                       # the U itself, HOLD at full left
        _drive14(pipe, 0.0, -1.5, t + 0.04 + 0.04 * i, -0.2)
    t += 0.84
    for i in range(8):                                        # exit seen 0.28 s
        _drive14(pipe, 60.0, 0.2, t + 0.04 * i, 0.1)
    t += 0.32
    for i in range(8):                                        # past u_left_hold_s: the episode ends
        _drive14(pipe, 60.0, 0.2, t + 0.04 * i, 0.1)
    assert not pipe._u_left and pipe._u_end_t is not None
    return t + 0.32


def test_post_u_right_turn_is_kept_and_no_second_u():
    pipe = _u14()
    t = _through_u(pipe)
    for i in range(14):                                       # right turn after the U, 0.56 s
        assert _drive14(pipe, 100.0, 1.3, t + 0.04 * i, 0.5)[0] == 100.0
    t += 0.56
    w, sp = _drive14(pipe, 0.0, -1.4, t, -0.3)                # false "left" (run 23:03 lap 4, 49.42 s)
    assert w == 100.0 and pipe.u_post and sp == 21.0 and not pipe.u_active   # no second U, no u speed
    assert _drive14(pipe, 0.0, -3.0, t + 0.1, -1.5, tracked=False)[0] == 100.0
    assert _drive14(pipe, 0.0, -1.4, t + 0.4, -0.3)[0] == 0.0 and not pipe.u_post   # > 0.9 s: free


def test_post_u_not_after_a_u_that_was_never_seen():
    pipe = _u14()
    t = _turn_in(pipe)
    _drive14(pipe, 90.0, 1.4, t + 0.04, 0.2)
    _drive14(pipe, 95.0, 1.5, t + 0.08, 0.2)                  # abort: the road goes right, no U seen
    for i in range(10):
        _drive14(pipe, 95.0, 0.2, t + 0.12 + 0.04 * i, 0.1)
    assert not pipe._u_left
    for i in range(5):
        _drive14(pipe, 100.0, 1.3, t + 0.6 + 0.04 * i, 0.5)
    assert _drive14(pipe, 10.0, -1.4, t + 0.84, -0.3)[0] == 10.0 and not pipe.u_post


@pytest.mark.parametrize("ARM", [True, False])
def test_arm_sent_ignores_the_pd_under_the_hold(ARM):
    pipe = _u14(u_rearm_s=0.0, u_post_min_s=0.0, u_arm_sent=ARM)
    t = _turn_in(pipe)
    for i in range(20):                                       # PD wheel right under the full-left hold
        _drive14(pipe, 100.0, -1.5, t + 0.04 + 0.04 * i, 0.1)
    for i in range(10):
        _drive14(pipe, 100.0, 0.2, t + 0.84 + 0.04 * i, 0.1)  # exit + end; right lock 0.36 s after the end
    assert not pipe._u_left
    w, sp = _drive14(pipe, 20.0, -0.8, t + 1.3, -0.3)
    assert (w == 20.0 and not pipe.u_active) == ARM           # armed only when the hidden PD counts


def test_v9_keys_off_by_default():
    a = AsgConfig()
    assert a.u_inside_en == 0.0 and not a.u_arm_sent and a.u_rearm_s == 0.0 and a.u_post_min_s == 0.0


def test_demo15_is_demo13_with_observe_only_curve_and_x_guard():
    d13 = _strip(json.loads((ROOT / "config" / "real_car_v8_uturnin.json").read_text()))
    d15 = _strip(json.loads((ROOT / "config" / "real_car_v10_xguard.json").read_text()))
    cur = d15["asg"].pop("curve")
    assert cur["enabled"] and not any(cur[k] for k in ("vet", "fill", "prefer_chain", "relock", "far_override",
                                                         "turn_clamp"))
    new = {k: d15["asg"].pop(k) for k in ("x_guard_s", "x_lock", "x_side_deg", "x_ahead_deg", "x_seen_s", "x_max_s",
                                          "x_lazy", "x_lazy_w", "x_after_u_s")}
    assert new["x_guard_s"] == 0.4 and new["x_after_u_s"] == 2.0 and new["x_lazy"] is True
    assert d15 == d13


def _chain(across):
    from types import SimpleNamespace
    if across:   # dashes from 4 cm right to 20 cm left of the car, 10-20 cm ahead: across
        pts = [[0.04, 0.10], [-0.04, 0.13], [-0.12, 0.16], [-0.20, 0.20]]
    else:        # straight ahead
        pts = [[0.0, 0.10], [0.01, 0.15], [0.01, 0.20], [0.02, 0.25]]
    return SimpleNamespace(chain=np.array(pts))


def _xg(**kw):
    base = dict(x_guard_s=0.4, x_seen_s=0.4, x_max_s=1.5, x_after_u_s=2.0)
    base.update(kw)
    return _u14(u_inside_en=0.0, u_arm_sent=False, u_rearm_s=0.0, u_post_min_s=0.0, **base)


def test_x_guard_keeps_the_right_turn_after_a_u_while_the_line_is_across():
    pipe = _xg()
    t = _through_u(pipe)
    assert pipe._u_exit_real and pipe._u_end_t is not None
    assert pipe.x_guard(100.0, t, _chain(False)) == 100.0                 # right turn after the U
    assert pipe.x_guard(100.0, t + 0.04, _chain(True)) == 100.0
    assert pipe.x_guard(0.0, t + 0.08, _chain(True)) == 100.0 and pipe.x_active   # chain read left: kept right
    assert pipe.x_guard(0.0, t + 0.12, None) == 100.0                     # HOLD / no chain: still (seen 0.04 s ago)
    assert pipe.x_guard(70.0, t + 0.16, _chain(True)) == 70.0 and not pipe.x_active   # its own side: untouched
    assert pipe.x_guard(10.0, t + 0.2, _chain(False)) == 10.0 and not pipe.x_active   # dashes ahead: free at once


def test_x_guard_lets_go_after_seen_s_and_max_s():
    pipe = _xg()
    t = _through_u(pipe)
    pipe.x_guard(100.0, t, _chain(True))
    assert pipe.x_guard(0.0, t + 0.3, None) == 100.0
    assert pipe.x_guard(0.0, t + 0.5, None) == 0.0                        # line across last seen 0.5 s ago
    pipe2 = _xg(x_max_s=0.2)
    t2 = _through_u(pipe2)
    pipe2.x_guard(100.0, t2, _chain(True))
    assert pipe2.x_guard(0.0, t2 + 0.1, _chain(True)) == 100.0
    assert pipe2.x_guard(0.0, t2 + 0.35, _chain(True)) == 0.0             # > x_max_s since it came on


def test_x_guard_does_nothing_without_a_seen_u_or_when_off():
    pipe = _xg()                                                          # the S waist: no U before
    pipe.x_guard(100.0, 0.0, _chain(True))
    assert pipe.x_guard(0.0, 0.04, _chain(True)) == 0.0 and not pipe.x_active
    off = _asg_pipe()
    off.x_guard(100.0, 0.0, _chain(True))
    assert off.x_guard(0.0, 0.04, _chain(True)) == 0.0
    a = AsgConfig()
    assert a.x_guard_s == 0.0 and not a.x_lazy and a.x_after_u_s == 0.0


# ---- v11.0 (demo16): U ended by measured rotation (visual gyro) ----
def _v11_pipe(**kw):
    from mobilcar.asg_engine import AsgPipeline
    cfg = load_config(ROOT / "config/real_car_v11_wide.json")
    for k, v in kw.items():
        setattr(cfg.asg, k, v)
    return AsgPipeline(cfg)


def test_gyro_dx_reads_a_sideways_shift_of_the_top_band():
    import numpy as np
    p = _v11_pipe()
    rng = np.random.default_rng(0)
    base = (rng.random((360, 900, 3)) * 255).astype(np.uint8)
    p.gyro_dx(base[:, 100:740].copy())
    dx = p.gyro_dx(base[:, 108:748].copy())        # picture moves 8 px left at 640 -> 4 px at 320
    assert abs(abs(dx) - 4.0) < 0.6


def test_u_hold_ends_after_the_gyro_angle_and_goes_straight_while_blind():
    p = _v11_pipe()
    a = p.cfg.asg
    p._u_arm_t = 0.0                                # a hump just ended
    p._gdx = 0.0
    w, _ = p.u_turn(50.0, 9.0, -0.5, 0.04, True)     # e_far falling below u_early_ef needs a previous frame
    w, _ = p.u_turn(50.0, 9.0, -1.0, 0.08, True)
    p._u_left = True
    held = []
    t = 0.12
    for _ in range(80):                               # 4 deg per frame (~100 deg/s at 25 fps)
        p._gdx = 4.0 / a.u_gyro_k
        w, _ = p.u_turn(30.0, 9.0, -3.0, t, False)    # blind (HOLD), PD/HOLD would say full left-ish
        held.append(w)
        t += 0.04
    n_lock = sum(1 for x in held if x == a.u_lock_wheel)
    assert 34 <= n_lock <= 40                         # ~150 deg / 4 deg per frame
    assert held[n_lock + 1] == 50.0                   # released while blind -> straight, not the HOLD's left


def test_no_u_start_while_still_turning_right():
    from collections import deque
    p = _v11_pipe()
    p._rot_hist = deque([(0.9 + 0.04 * i, 5.0) for i in range(5)])   # 5 deg/frame right = 125 deg/s
    assert p._right_rate(1.1) > p.cfg.asg.u_start_right_dps
    p._u_arm_t = 1.0
    p._u_ef_prev = -0.5
    w, _ = p.u_turn(50.0, 9.0, -1.0, 1.1, True)
    assert not p._u_left


def test_pink_launcher_builds_the_room_map_without_changing_steering():
    text = (ROOT / "archive/demos/old1213pm_pink_board_demo4_pink_map.command").read_text()
    assert "run.py --rtsp --drive --record --config config/universal_pink.json --map-drive 19" in text


def test_room_map_mode_never_changes_a_command_and_turns_left_positive():
    import numpy as np
    from types import SimpleNamespace
    from mobilcar.room_map import RoomHeading, RoomMapDrive
    base = SimpleNamespace(wheel=12.0, speed=20.0)
    assert RoomMapDrive.command(None, None, SimpleNamespace(command=base), None, 0, 0.0) is base
    rng = np.random.default_rng(0)
    room = (rng.random((360, 680)) * 255).astype(np.uint8)
    room = __import__("cv2").GaussianBlur(room, (5, 5), 0)
    frame = lambda shift: np.dstack([room[:, 20 - shift:660 - shift]] * 3)
    heading = RoomHeading(top=180)
    heading.update(frame(0))
    turn = heading.update(frame(4))            # room moved right: the car turned left
    assert turn is not None and turn > 0


def test_demo11_drives_like_demo5_then_builds_the_board_top_view():
    """Demo 11 = demo 5's drive command unchanged, then the offline top view of the run folder."""
    d5 = (ROOT / "archive/demos/old1213pm_pink_board_demo4_pink_map.command").read_text()
    d11 = (ROOT / "archive/demos/old1213pm_pink_board_demo5_pink_topview.command").read_text()
    drive = ".venv/bin/python run.py --rtsp --drive --record --config config/universal_pink.json --map-drive 19"
    assert drive in d5 and drive in d11
    assert 'tools/build_board_topview.py "$LAST"' in d11 and 'open "$LAST"' in d11
    assert (ROOT / "config" / "topview" / "camera_selfcal.json").exists()


def test_room_map_smooths_the_live_centreline_with_a_5_cm_circular_gaussian():
    from mobilcar.room_map import RoomMap, circular_gaussian
    assert RoomMap.SMOOTH_SIGMA_M == 0.05
    t = np.linspace(0, 2 * np.pi, 157, endpoint=False)
    ring = np.c_[np.cos(t), np.sin(t)] * 0.5
    noisy = ring + np.random.default_rng(1).normal(0, 0.004, ring.shape)
    smooth = circular_gaussian(noisy, 2.4)
    assert np.abs(np.linalg.norm(smooth, axis=1) - 0.5).std() < 0.5 * np.abs(np.linalg.norm(noisy, axis=1) - 0.5).std()
    assert np.allclose(smooth.mean(0), noisy.mean(0), atol=1e-9)          # wraps around: no pull at the start


def test_board_topview_pose_graph_puts_the_closure_error_into_the_turns():
    from mobilcar import board_topview as bt
    n = 60                                               # straight 30 steps, then a sharp 180 deg turn
    yaw = np.r_[np.zeros(30), np.full(n - 30, np.pi / (n - 30))]
    P = [np.zeros(3)]
    for k in range(1, n):
        p = P[-1].copy(); p[2] += yaw[k]; p[:2] += bt.rot(p[2]) @ np.r_[0.01, 0.0]; P.append(p)
    P = np.array(P)
    target = P[-1] + np.r_[0.03, 0.0, 0.0]               # the loop edge says the end is 3 cm further
    out = bt.pose_graph(P, yaw * 25, [(0, n - 1, bt.rel(P[0], target))])
    assert np.linalg.norm(out[-1, :2] - target[:2]) < 0.005
    straight = np.linalg.norm(out[29, :2] - P[29, :2]); turn = np.linalg.norm(out[-1, :2] - P[-1, :2]) - straight
    assert turn > straight                               # most of the 3 cm went into the turn



def test_room_map_uses_the_camera_self_calibration():
    import json
    from mobilcar import room_map
    cal = json.loads((ROOT / "config" / "topview" / "camera_selfcal.json").read_text())
    assert room_map.ROOM_YAW_GAIN == round(cal["room_gain"], 4)
    assert room_map.ROOM_CX == cal["cx"] and room_map.ROOM_F_PX == round(cal["fx"], 2)


def test_room_map_drops_a_lap_broken_by_a_video_freeze():
    """No frames for more than 0.5 s: nothing counted blind, the lap can never close, learning starts again at
    the start; a learned map is kept."""
    from types import SimpleNamespace
    import numpy as np
    from mobilcar.lap_map import Observation
    from mobilcar.room_map import RoomMap
    m = RoomMap.__new__(RoomMap)
    m.freezes, m.centerline, m._broken_lap, m._peak = 0, None, False, (90, None, 0.0, 1.0)
    m.heading, m.forward = SimpleNamespace(gray=1), SimpleNamespace(gray=1)
    m.observations = [Observation(0.1, np.zeros(3), np.zeros((2, 2)), 0)]
    m._last_observation = 0.1
    m._after_freeze(10.0)
    assert m._broken_lap and m.observations == [] and m._peak is None and m.freezes == 1
    assert m.heading.gray is None and m.forward.gray is None        # no flow across the gap
    learned = np.zeros((5, 2))
    m.centerline, m._broken_lap = learned, False
    m._after_freeze(2.0)
    assert m.centerline is learned and not m._broken_lap


def test_demo11_always_builds_the_top_view_after_ctrl_c():
    text = (ROOT / "archive/demos/old1213pm_pink_board_demo5_pink_topview.command").read_text()
    drive = text.index("run.py --rtsp --drive")
    assert drive < text.index("trap '' INT") < text.rindex("tools/build_board_topview.py")


def test_mirror_guard_bend_veto():
    """Demo 13: a sharp ground bend to the other side in the last veto_s stops the guard from arming."""
    from mobilcar.demo17 import MirrorGuard, MirrorGuardConfig
    g = MirrorGuard(MirrorGuardConfig(veto_s=0.6))
    g.apply(40.0, 0.00, "pass", True, -0.4)
    g.note_bend(0.05, (-15.0, 0.10, 0.0, 0.2))          # curve lane: sharp LEFT bend
    g.apply(100.0, 0.10, "pass", True, 2.0)            # one frame jumps to the right
    w, changed = g.apply(0.0, 0.15, "hold", False, -4.0)
    assert not changed and w == 0.0 and g.vetoed == 1 and not g.active
    g2 = MirrorGuard(MirrorGuardConfig(veto_s=0.6))     # same, but the bend was to the RIGHT: the guard fires
    g2.note_bend(0.05, (40.0, 0.10, 0.0, 0.2))
    g2.apply(100.0, 0.10, "pass", True, 2.0)
    w, changed = g2.apply(0.0, 0.15, "hold", False, -4.0)
    assert changed and w == 100.0
    g3 = MirrorGuard(MirrorGuardConfig())               # veto off (default): the original guard
    g3.note_bend(0.05, (-15.0, 0.10, 0.0, 0.2))
    g3.apply(100.0, 0.10, "pass", True, 2.0)
    assert g3.apply(0.0, 0.15, "hold", False, -4.0) == (100.0, True)


def test_curve_side_locks_to_the_curve_lane_side_until_tracked_again():
    """Demo 2 (after run 21:32): a HOLD at full left while the curve lane saw a sharp RIGHT turn -> full right, kept."""
    from types import SimpleNamespace as NS
    from mobilcar.demo17 import CurveSide, MirrorGuardConfig
    cfg = MirrorGuardConfig(cs_s=0.4)
    right_turn = NS(turn=1, source="center", e_far=0.1)
    right_far = NS(turn=0, source="center", e_far=1.1)
    left_far = NS(turn=0, source="center", e_far=-0.9)
    cs = CurveSide(cfg)
    for t, w in ((19.75, 35.0), (19.82, 18.0), (19.88, 5.0), (19.92, 19.0)):   # tracked, wheel not yet at a lock
        cs.apply(w, t, "pass", True)
    cs.note(19.75, right_turn)
    cs.note(19.85, right_turn)
    assert cs.apply(0.0, 19.95, "hold") == (100.0, True)
    cs.note(20.00, left_far)                           # later votes do not undo it ...
    cs.note(20.05, left_far)
    cs.note(20.10, left_far)
    assert cs.apply(0.0, 20.5, "hold") == (100.0, True)  # ... and it outlives the 0.4 s window
    assert cs.apply(30.0, 20.6, "pass") == (30.0, False)  # tracked again: released
    assert cs.apply(0.0, 20.7, "hold") == (0.0, False)    # votes too old now
    e = CurveSide(cfg)                                   # e_far votes alone (no sharp-turn cue): no change
    e.apply(30.0, 17.8, "pass", True)
    for t in (17.85, 18.05, 18.08):
        e.note(t, right_far)
    assert e.apply(0.0, 18.08, "hold") == (0.0, False)
    a = CurveSide(cfg)                                   # curve lane agrees with the HOLD: nothing to do
    a.apply(70.0, 1.0, "pass", True)
    a.note(1.0, right_turn)
    a.note(1.1, right_turn)
    assert a.apply(100.0, 1.2, "hold") == (100.0, False)
    off = CurveSide(cfg)                                 # a wheel near the centre is not a lock to one side
    off.apply(40.0, 1.0, "pass", True)
    off.note(1.0, right_turn)
    off.note(1.1, right_turn)
    assert off.apply(40.0, 1.2, "hold") == (40.0, False)
    k = CurveSide(cfg)                                   # already at full left before the HOLD (a real left turn
    for t in (6.7, 6.8, 6.9):                            # going on, 12:15 6.9 s): the HOLD is kept
        k.apply(0.0, t, "pass", True)
    k.note(6.8, right_turn)
    k.note(6.9, right_turn)
    assert k.apply(0.0, 6.95, "hold") == (0.0, False)
    r = CurveSide(cfg)                                   # ASG4 clearly saw the turn (13:23 42.2 s, a real right U):
    for t, w, ef in ((41.95, 64.0, 1.08), (41.99, 100.0, 1.73), (42.02, 100.0, 2.04)):   # a mirrored curve-lane
        r.apply(w, t, "pass", True, ef)                                                  # cue must not flip it
    r.note(42.0, NS(turn=-1, source="center", e_far=-0.7))
    r.note(42.05, NS(turn=-1, source="center", e_far=-0.7))
    assert r.apply(100.0, 42.06, "hold") == (100.0, False)
    m = CurveSide(cfg)                                   # cues for BOTH sides in the window: no flip
    m.apply(60.0, 41.9, "pass", True, 0.5)
    m.note(41.9, NS(turn=1, source="center", e_far=0.5))
    for t in (41.95, 42.0, 42.05):
        m.note(t, NS(turn=-1, source="center", e_far=-0.7))
    assert m.apply(100.0, 42.06, "hold") == (100.0, False)


def test_curve_side_is_off_in_the_basic_version():
    from mobilcar.demo17 import load_demo17
    assert load_demo17(ROOT / "config" / "universal_pink.json").cs_s == 0.0
    assert load_demo17(ROOT / "config" / "universal_pink_curveside.json").cs_s == 0.4


def test_turn_budget_flips_a_left_hold_after_the_u():
    """Demo 5 (run 21:59 69.8 s): a full-left HOLD after >= tb_left net left steer in tb_s locks RIGHT until tracked."""
    from mobilcar.demo17 import MirrorGuardConfig, TurnBudget, load_demo17
    cfg = MirrorGuardConfig(tb_s=2.5, tb_left=1.75)
    tb = TurnBudget(cfg)
    t = 0.0
    while t < 2.0:                                      # the U: 2 s at full left
        tb.note(t, 0.0, 20.0)
        t = round(t + 0.04, 2)
    assert tb.net_left(t) >= 1.75
    assert tb.apply(0.0, t, "hold") == (100.0, True)    # first HOLD frame decides: lock right
    assert tb.apply(0.0, t + 1.0, "hold") == (100.0, True)
    assert tb.apply(0.0, t + 2.1, "hold") == (0.0, False)   # at most tb_max_s
    assert tb.apply(30.0, t + 2.2, "pass") == (30.0, False)  # tracked again: released
    short = TurnBudget(cfg)                             # only 1 s of left (inside the U itself): unchanged
    for k in range(25):
        short.note(k * 0.04, 0.0, 20.0)
    assert short.apply(0.0, 1.0, "hold") == (0.0, False)
    stopped = TurnBudget(cfg)                           # stopped frames do not count
    for k in range(60):
        stopped.note(k * 0.04, 0.0, 0.0)
    assert stopped.apply(0.0, 2.4, "hold") == (0.0, False)
    right = TurnBudget(cfg)                             # right HOLDs are not touched (tb_right 0)
    for k in range(60):
        right.note(k * 0.04, 100.0, 20.0)
    assert right.apply(100.0, 2.4, "hold") == (100.0, False)
    assert load_demo17(ROOT / "config" / "universal_pink_curveside.json").tb_left == 0.0
    d4 = load_demo17(ROOT / "config" / "universal_pink_leftbudget.json")
    assert (d4.tb_left, d4.tb_s, d4.tb_right, d4.cs_s) == (1.75, 2.5, 0.0, 0.4)


def test_demo5_config_is_demo2_plus_turn_budget_only():
    d2 = json.loads((ROOT / "config" / "universal_pink_curveside.json").read_text())
    d4 = json.loads((ROOT / "config" / "universal_pink_leftbudget.json").read_text())
    for d in (d2, d4):
        d.pop("_comment", None)
    tb = {k: d4["_demo17"]["mirror_guard"].pop(k) for k in ("tb_s", "tb_left", "tb_right", "tb_max_s")}
    assert d4 == d2 and tb["tb_left"] == 1.75


def test_hold_flip_lock_holds_full_lock_on_the_tracked_side():
    """Demo 15: the flip guard keeps the tracked turn's side at FULL lock, not the partial tracked wheel."""
    from mobilcar.asg_engine import AsgPipeline
    for lock, want in ((False, 88.0), (True, 100.0)):
        cfg = load_config(ROOT / "config" / "universal_pink.json")
        cfg.asg.hold_flip_lock = lock
        p = AsgPipeline.__new__(AsgPipeline)
        p.cfg, p.flip_active, p._trk, p._ef_prev, p._last_road = cfg, False, None, None, 0
        p.inner = type("I", (), {"selector": None})()
        p.hold_flip(88.0, 1.00, "pass", True, 2.5)          # tracked: right turn, wheel 88
        assert p.hold_flip(5.0, 1.10, "hold", False, -5.0) == want
