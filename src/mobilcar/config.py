"""Simulation / run parameters.

All tunable numbers live in config/default.json. This module only defines the
fields (with the same default values) and loads a JSON file on top of them,
so a missing key falls back to its default and an unknown key is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.json"


@dataclass
class VideoConfig:
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"  # REQ-01, starter code URL
    work_width: int = 640          # every frame is resized to this size first
    work_height: int = 360
    reconnect_delay_s: float = 1.0  # REQ-24: wait between reconnect attempts
    live_fps: float = 25.0          # frame rate written to the live videos (course videos: 25 fps)


@dataclass
class RoiConfig:
    """Trapezoid of the road ahead (REQ-03). Values are fractions of the frame
    width / height. x values may be <0 or >1 so the bottom edge can reach
    outside the frame (the road is wider than the camera view near the car).
    v0.2: the top edge is close to the horizon so the far road is visible
    (speed planning). The sides point at the vanishing point of a straight road."""
    top_y: float = 0.58
    bottom_y: float = 1.0
    top_left_x: float = 0.378
    top_right_x: float = 0.622
    bottom_left_x: float = -0.4
    bottom_right_x: float = 1.4
    bird_width: int = 320   # size of the bird's-eye (top-down) image, pixels
    bird_height: int = 720  # tall: covers the near AND the far road
    horizon_auto: bool = True       # find where the road ends in each frame and ignore what is above
    horizon_road_frac: float = 0.12  # a row is "road" if at least this fraction of it looks like the mat
    horizon_run_rows: int = 20      # this many non-road rows in a row = the road has ended
    horizon_margin_px: int = 2      # keep a few rows above the found horizon
    # v0.3 road crop: the camera frame is cut to the road (see roi.find_road_end)
    crop_enabled: bool = True       # False = v0.2 behavior (full 640x360 frame)
    crop_margin_px: int = 12        # keep this many rows above the road end
    crop_min_area: int = 800        # the road component touching the bottom is at least this big (px)
    crop_wide_run_px: int = 80      # wideband fallback: a road row has a run of this many road-like px
    crop_gap_rows: int = 6          # wideband fallback: this many non-road rows = the road has ended
    crop_top_touch_px: int = 2      # the component "reaches the top" if it starts at/above this row
    crop_bad_end_px: int = 20       # a road end at/above this row is never accepted (hold)
    crop_max_jump_px: int = 30      # an untrusted ("trim") end may move UP at most this much per frame
    crop_keep_frames: int = 5       # the crop keeps the highest road end of this many recent frames
    crop_keep_seen: int = 2         # ... an end must be seen in at least this many of them (one-frame leaks are ignored)
    crop_leak_px: int = 40          # region top more than this above its wide rows = leak into the room
    crop_trim_min_px: int = 80      # wide rows: a road row has at least this many region pixels
    crop_trim_gap_rows: int = 30    # wide rows: this many non-road rows = the road has ended
    crop_bridge_rows: int = 30      # grow the road over paint bands (start line, curb) up to this tall
    crop_bridge_contact_px: int = 80  # ... if the piece above touches in at least this many columns
    crop_bridge_fill: float = 0.6   # ... and the band between is at least this much paint / road
    crop_bridge_white_rows: int = 8  # a band thicker than this must also show red curb / black checker ...
    crop_bridge_marked: float = 0.05  # ... in at least this fraction of its pixels
    crop_trap_top_min: float = 0.58  # trapezoid top on the crop: road end, but not above this (x frame height)


@dataclass
class DetectorConfig:
    road_v_max: int = 105        # the ROI is "road" if its median brightness is at most this ...
    road_check_frac: float = 0.2  # check only the nearest 20% of the bird's-eye view
    road_s_min: int = 50         # ... or its median saturation (blue mat) is at least this
    white_v_min: int = 120       # HSV brightness above which a pixel may be "white paint"
    white_s_max: int = 70        # ... and saturation below this (excludes yellow / green)
    tophat_size: int = 31        # paint lines are thinner than this (bird's-eye pixels)
    tophat_min: int = 50         # a line pixel is at least this much brighter than its surroundings
    curb_s_min: int = 90         # red / yellow curb pixels: saturation above this
    curb_v_min: int = 90         # ... and brightness above this
    min_blob_area: int = 25      # ignore smaller blobs (noise), bird's-eye pixels
    dash_max_length_px: float = 140     # a dash is shorter than this (bird's-eye pixels)
    dash_max_width_frac: float = 0.20   # a dash is narrower than this x bird width
    dash_max_angle_deg: float = 60.0    # a dash points "ahead": at most this far from vertical
    line_max_thickness_px: float = 25.0  # paint lines are thinner (area / length) than this
    solid_min_length_px: float = 170    # a solid edge line is longer than this (bird's-eye pixels)
    center_gate_px: int = 60     # dashes farther than this from the expected center are ignored
    half_lane_px: int = 140      # REQ-06: distance edge line -> center line, bird's-eye pixels
    smoothing: float = 0.5       # 0 = no smoothing, 0.9 = very smooth (uses previous frames)
    memory_frames: int = 3       # reuse the previous path for this many frames in a dash gap


@dataclass
class ControllerConfig:
    # --- steering (near zone) ---
    lookahead_near_frac: float = 0.30  # Pure Pursuit point: this fraction of the bird height ahead
    wheelbase_px: float = 80      # car wheelbase in bird's-eye pixels (Pure Pursuit L)
    steer_gain: float = 1.0       # multiplies the Pure Pursuit steering angle
    max_steer_deg: float = 30.0   # steering angle that maps to Wheel 0% / 100%
    kp_offset: float = 0.10       # small P term on the lateral offset (Wheel % per pixel)
    kd_offset: float = 0.02       # small D term (damping) on the lateral offset
    # --- curve look-ahead (far zone) ---
    lookahead_far_frac: float = 0.90  # curvature is measured up to here (or the visible end of the road)
    curve_straight_deg: float = 8.0   # heading change ahead below this = STRAIGHT
    curve_sharp_deg: float = 35.0     # heading change ahead at/above this = full curve
    plan_smoothing: float = 0.7       # 0..1, weight of the previous frame's curve estimate (less flicker)
    inner_hug_offset: float = 0.5     # in a full curve, move the target this fraction of the way
                                      # from the center line to the inner solid line (0 = off)
    # --- speed planning ---
    speed_straight_max: float = 80    # Speed % on a long, fully visible straight
    speed_curve_min: float = 35       # Speed % in / just before a sharp curve
    brake_distance_frac: float = 0.8  # a curve closer than this (x bird height) gets the full slow-down
    min_visible_frac: float = 0.6     # full speed only if this much of the road ahead is visible
    slow_down: float = 0.3            # extra slow-down with sharp steering (0 = never)
    accel_per_s: float = 40.0         # Speed may rise at most this many % per second
    decel_per_s: float = 150.0        # Speed may drop at most this many % per second
    # --- line lost (REQ-10, REQ-11) ---
    lost_speed_factor: float = 0.5   # REQ-10: Speed x this when the line is lost
    lost_timeout_base_s: float = 0.5  # REQ-11: timeout = base x (ref / speed)
    lost_timeout_ref_speed: float = 50
    lost_timeout_min_s: float = 0.25
    lost_timeout_max_s: float = 1.0


@dataclass
class CarConfig:
    """UDP protocol values from the starter code (beginner_car_control.py)."""
    ip: str = "172.16.11.1"
    port: int = 23458
    send_rate_hz: float = 20      # heartbeat, like the starter code
    watchdog_s: float = 0.3       # REQ-23: no new frame for this long -> Speed 0
    steering_min_byte: int = 0x40  # Wheel 0%  (full left)
    steering_max_byte: int = 0xC0  # Wheel 100% (full right)
    throttle_stop_byte: int = 0x80  # Speed 0%
    throttle_max_byte: int = 0x96   # Speed 100% (TUNE ON THE REAL CAR, start low)


@dataclass
class OverlayConfig:
    show_birdseye: bool = True    # small top-down debug view in the corner


@dataclass
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    roi: RoiConfig = field(default_factory=RoiConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    car: CarConfig = field(default_factory=CarConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _apply(section, values: dict, name: str) -> None:
    known = {f.name for f in fields(section)}
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"Unknown config key '{name}.{key}'")
        setattr(section, key, value)


def load_config(path: str | Path | None = None) -> Config:
    """Load a JSON config. With no path, config/default.json is used if it exists."""
    cfg = Config()
    if path is None:
        path = DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.exists() else None
    if path is None:
        return cfg
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for name, values in data.items():
        if not hasattr(cfg, name):
            raise KeyError(f"Unknown config section '{name}'")
        _apply(getattr(cfg, name), values, name)
    return cfg
