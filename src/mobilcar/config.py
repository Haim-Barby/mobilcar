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
    horizon_adaptive: bool = False  # v0.5: ALSO count as road what looks like the road just ahead
                                    # (any color). Off for the car: on the course videos it cost
                                    # 0.4% center detection on one video. The simulator turns it
                                    # on (sim.adaptive_horizon), for its grey asphalt.
    horizon_tol_v: int = 40         # ... within this brightness of the road just ahead
    horizon_tol_s: int = 45         # ... and within this saturation
    # v0.4 fixed crop: every frame is cut crop_margin_px above the trapezoid top
    crop_enabled: bool = True       # False = full 640x360 frame
    crop_margin_px: int = 12        # keep this many rows above the trapezoid top


@dataclass
class DetectorConfig:
    road_check: bool = True      # reject a light floor (not the dark mat) - the simulator turns it off
    road_v_max: int = 105        # the ROI is "road" if its median brightness is at most this ...
    road_check_frac: float = 0.2  # check only the nearest 20% of the bird's-eye view
    road_s_min: int = 50         # ... or its median saturation (blue mat) is at least this
    white_v_min: int = 120       # HSV brightness above which a pixel may be "white paint"
    white_s_max: int = 70        # ... and saturation below this (used only if center_any_color is false)
    center_any_color: bool = True  # v0.5: a line is paint by contrast (thin, brighter than around it),
                                   # any color: white on the mat, yellow in the simulator
    tophat_size: int = 31        # paint lines are thinner than this (bird's-eye pixels)
    tophat_min: int = 50         # a line pixel is at least this much brighter than its surroundings
    curb_requires_contrast: bool = False  # use for bright paint on simulator turf
    curb_s_min: int = 90         # red / yellow curb pixels: saturation above this
    curb_v_min: int = 90         # ... and brightness above this
    min_blob_area: int = 25      # ignore smaller blobs (noise), bird's-eye pixels
    dash_max_length_px: float = 140     # a dash is shorter than this (bird's-eye pixels)
    dash_max_width_frac: float = 0.20   # a dash is narrower than this x bird width
    dash_max_angle_deg: float = 60.0    # a dash points "ahead": at most this far from vertical
    line_max_thickness_px: float = 25.0  # paint lines are thinner (area / length) than this
    solid_min_length_px: float = 170    # a solid edge line is longer than this (bird's-eye pixels)
    solid_max_angle_deg: float = 65.0   # ignore horizontal/cross-road markings (start/stop lines)
    center_gate_px: int = 60     # dashes farther than this from the expected center are ignored
    dashed_center: bool = True   # True: white dashes are the lane center (real mat); False: dashes are lane boundaries (sim)
    solid_center: bool = True    # v0.5: a solid line where the center is expected is the center line
    yellow_divider: bool = False  # True (sim): yellow paint is unambiguously the left lane divider (never right edge)
    edge_side_from_car: bool = True  # v0.6: with no dashes, an edge's side (left / right) is taken
                                     # relative to the car, not to the previous center estimate
    boundary_min_span_px: float = 85.0   # minimum vertical span (bird px) of a chained lane boundary
    boundary_memory_frames: int = 8      # frames to keep a boundary's left/right identity during occlusion
    boundary_match_px: float = 65.0      # max lateral distance (bird px) to match a boundary to its previous fit
    single_edge_ambiguity_px: float = 0.0  # reject an unanchored lone boundary within this px of car center (0 = off)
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
    curve_use_inner_lane: bool = False  # on a left curve (when in right lane) shift into the adjacent
                                        # left lane if its outer white boundary is detected (enabled in sim)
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
    resume_frames: int = 5           # REQ-26: after a stop, this many frames in a row with the
                                     # center line or both edges before driving again
    start_creep_speed: float = 0.0   # v0.6: before ANY line was seen since the start, drive straight
    start_creep_s: float = 2.0       # at this Speed for at most this long (off for the car: 0;
                                     # the simulator starts the car on a checkered start line)
    lost_creep_speed: float = 0.0    # after a line-lost stop, creep straight at this Speed until a lane is seen (0 = stay stopped, enabled in sim)
    # --- obstacle avoidance (bird's-eye pixels, seconds, Speed %) ---
    avoidance_enabled: bool = False        # enabled in simulator profile first
    vehicle_width_px: float = 90.0         # calibrated vehicle width in bird's-eye pixels
    vehicle_length_px: float = 130.0       # calibrated vehicle length in bird's-eye pixels
    obstacle_safety_margin_px: float = 15.0  # lateral safety margin per side (bird's-eye pixels)
    avoid_speed_max: float = 35.0          # max Speed % during an avoidance maneuver
    avoid_detect_dist_px: float = 540.0    # max distance ahead (bird's-eye px) to react to an obstacle
    avoid_stop_dist_px: float = 150.0      # minimum distance ahead (bird's-eye px) for safe stop
    avoid_max_lateral_slope: float = 0.65  # max |dx / dy| entry slope steerable at avoid_speed_max
    avoid_rear_clear_s: float = 0.8        # hold lateral offset after obstacle exits bottom so rear clears (s)
    avoid_return_s: float = 1.0            # gradual return duration back to original lane center (s)


@dataclass
class ObstacleConfig:
    """Camera-space obstacle (cone) detection and ground-plane projection parameters."""
    enabled: bool = False            # enabled in simulator profile first
    h_low_max: int = 15              # OpenCV HSV hue upper bound for orange-red cones (0..179); excludes yellow-orange paint
    h_high_min: int = 170            # OpenCV HSV hue lower bound for red wrap-around (0..179)
    s_min: int = 95                  # minimum HSV saturation (0..255); rejects white paint and shadows
    v_min: int = 65                  # minimum HSV brightness (0..255); rejects dark shadows
    min_area_px: int = 40            # minimum connected component area (camera px^2)
    min_height_px: int = 8           # minimum bounding box height (camera px)
    max_aspect_ratio: float = 2.5    # max width/height in camera frame; rejects flat road stripes
    min_width_bird_px: float = 12.0  # minimum projected base width (bird's-eye px)
    max_width_bird_px: float = 180.0  # maximum projected base width (bird's-eye px)
    confirm_frames: int = 2          # consecutive frames required to confirm an obstacle
    match_dist_bird_px: float = 45.0  # max bird's-eye distance (px) to match tracks across frames
    track_memory_frames: int = 2     # frames to tolerate a brief single-frame dropout


@dataclass
class CarConfig:
    """UDP protocol values from the starter code (beginner_car_control.py)."""
    ip: str = "172.16.11.1"
    port: int = 23458
    send_rate_hz: float = 20      # heartbeat, like the starter code
    watchdog_s: float = 0.3       # REQ-23: no new frame OR no new command for this long -> Speed 0
    steering_min_byte: int = 0x40  # Wheel 0%  (full left)
    steering_max_byte: int = 0xC0  # Wheel 100% (full right)
    throttle_stop_byte: int = 0x80  # Speed 0%
    throttle_max_byte: int = 0x96   # Speed 100% (TUNE ON THE REAL CAR, start low)


@dataclass
class SimConfig:
    """Donkey Car Simulator (REQ-17). Camera numbers are a first guess: match
    them to the real car's camera (low, wide) on a course video frame."""
    host: str = "127.0.0.1"
    port: int = 9091
    scene: str = "generated_road"   # a new random road on every load (unseen-track tests)
    exe_path: str = ""              # path to donkey_sim; "" = start the simulator yourself
    connect_timeout_s: float = 60.0  # wait this long for the simulator to answer
    frame_timeout_s: float = 2.0    # no frame for this long = stream "dropped" (REQ-24)
    img_w: int = 320                # camera image size sent by the sim; the pipeline resizes it to
    img_h: int = 180                # 640x360. Half size renders and transfers much faster.
    # Forward camera, compared with straight sections of 2026110811270800.mp4.
    fov: float = 72                 # vertical field of view in degrees
    cam_offset_y: float = 0.35      # clears the body at the bottom of the FPV frame
    cam_offset_z: float = 1.3       # forward of the bumper
    cam_rot_x: float = 1.0          # slight downward pitch
    crop_enabled: bool = False      # show and record the full onboard view
    steering_sign: float = 1.0      # +1: Wheel > 50 % turns right in the sim
    steering_scale: float = 0.6     # sim steering at Wheel 0 / 100 % - TUNE (best so far, see
                                    # SIMULATOR.md 4.6: 0.4 cannot turn in curves, 1.0 swings)
    throttle_max: float = 0.15      # sim throttle at Speed 100 % (sim throttle is 0..1) - TUNE
    min_lap_s: float = 3.0          # ignore start-line contacts closer than this (not a lap)
    recolor_yellow: bool = False    # keep yellow divider color so the detector never confuses it with white road edges
    dash_center: bool = False       # the yellow stripe divides lanes; keep it solid so it can be
                                    # paired with the road edge to find the driven lane's center
    horizon_auto: bool = False      # camera is fixed; color changes must not cut off far lane lines
    adaptive_horizon: bool = True   # sim runs set roi.horizon_adaptive (grey asphalt is not the mat)
    road_check: bool = False        # sim runs set detector.road_check: the sim road is not the dark
                                    # mat (tan, grey or pinkish; generated_track changes it per load)
    paint_v_min: int = 210          # sim runs set detector.white_v_min: all sim paint is white
    white_only: bool = True         # (V >= 220) after the recolor; sunlit patches between tree
                                    # shadows are "brighter than around" but less bright
    start_creep_speed: float = 20.0  # sim runs set controller.start_creep_speed / _s
    start_creep_s: float = 3.0
    lane_scale: float = 2.20        # projects the full 2-lane Warren road (both white edges + yellow center) into BEV
    curve_use_inner_lane: bool = True  # shift into adjacent left lane on left curves (disable on narrow walled tracks)
    roi_top_gap: float = 0.035      # keep the far edge of the ROI just below the sim horizon
    lookahead_far_frac: float = 0.96  # plan using the road farther ahead than the car-camera default
    vp_x: float = 0.5               # normalized vanishing point in the onboard frame
    vp_y: float = 0.488
    quality_args: str = "-screen-quality Fastest"   # simulator started by run.py (exe_path):
                                    # low graphics quality = no soft shadows, 7x faster on a CPU


@dataclass
class OverlayConfig:
    show_birdseye: bool = True    # small top-down debug view in the corner


@dataclass
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    roi: RoiConfig = field(default_factory=RoiConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    car: CarConfig = field(default_factory=CarConfig)
    sim: SimConfig = field(default_factory=SimConfig)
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
