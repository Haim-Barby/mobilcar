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
    live_fps: float = 25.0          # frame rate written to the live videos


@dataclass
class RoiConfig:
    """Trapezoid of the road ahead (REQ-03). Values are fractions of the frame
    width / height. x values may be <0 or >1 so the bottom edge can reach
    outside the frame (the road is wider than the camera view near the car)."""
    top_y: float = 0.58
    bottom_y: float = 1.0
    top_left_x: float = 0.378
    top_right_x: float = 0.622
    bottom_left_x: float = -0.4
    bottom_right_x: float = 1.4
    bird_width: int = 320   # size of the bird's-eye (top-down) image, pixels
    bird_height: int = 720  # tall: covers the near AND the far road
    horizon_auto: bool = True       # find where the road ends in each frame and ignore what is above
    horizon_road_frac: float = 0.12  # a row is "road" if at least this fraction of it looks like the road
    horizon_run_rows: int = 20      # this many non-road rows in a row = the road has ended
    horizon_margin_px: int = 2      # keep a few rows above the found horizon
    horizon_adaptive: bool = False  # count as road what matches the road just ahead (any color)
    horizon_tol_v: int = 40
    horizon_tol_s: int = 45
    crop_enabled: bool = True       # cut every frame at the fixed crop row
    crop_margin_px: int = 12        # keep this many rows above the trapezoid top


@dataclass
class DetectorConfig:
    """Lane detector parameters. Supports both light track with dark/colored
    lines (dark_lines=True) and dark/black track with bright lines (dark_lines=False).
    The dashed center line is always the primary cue, with solid edges as fallback."""
    # --- surface & paint masks ---
    dark_lines: bool = False       # True: dark/colored lines on white track; False: bright lines on dark track
    dark_line_v_max: int = 165     # max luminance for dark/colored marker lines (dark_lines=True)
    extend_along_borders: bool = False  # v0.7: continue the center path along a matched border past the last dash
    max_mask_blobs: int = 0        # if > 0 (dark_lines=True): reject noisy textured surfaces (e.g. carpet)
    road_check: bool = True        # reject a light floor when dark_lines=False
    road_v_max: int = 105          # dark road check: median brightness <= this ...
    road_check_frac: float = 0.2   # check only the nearest 20% of the bird's-eye view
    road_s_min: int = 50           # ... or median saturation (blue mat) >= this
    white_v_min: int = 120         # bright line brightness threshold (dark_lines=False)
    white_s_max: int = 70          # bright line max saturation (used only if center_any_color=False)
    center_any_color: bool = True  # bright line by contrast in any color (dark_lines=False)
    tophat_size: int = 31          # paint lines are thinner than this (bird's-eye pixels)
    tophat_min: int = 50           # minimum contrast against local background
    curb_requires_contrast: bool = False
    curb_s_min: int = 90           # red / yellow curb saturation (dark_lines=False)
    curb_v_min: int = 90           # red / yellow curb brightness (dark_lines=False)
    # --- blob & geometry filters ---
    min_blob_area: int = 25        # ignore smaller blobs (noise), bird's-eye pixels
    dash_max_length_px: float = 140.0    # a dash is shorter than this (bird's-eye pixels)
    dash_max_width_frac: float = 0.20    # a dash is narrower than this x bird width
    dash_max_angle_deg: float = 75.0     # max dash angle from vertical (degrees)
    line_max_thickness_px: float = 25.0  # paint lines are thinner (area / length) than this
    solid_min_length_px: float = 170.0   # a solid edge line is longer than this (bird's-eye pixels)
    solid_max_angle_deg: float = 75.0    # ignore horizontal cross-road lines
    # --- tracking & temporal memory ---
    center_gate_px: int = 60       # search gate around expected center path (bird's-eye pixels)
    boundary_memory_frames: int = 8      # frames to remember left/right border identity
    boundary_match_px: float = 65.0      # max distance (bird px) to match a border to its previous fit
    half_lane_px: int = 140        # REQ-06: distance edge line -> center line, bird's-eye pixels
    smoothing: float = 0.4         # 0 = no smoothing, 0.9 = very smooth
    memory_frames: int = 3         # reuse previous path for this many frames in a dash gap


@dataclass
class ControllerConfig:
    """Clean single-point Pure Pursuit + gentle PD steering, single unified
    look-ahead speed law, one simple line-lost / turn-continuation mechanism,
    and obstacle avoidance."""
    # --- steering (Pure Pursuit + gentle PD) ---
    lookahead_near_frac: float = 0.28     # Pure Pursuit lookahead on straights (fraction of bird height)
    curve_lookahead_reduction: float = 0.35  # fraction removed at full curve severity for crisp turn entry
    wheelbase_px: float = 80.0            # car wheelbase in bird's-eye pixels (Pure Pursuit L)
    steer_gain: float = 1.0               # multiplies Pure Pursuit steering angle
    max_steer_deg: float = 30.0           # steering angle that maps to Wheel 0% / 100%
    kp_offset: float = 0.10               # gentle P term on perpendicular lateral offset (Wheel % / px)
    kd_offset: float = 0.03               # gentle D term (damping) on lateral offset rate
    wheel_smoothing: float = 0.15         # 0..0.85 light EMA on Wheel % (0 = off; halved in sharp turns)
    max_wheel_rate_per_s: float = 0.0     # max Wheel % change per second (0 = unlimited)
    wheel_deadband: float = 1.5           # soft rescaled deadband around 50% (kills straight micro-jitter)
    steering_trim: float = 0.0            # fixed mechanical trim offset in Wheel % (+ = right, - = left)
    # --- curve look-ahead (far zone) ---
    lookahead_far_frac: float = 0.90      # curvature is measured up to here (fraction of bird height)
    curve_straight_deg: float = 8.0       # heading change ahead below this = STRAIGHT
    curve_sharp_deg: float = 32.0         # heading change ahead at/above this = full curve
    plan_smoothing: float = 0.35          # 0..1 EMA weight on curve estimate
    inner_hug_offset: float = 0.0         # 0 = stay on center line; >0 hugs inside edge in curves
    # --- speed planning (one unified law) ---
    speed_straight_max: float = 80.0      # Speed % on a long, fully visible straight
    speed_curve_min: float = 35.0         # Speed % in / just before a sharp curve
    brake_distance_frac: float = 0.80     # curve closer than this (x bird height) gets full slow-down
    min_visible_frac: float = 0.60        # full speed only if this much of the road ahead is visible
    slow_down: float = 0.35               # extra slow-down proportional to |Wheel - 50| (0 = off)
    accel_per_s: float = 50.0             # max Speed % rise per second
    decel_per_s: float = 250.0            # max Speed % drop per second (fast braking before turns)
    # --- line lost & simple turn continuation (REQ-10, REQ-11, REQ-22, REQ-26) ---
    lost_speed_factor: float = 0.5        # REQ-10: Speed x this when lost on a straight
    lost_timeout_base_s: float = 0.5      # REQ-11: timeout = base x (ref / speed)
    lost_timeout_ref_speed: float = 50.0
    lost_timeout_min_s: float = 0.25
    lost_timeout_max_s: float = 1.0
    resume_frames: int = 5                # REQ-26: consecutive confident frames needed after a full stop
    # --- latency compensation & dead reckoning (v0.7) ---
    # The camera picture is old (RTSP over WiFi) and the servo is slow: a command acts
    # latency_s after the frame it was computed from was taken. With latency_s > 0 the
    # path is moved to where the car WILL be when the command acts (the commands already
    # sent and not yet acted on, through a bicycle model), and steering aims from there:
    # earlier turn-in, earlier unwind at the turn exit.
    latency_s: float = 0.0                # camera frame -> wheels moving (s); 0 = off
    motion_px_s_per_pct: float = 3.0      # car speed in bird's-eye px/s per Speed % above the dead zone
    motion_dead_pct: float = 12.0         # Speed % below which the car does not move
    # The real lock at Wheel 0% / 100%, as a fraction of max_steer_deg (measured from the
    # recordings with tools/calibrate_motion.py; the real car turns less to the left).
    steer_left_scale: float = 1.0
    steer_right_scale: float = 1.0
    # true: Pure Pursuit maps the wanted steering angle to Wheel with that real lock, so
    # a sharp turn gets the Wheel it really needs (false: max_steer_deg on both sides)
    steer_map_real_lock: bool = False
    # v0.7: measure the real speed from the camera (odometry.SpeedMeter) and scale the
    # motion model (motion_px_s_per_pct) by measured / modelled; it changes run to run.
    # OFF in the real-car configs since 2026-12-08 11:15: on the white board it read 0..315
    # px/s at a constant 50 % (turning looks like speed), the scale went 0.4..2.7, and at
    # 1.77 the delay prediction released the steering in the top-right corner.
    measure_speed: bool = False
    measure_speed_tau_s: float = 3.0      # smoothing of the scale
    steer_center_deg: float = 0.0         # wheel angle at Wheel 50 (+ = right): servo not straight
    # v0.7b: the car's measured steering, [[Wheel %, wheel angle deg], ...] increasing
    # (None = a straight line from -lock to +lock). The controller then works in a
    # "linear wheel" (50 = really straight, 0 / 100 = the real lock on that side) and
    # only the command sent to the car goes through this curve. The real car (2026-12-08):
    # [[0,-9],[30,0],[50,2.5],[75,9],[100,20]]: weak left, straight around Wheel 30 %.
    steer_curve: list | None = None
    # v0.7b sharp turn: when the path within reach curves tighter than this fraction of
    # the car's real lock, steer at least what that curve needs (up to full lock) and keep
    # it until the path ahead of the car is no longer that sharp (0 = off)
    sharp_commit_frac: float = 0.0
    # v0.7d corner hold: once the car is at full lock in a sharp corner it saw on the
    # center line, keep the lock until the motion model says it has turned through the
    # corner. Mid-corner the camera looks across the corner at the floor past the board's
    # edge; the cues it finds there (lost / one edge / edges / memory / a "center" on the
    # board edge) released the lock or steered outward (run 2026-12-08 11:39, all
    # four failed corners). A center line that wants more turn is still followed.
    corner_hold: bool = False
    corner_hold_min_deg: float = 40.0     # a curve at least this sharp (and severity >= 0.8) arms it
    corner_hold_lock_frac: float = 0.8    # ... while the wheel is this close to the lock (0..1)
    corner_hold_max_deg: float = 95.0     # never hold for more than this much turning
    corner_hold_max_s: float = 3.0        # nor longer than this
    corner_hold_reverse_deg: float = 45.0 # a sharp curve the other way seen this sharp ends it (S)
    # v0.13 (run 2026-12-08 16:40, the U after the S, 43.8-47.0 s: the wheel averaged -10 deg
    # of the -16.3 deg lock and the car left the board on the outside). While the planner
    # still sees a sharp curve the hold's way close ahead, the hold keeps FULL lock: no
    # following an easing Pure Pursuit, no "straight exit" (it read the first 0.13 of the
    # line as straight with -54 deg 0.20 ahead), and the 95 deg / 3 s caps do not apply (the U
    # is 180 deg). The car's lock (15 cm radius) is wider than the U (~14.5 cm): full lock
    # is the only command that can make it.
    corner_hold_keep_sharp: bool = False
    corner_hold_keep_dist: float = 0.30   # the sharp curve must start within this fraction of bird height
    corner_hold_keep_max_s: float = 6.0   # safety caps while kept
    corner_hold_keep_max_deg: float = 220.0
    # v0.14 inside_commit (runs 16:59 / 17:01, demo15): a sharp curve (severity >= 0.8,
    # >= inside_commit_min_deg) starts within inside_commit_dist ahead on a measured center line
    # and the car is on its INSIDE (the line lies toward the curve's outside). Then Pure Pursuit
    # must not first steer back out to the line: lane_keep neither zeroes the turn-in nor pulls
    # outward, the offset term is off, and the wheel is at least a fraction of the lock the
    # curve's way: lock_min, growing to 1.0 with the angle (min_deg -> full_deg) AND the
    # distance (dist -> full_dist). 0 = off. 16:59: the wheel stayed right 0.6 s with the U
    # 100 px ahead (U after the S) and left 1.2 s with a +150 deg lobe ahead (inner lobe).
    inside_commit_min_deg: float = 0.0
    inside_commit_full_deg: float = 90.0
    inside_commit_dist: float = 0.30
    inside_commit_full_dist: float = 0.15
    inside_commit_lock_min: float = 0.5
    inside_commit_min_inside_px: float = 0.0   # the line at least this far toward the outside
    corner_exit_confirm_frames: int = 0   # consecutive near straight center measurements; 0 disables early release
    sharp_reach_s: float = 0.9            # how far ahead (seconds of driving) a sharp curve counts
    # v0.8 S-switch (run 2026-12-08 12:01, the U-turn after the hump failed 3/3): the
    # planner saw the sharp curve the other way 1.3-1.6 s early, but Pure Pursuit kept the
    # old lock because the car ran wide of the line and the look-ahead point was still on
    # the old side. When that curve is close, the wheel is still the other way and the car
    # is on the curve's inside, steer to the new lock at once (and end a corner hold).
    s_switch: bool = False
    s_switch_min_deg: float = 25.0        # the curve ahead at least this sharp ...
    s_switch_min_sev: float = 0.8         # ... with at least this severity ...
    s_switch_max_dist: float = 0.20       # ... starting within this fraction of bird height
    s_switch_min_dev: float = 20.0        # the last wheel at least this far (linear %) the other way
    s_switch_inside_tol_px: float = 15.0  # car on the curve's inside, or at most this far outside
    s_switch_hits: int = 3                # seen in at least this many ...
    s_switch_window: int = 5              # ... of the last frames (the curve estimate is noisy)
    s_switch_release_s: float = 0.4       # let go when the curve was not seen for this long
    s_switch_max_s: float = 2.0           # and never force for longer than this
    s_switch_lock_frac: float = 1.0       # how far toward the new lock (1 = full lock)
    # v0.12 (replays of 14:21 / 14:36 on the calibrated car): the switch starts only when
    # the line near the car already heads to the new turn's outside by this much (pp_heading
    # * dir <= -this). U after the S: heading +22..+28 deg at the switch (right); S dip 14:21
    # and inner lobe 14:36: +1..+4 / ~0 deg, line parallel 36-42 px aside (wrong: the cut).
    # Replaces the v0.10/v0.11 release after the start (0 = off).
    s_switch_need_heading_deg: float = 0.0
    # v0.9 (run 12:45, the U-turn after the hump failed 2/2 again): the switch fired in time
    # (0.1 s after the curve showed), but the 150 %/s wheel rate limit took ~0.7 s more to
    # swing 100 -> 0, so the real lock came ~1.3 s after the curve was seen.
    s_switch_min_dist: float = 0.0        # the curve must START at least this far ahead to
                                          # trigger (run 12:45 71.0 s: a false -25 deg at 0.02-0.04
                                          # in the middle of the hump's right turn; real 0.13-0.16)
    s_switch_snap: bool = False           # go to the new lock in one step (no wheel rate limit)
    s_switch_snap_max_dist: float = 0.16  # snap and pause only when the new curve starts this close
                                          # (run 12:45: the U-turn 0.13-0.16; the hump entry 0.18-0.19,
                                          # a wider arc that the car made with the slow switch)
    s_switch_snap_frames: int = 3         # ... and seen on this many frames IN A ROW (run 12:01
                                          # 19.65 s: -31, +20, -14, -26, -40 inside a right turn
                                          # armed the switch with 3 of 5; that must not snap)
    s_switch_snap_veto_deg: float = 60.0  # no snap while the center line showed a curve the OLD
    s_switch_snap_veto_s: float = 0.5     # way this sharp in the last this long: the old corner is
                                          # not over (run 12:01 19.65 s mid-hump: 95 deg; the real
                                          # S-switches in runs 11:50 / 12:01 / 12:45: <= 47 deg)
    s_switch_pause_s: float = 0.0         # Speed 0 this long when the switch fires, so the wheels
                                          # swing to the new lock while the car stands (the car
                                          # has no slow range: below ~45 % it does not move)
    # v0.8 calm straights (run 12:01: growing zig-zag 7->77->23->100->0 on a straight; a
    # 2 cm offset gave 40 % wheel with a 92 px look-ahead and the 0.55 s delay). On a
    # straight, aim this far ahead and cap the wheel at 50 +- this; both blend back to the
    # normal values as a curve comes near (0 = off).
    # v0.10 lane keeping (run 2026-12-08 14:21, the S "8": in the dip's right U-turn the line
    # drifted 113 -> 7 px, i.e. ~14 cm to the car's outside, while the wheel stayed 76-100 %
    # right: inside a bend the offset was ignored when the line was on the bend's outside,
    # the turn-in boosts pushed inward and the corner hold forced lock; the car cut inside,
    # lost the line and took a far line across the board). Beyond this offset (bird px at the
    # car, after latency) the line pulls the car back even in a curve: the offset counts,
    # the turn-in boosts are dropped, and no corner hold / S-switch lock is forced (0 = off).
    lane_keep_tol_px: float = 0.0
    lane_keep_gain: float = 0.6           # extra wheel % per px beyond the tolerance
    lane_keep_force_tol_px: float = 0.0   # the corner hold / S-switch lock is not forced while the
                                          # line is farther than this on the turn's outside (0 = use
                                          # lane_keep_tol_px). Run 14:21 dip entry: -41 (wrong lock);
                                          # the U-turn snaps in runs 12:01 / 12:45: -18..-30 (right)
    # v0.11 (run 2026-12-08 14:36, demo12): in the U-lobes the line sat 30-50 px on the lock's
    # outside, right at lane_keep_force_tol_px, so the lock let go and came back every few
    # frames (wheel 100 -> 0 -> 100 in the inner lobe; in the U after it full RIGHT in a
    # left U at 23.25 s, and the car left the board).
    # (1) The car already turned into the turn: the line is near the car (lateral offset at
    # the car within lane_keep_into_lat_px on the outside) and heads to the turn's outside by
    # >= lane_keep_into_deg. Then a release only eases the lock: the wheel keeps at least
    # lane_keep_into_min_lock of the lock toward the turn (run 14:36 U: lat +12..+33, heading
    # +28..+51; the cases where letting go was right, the inner lobe and run 14:21's dip,
    # had heading -11..+5 while lat < 35, and lat 57+ when the heading turned) (0 = off).
    lane_keep_into_deg: float = 0.0
    lane_keep_into_lat_px: float = 35.0
    lane_keep_into_min_lock: float = 0.5
    # (2) Hysteresis: let go after this many frames beyond lane_keep_force_tol_px, take the
    # lock again only after as many frames within lane_keep_reengage_px (1 / 0 = v0.10:
    # every frame, the same tolerance)
    lane_keep_release_frames: int = 1
    lane_keep_reengage_px: float = 0.0
    s_switch_resnap_unlimited: bool = True  # False: after a release the lock comes back through
                                            # the wheel rate limit, not in one step
    # (3) No new S-switch pause within this long of the last one (run 14:36: 16.08 and 17.91 s),
    # and (when > 0) none when the wheels already stand at the new lock
    s_switch_pause_cooldown_s: float = 0.0
    # v0.15 S-exit slow (demo4, run 22:48): out of the dip the car runs wide in the left U
    # even at full lock, at Speed 50 (the floor: < ~45 % it does not move). So pulse the
    # throttle (Speed / 0) from the end of a long hold at one lock until the opposite
    # sharp turn is over. Decided on the car's Wheel % (the one sent / in commands.csv).
    s_exit_slow: bool = False
    s_exit_strong_dev: float = 35.0       # |Wheel - 50| at least this = "at lock"
    s_exit_min_hold_s: float = 1.2        # a hold at least this long arms it when it ends
    s_exit_from_dir: int = 0              # only after a hold this way (+1 right, -1 left, 0 both);
                                          # demo4: +1 (the dip is the track's only right turn, and
                                          # the left lock is the weak one: 30 cm circle vs 24 cm)
    s_exit_window_s: float = 2.0          # pulse this long waiting for the opposite turn
    s_exit_tail_s: float = 0.5            # and this long after the opposite turn lets go
    s_exit_max_s: float = 6.0             # never pulse longer than this in a row
    s_exit_duty: float = 0.5              # share of each period at Speed (rest at 0)
    s_exit_period_s: float = 0.3
    # v0.16 (run 23:01): use the median of the last this many plans (the far reading flickers
    # +36/-9/+25/-9 deg frame to frame); 0 or 1 = off. At ~4 bird px per frame 5 frames is 0.2 s.
    plan_median_frames: int = 0
    # v2.0 ff_steer (run 23:20): replaces pure pursuit in bird px. Works in ground metres (the
    # bird view is stretched ~1.45x forward and squeezed at the sides): pursuit of the line
    # ff_pursuit_m ahead of the rear axle, from where the car is now (the camera is ~0.5 s old;
    # motion predicted with the measured locks and pace). The old bird-px pursuit looked only
    # ~6-8 cm ahead on the ground, so a 3-4 cm offset meant full lock, and before every turn that
    # followed a turn it steered back to the line, the wrong way (runs 12:01-23:20).
    # No track-specific rules (no hold, no S-switch, no lane_keep).
    ff_steer: bool = False
    # bird px -> metres (x fwd, y left from the rear axle): cubic fits of tools/bird_ground_fit.py
    # (same numbers as lap.ground_fwd / ground_left); [] = linear with the two scales below
    ff_ground_fwd: list = field(default_factory=list)
    ff_ground_left: list = field(default_factory=list)
    ff_px_per_m_side: float = 1100.0
    ff_px_per_m_fwd: float = 1590.0
    ff_bottom_ahead_m: float = 0.044
    ff_wheelbase_m: float = 0.044
    ff_lock_left_deg: float = 16.3        # old car, measured on the floor (taped circles) before the 2026-12-09 swap (calibration/mine, since deleted)
    ff_lock_right_deg: float = 20.1
    ff_mps_at_50: float = 0.075           # measured lap pace at Speed 50 % (run 22:03)
    ff_dead_pct: float = 40.0             # no motion at or below this Speed %
    ff_pursuit_m: float = 0.12            # short aim along the line: holds a tight turn to its end
    ff_pursuit_long_m: float = 0.24       # long aim: on straights (calm), and turns in early; with a turn
                                          # in view the one turning more toward it is used
    ff_window_m: float = 0.05             # curvature of the line ahead is measured over this length
    ff_heading_smooth_m: float = 0.03     # heading smoothing along the line before curvature
    # never steer to the outside of a turn coming within ff_turn_ahead_m (curvature >=
    # ff_turn_frac of the lock), unless the car is beyond ff_inside_max_m (leaving the lane)
    ff_turn_frac: float = 0.25
    ff_turn_ahead_m: float = 0.20
    ff_turn_hold_s: float = 0.4           # a turn seen counts this long (far-end flicker)
    ff_inside_max_m: float = 0.035        # lane ~5 cm each side of the line, car ~1.4 cm half-width
    ff_inside_hyst_m: float = 0.01        # back from the edge only this much closer to the line
    ff_inside_check_m: float = 0.12       # ... where it starts, and this far from the car if it went on straight
    # speed: no speed-up until the line ahead is seen straight for ff_straight_confirm_s;
    # throttle pulses (slower than speed_curve_min) while a sharp turn is within reach
    ff_speed: bool = False
    ff_straight_kappa_frac: float = 0.15  # straight = no curvature above this fraction of the lock
    ff_straight_min_m: float = 0.16       # ... over at least this much visible line
    ff_straight_confirm_s: float = 0.3
    ff_sharp_kappa_frac: float = 0.75     # a sharp turn needs this fraction of the lock or more
    ff_sharp_reach_s: float = 2.0         # ... and slows the car if it is within this much driving
    ff_slow_duty: float = 0.5             # throttle on for this fraction of each period
    ff_slow_period_s: float = 0.4
    ff_slow_hold_s: float = 0.5           # keep slowing this long after the last sharp sighting
    straight_lookahead_px: float = 0.0
    straight_wheel_cap: float = 0.0
    # v0.8: a sharp curve must be seen on this many frames in a row to arm the corner hold
    corner_hold_arm_frames: int = 1
    # v0.8: drop a sideways jog at the far end of a straight center line (it bends 15-45
    # deg and comes back to the same heading within ~130 px: a board seam or a far piece
    # joined to the line, run 12:01 read it as "CURVE R 33-40 deg" on a straight)
    far_jog_trim: bool = False
    far_jog_min_s: float = 150.0          # only this far (px along the path) or farther
    far_jog_min_deg: float = 15.0
    far_jog_max_deg: float = 45.0
    far_jog_max_len: float = 130.0
    far_jog_return_deg: float = 10.0
    far_jog_straight_deg: float = 4.0     # the three segments before it agree this well
    far_jog_tail_px: float = 170.0        # only a jog that starts this close to the path's far end
    # v0.7b steering trim learned while driving straight: removes a constant offset
    # from the center line (servo not centered); %/s per px of offset (0 = off)
    trim_rate: float = 0.0
    trim_max: float = 12.0
    # v0.7: aim at least this many seconds of real driving ahead (speed from the motion
    # model x measured scale): a faster car looks farther, which keeps the delay stable
    lookahead_time_s: float = 0.0
    # Line lost: follow the last seen path by dead reckoning (same model) and leave the
    # turn along the path's last direction, instead of full lock until the timeout.
    lost_follow_path: bool = False
    lost_path_extend_px: float = 400.0    # straight extension past the end of the remembered path
    lost_turn_min_dev: float = 15.0       # |Wheel - 50| >= this counts as "turning" when line is lost
    lost_turn_speed: float = 0.0          # creep Speed % while lost in a turn (0 = use REQ-10 50% rule)
    lost_turn_timeout_s: float = 0.0      # max seconds to keep turning blindly when lost (0 = REQ-11 timeout)
    start_creep_speed: float = 0.0        # optional start creep before first line seen (0 = off)
    start_creep_s: float = 2.0
    # --- obstacle avoidance ---
    avoidance_enabled: bool = False
    vehicle_width_px: float = 90.0
    vehicle_length_px: float = 130.0
    obstacle_safety_margin_px: float = 15.0
    avoid_speed_max: float = 35.0
    avoid_detect_dist_px: float = 540.0
    avoid_stop_dist_px: float = 150.0
    avoid_max_lateral_slope: float = 0.65
    avoid_rear_clear_s: float = 0.8
    avoid_return_s: float = 1.0


@dataclass
class ObstacleConfig:
    """Camera-space obstacle detection and ground-plane projection parameters."""
    enabled: bool = False
    h_low_max: int = 15              # OpenCV HSV hue upper bound for orange-red cones
    h_high_min: int = 170            # OpenCV HSV hue lower bound for red wrap-around
    s_min: int = 95
    v_min: int = 65
    min_area_px: int = 40
    min_height_px: int = 8
    max_aspect_ratio: float = 2.5
    min_width_bird_px: float = 12.0
    max_width_bird_px: float = 180.0
    confirm_frames: int = 2
    match_dist_bird_px: float = 45.0
    track_memory_frames: int = 2
    any_color: bool = False          # True: also detect any-color solid 3D objects on a light track
    any_color_diff_min: int = 60
    any_color_open_px: int = 13
    any_color_min_fill: float = 0.45
    horizon_ignore_px: int = 6


@dataclass
class CarConfig:
    """UDP protocol values from the starter code (beginner_car_control.py)."""
    ip: str = "172.16.11.1"
    port: int = 23458
    send_rate_hz: float = 20
    watchdog_s: float = 0.3          # REQ-23: no new frame OR no new command for this long -> Speed 0
    steering_min_byte: int = 0x40    # Wheel 0%  (full left)
    steering_max_byte: int = 0xC0    # Wheel 100% (full right)
    # v0.7b: the byte at which the car really drives straight (None = the middle of
    # min / max). Set it and the controller derives the steering curve from the bytes
    # (derive_steer_curve); an explicit controller.steer_curve wins. The real-car configs
    # use the car's physical steering (2026-12-08, range 0x20..0xC0, tools/turn_circle_test.py):
    # 13 cm radius at full lock both sides (~19 deg with a 4.4 cm = 47 bird px wheelbase),
    # straight ~0x75 (calibrate_motion) - the earlier ~0x66 was wrong.
    steering_center_byte: int | None = None
    throttle_stop_byte: int = 0x80   # Speed 0%
    throttle_max_byte: int = 0x96    # Speed 100% (TUNE ON THE REAL CAR)
    # v3.0: "linear" = the bytes above (Wheel/Speed % of this project); "asg4" = ASG4_OOP's CommandMap
    # (app/real/config.py, measured on the same car model and driven on the real board): Wheel 50 = 0x80,
    # right up to 0x80+asg_steer_right_max, the last (1-knee) of the wheel ramps on to the saturation
    # (0x80+96 right, 0x80-127 left); Speed > 0 = 0x80 + deadzone + Speed% x (max - deadzone).
    # The asg engine (config section "asg") speaks these units, so it needs command_map "asg4".
    command_map: str = "linear"
    asg_steer_trim: int = 0
    asg_steer_right_max: int = 61
    asg_steer_left_max: int = 64
    asg_steer_right_sat: int = 96
    asg_steer_left_sat: int = 127
    asg_steer_ext_knee: float = 0.9
    asg_throttle_deadzone: int = 14
    asg_throttle_max: int = 38


@dataclass
class SimConfig:
    """Donkey Car Simulator connection settings."""
    host: str = "127.0.0.1"
    port: int = 9091
    scene: str = "generated_road"
    exe_path: str = ""
    connect_timeout_s: float = 60.0
    frame_timeout_s: float = 2.0
    img_w: int = 320
    img_h: int = 180
    fov: float = 72
    cam_offset_y: float = 0.35
    cam_offset_z: float = 1.3
    cam_rot_x: float = 1.0
    crop_enabled: bool = False
    steering_sign: float = 1.0
    steering_scale: float = 0.6
    throttle_max: float = 0.15
    min_lap_s: float = 3.0
    recolor_yellow: bool = False
    dash_center: bool = False
    horizon_auto: bool = False
    adaptive_horizon: bool = True
    road_check: bool = False
    paint_v_min: int = 210
    white_only: bool = True
    start_creep_speed: float = 20.0
    start_creep_s: float = 3.0
    lane_scale: float = 2.20
    curve_use_inner_lane: bool = False
    roi_top_gap: float = 0.035
    lookahead_far_frac: float = 0.96
    vp_x: float = 0.5
    vp_y: float = 0.488
    quality_args: str = "-screen-quality Fastest"


@dataclass
class StreamConfig:
    """Capture options (all OFF by default)."""
    low_delay: bool = False
    rtsp_transport: str = ""
    probesize: int = 32768
    analyzeduration_us: int = 0
    max_delay_us: int = 0
    extra_options: str = ""
    frozen_check: bool = False
    frozen_frames: int = 10
    frozen_diff: float = 0.05
    validate_frames: bool = False
    max_bad_frames: int = 30
    # v3.0 low-delay video (ASG4_OOP app/real/capture.py): "udp" = the car's own UDP video stream
    # (asked for on port 23459, H.264 fragments to udp_video_port, decoded by PyAV in a worker
    # process, newest frame only, frames > 150 ms late by the car clock dropped). Glass -> frame in
    # the loop ~0.17 s, vs ~0.51 s through RTSP + OpenCV, old car before the 2026-12-09 swap (calibration/mine, since deleted). "rtsp" = as before.
    source: str = "rtsp"
    udp_video_port: int = 1234
    udp_cmd_port: int = 23459
    udp_rcvbuf_kb: int = 512
    udp_first_frame_s: float = 5.0   # no UDP frame this long after the start -> RTSP (if udp_fallback_rtsp)
    udp_frame_timeout_s: float = 2.0  # a running UDP stream silent this long -> reconnect
    udp_fallback_rtsp: bool = True
    rtsp_latency_s: float = 0.55     # the controllers' delay after a fallback to RTSP


@dataclass
class TimingConfig:
    """Measurement only: never changes what the car is told to do."""
    enabled: bool = False
    csv: bool = True
    console_every_s: float = 0.0
    overlay: bool = False


@dataclass
class LiveConfig:
    """Lean live loop (all OFF by default)."""
    lean: bool = False
    record_queue: int = 128
    hide_birdseye: bool = True


@dataclass
class OverlayConfig:
    show_birdseye: bool = True


@dataclass
class LapConfig:
    """v1.0 lap controller (src/mobilcar/lap_controller.py). Off unless enabled.
    Geometry and car numbers are measured (ASG4_OOP camera of the old car, measured before the 2026-12-09 swap; calibration/mine, since deleted)."""
    enabled: bool = False
    latency_s: float = 0.53          # command -> acts, as the camera sees it (old car, measured before the 2026-12-09 swap; calibration/mine/delay.json, since deleted)
    px_per_m_side: float = 1100.0    # bird px per metre sideways
    px_per_m_fwd: float = 1590.0     # bird px per metre forward (the bird view is stretched 1.45x)
    bottom_ahead_m: float = 0.044    # bird bottom row, metres ahead of the rear axle
    # measured fisheye mapping, cubic in (x / W - 0.5, 1 - y / H) (tools/bird_ground_fit.py); [] = linear
    ground_fwd: list = field(default_factory=list)
    ground_left: list = field(default_factory=list)
    bird_x: list = field(default_factory=list)      # inverse, cubic in (fwd / 0.5, left / 0.2), for drawing
    bird_y: list = field(default_factory=list)
    wheelbase_m: float = 0.044
    speed: float = 50.0              # Speed % (the car barely moves below ~45 %)
    dead_pct: float = 40.0           # model: no motion at or below this Speed %
    mps_at_speed: float = 0.125      # m/s at `speed` on the board
    measured_cue_priority: bool = False  # measured dashes, paired edges, identified single edge, then memory
    visual_motion: bool = False       # track ground features to register path history and estimate speed
    plan_lock_scale: float = 0.92    # the planner counts on this share of each lock (the locks are known to
                                     # +-0.5 deg only); its full lock is still sent as the full lock
    max_lock_frac: float = 1.0       # <1: the wheel never goes to the lock; plans and sends at most this share
                                     # of each lock, through the measured curve (no stretching to the full lock)
    wheel_rate_deg_s: float = 0.0    # >0: the wheel angle changes at most this fast (no lock-to-lock jumps)
    # v1.2 (demo13): hold the turn direction, slow down in sharp turns
    turn_hold: bool = False          # hold the turn direction: once the planner turns to a side, the wheel stays on
                                     # that side (any angle on it, or straight) until the planner has wanted the
                                     # other side / straight for turn_hold_frames frames in a row
    turn_hold_enter_deg: float = 6.0      # the planner's wheel angle that counts as turning to a side
    turn_hold_straight_deg: float = 2.0   # under this counts as straight (release)
    turn_hold_frames: int = 4        # consecutive frames needed to release or to switch sides
    corner_slow: bool = False        # slower in sharp turns
    corner_slow_deg: float = 10.0    # ... while the wheel is turned at least this much
    corner_speed: float = 50.0       # Speed % while slowing (the car barely moves below ~45 %)
    corner_duty: float = 1.0         # <1: pulse in the turn: corner_speed for this share of each period, else 0
    pulse_period_s: float = 0.25
    corner_mps: float = 0.0          # >0: the car's real speed (m/s) in the slow turn (pulses are slower than
                                     # duty x speed: the car accelerates each time); 0 = duty x mps_at_speed
    angle_steps: int = 15            # wheel-angle grid size (left lock .. right lock)
    horizon_s: float = 3.6           # rollout length (counted only along the seen line)
    stage_s: list = field(default_factory=lambda: [0.2, 0.6, 1.4])   # rollout stage boundaries, s
    stage_steps: list = field(default_factory=lambda: [9, 7, 5])     # grid sizes of the later stages
    extend_weight: float = 0.0       # weight of rollout steps past the seen line's length (on its extension)
    extend_m: float = 0.10           # extension past the end of the seen line ...
    extend_k_max: float = 12.0       # ... at the curvature of its last 6 cm, at most this (1/m); 0 = straight
    eval_point_frac: float = 0.5     # which point of the car must follow the line (0 = rear axle, 1 = front)
    center_weight: float = 0.0       # cost per m^2 off the target line (anywhere)
    track_m: float = 0.027           # wheel track (left to right wheel)
    wheel_margin_m: float = 0.0      # a wheel closer than this to the edge line costs edge_weight
    peak_weight: float = 30.0        # cost per m^2 of the deepest wheel penetration of the rollout (worst moment)
    edge_weight: float = 30.0        # cost per m^2 of a wheel past (half_lane_m - wheel_margin_m)
    change_weight: float = 1.0       # cost of changing the wheel from the last command
    second_change_weight: float = 0.0
    metric_edge_offset: bool = True  # one edge line seen: centre = edge shifted by half_lane_m (metres)
    accumulate: bool = False         # keep the remembered line beyond the end of a shorter new one
    accumulate_join_m: float = 0.015
    accumulate_max_m: float = 0.8
    robust_s: float = 0.6            # >0: the line = median of the lines seen in the last robust_s seconds that
                                     # agree near the car (odometry frame): one bad frame is outvoted, and the
                                     # longest agreeing line gives the reach
    robust_gate_m: float = 0.015
    edge_alternatives: bool = True   # a line that does not continue the remembered one (at the start: the car's
                                     # own straight-ahead line) -> try each edge line as the left / right edge
    dash_trust_m: float = 0.12       # >0: the dashed centre line is used only this far; past it the centre
                                     # comes from the edge lines (offset half a lane, metres): far dashes are faint
                                     # and the detector mixes in edge pieces (sim: 4-7 cm off past 0.2 m)
    edge_extend: bool = True         # continue a short centre line with a longer edge line (shifted)
    edge_join_m: float = 0.02        # ... if they meet within this at the centre line's end
    edge_reinterpret: bool = True    # one line seen: left edge / right edge / centre, whichever continues the memory
    half_lane_m: float = 0.048       # centre to edge line (learned from frames with both edges)
    jump_m: float = 0.03             # a new line whose near part is farther than this from the remembered one is refused
    jump_check_m: float = 0.10       # how much of the new line's near part is compared
    memory_s: float = 1.5            # line lost: follow the remembered line this long, then stop
    resume_frames: int = 3


@dataclass
class AsgConfig:
    """v3.0 engine: the ASG4_OOP perception + control stack (vendor/asg4, commit in vendor/asg4/VENDORED.md):
    detector (paper polarity, dash chain, solid-line guard) -> alpha-beta filter -> edge tracker (holds the
    turn through dropouts) -> image-space PD with the command-history delay compensation, inward cap
    (keeps the car near the lane centre before a bend instead of on the inner line) and lock throttle floor.
    Off unless enabled. Speed / Wheel are in ASG4 units: set car.command_map "asg4"."""
    enabled: bool = False
    config: str = "vendor/asg4/app/control/config/tuned_real_comp_crawl_s14z.yaml"  # relative to the repo root
    pd: dict = field(default_factory=dict)          # PDImageConfig overrides (e.g. v_max, v_min)
    edge_track: dict = field(default_factory=dict)  # EdgeTrackConfig overrides
    detector: dict = field(default_factory=dict)    # DetectorConfig overrides
    # Surface (2026-12-13, tools/surface_trials.py): what the detector is shown. The overlay and the visual gyro keep
    # the real picture. "" = the camera picture (bit for bit as before).
    #   "invert": 255 - BGR. A black road with white / yellow / orange lines then reads as the white paper board with
    #             dark / blue ink, so the tuned paper path (dash chain, solid-line guard, paper guard, S14z) runs as is.
    #   "red":    the red channel as a grey picture. Pink paper is bright in red (R ~205), black and blue marker are
    #             dark (R 30-80). Not used: a wood floor is nearly as bright as pink in red (R 150-175), so the paper
    #             guard would take the floor for board.
    #   "wb":     white balance on the board (asg_engine.BoardBalance): gains from the board colour in the lowest
    #             quarter of the first wb_frames frames make the board white; the floor keeps its own colour (wood
    #             stays warm), black ink stays black, blue ink stays blue. The pink board demo (22) uses this.
    view: str = ""
    wb_frames: int = 8
    selector: dict = field(default_factory=dict)    # SelectorConfig overrides
    comp_car: str = "real"                          # car profile of the delay model (app/sim/config/car_<name>.yaml)
    latency_s: float = 0.0                          # > 0: the delay model's latency (else the profile's, 0.18 s)
    start_speed_s: float = 0.0                      # > 0: the speed ramps up from v_min over this long at the start
    # v3.0 outside line (this project, on top of ASG4): before and through a sharp bend the target line is
    # moved toward the bend's OUTSIDE by up to outside_max lane widths (centre-to-edge units), ramping with
    # |e_far| from outside_ef_lo to outside_ef_hi, at most outside_rate lane widths / s. Why: the corner
    # after the S turns 174 deg in 0.45 m (centre radius ~0.15 m = the car's full-lock radius); entered on
    # the inside line (demo9 0:33, sim) even full lock drifts out of the lane; from the outside it fits.
    # v3.0 straight speed (demo10 / demo11): while the road ahead reads straight (|e_far|, |e_near| and the
    # curvature at near / mid / far rows under the limits, lane trusted) for straight_confirm_s, the speed is
    # straight_speed (ramped up at straight_ramp_per_s); the first frame that is not straight drops back to the
    # PD's bend speed at once, with a brake (Speed 0) of brake_s if the speed falls by more than brake_drop.
    straight_speed: float = 0.0                     # 0 = off (the PD's own speed law only)
    straight_ef: float = 0.35
    straight_e: float = 0.35
    straight_kappa: float = 99.0                    # |curvature x lane width| at near / mid rows (99 = off)
    straight_confirm_s: float = 0.25
    straight_ramp_per_s: float = 60.0
    brake_s: float = 0.0
    brake_drop: float = 12.0
    outside_max: float = 0.0                        # for LEFT bends (the car's weaker lock: 16.8 vs 19.5 deg)
    outside_max_right: float = -1.0                 # for right bends; < 0 = the same as outside_max
    outside_ef_lo: float = 0.6
    outside_ef_hi: float = 1.6
    outside_rate: float = 2.0
    # v5.0 left-turn speed cap (demo14): while the PD's far point is well into a LEFT turn (e_far <= left_cap_ef,
    # lane widths, - = left) and the car is moving, the speed is at most left_cap_speed (ASG4 %). Why: the left
    # lock is the weak side (~16.3 deg vs 19.5 right); the lock was measured at 16 %, and at the lock floor's
    # 28 % the car likely slips wider. Applied last (after turn clamp / straight speed / start ramp), and the
    # capped speed is what the delay model replays. If the real car stalls at full lock, raise the cap (18).
    left_cap_speed: float = 0.0                     # 0 = off
    left_cap_ef: float = -0.4
    # v6.1 spin guard (demo11): if the sent wheel has stayed on one side (|wheel - 50| >= lock_guard_release)
    # for more than lock_guard_s without coming back, the wheel is eased to 50 +- lock_guard_wheel on that
    # side until the engine's own wheel comes back under the release threshold (or crosses to the other side).
    # Why: run 20:41 the car circled 8-13 s at full right (tracking a real right-curving line + HOLD bursts);
    # the longest real turns on the track were 2.2 s right / 3.5 s left; open-loop replays of runs 19:55 /
    # 20:17 / 20:41 with 4.5 s and release 35: it fires only in the 20:41 spins. Only the current command's duration,
    # no knowledge of the track. 0 = off.
    lock_guard_s: float = 0.0
    lock_guard_release: float = 35.0
    lock_guard_wheel: float = 15.0
    # v7.0 (demo12): dips back under the release threshold no longer than lock_guard_gap_s do not restart the
    # count (run 20:58: an 8 s right spin was never eased because single frames at 74 / 80 / 20 % reset it).
    lock_guard_gap_s: float = 0.0
    # v7.0 HOLD flip guard (demo12): when the edge tracker goes to HOLD and HOLD's wheel points to the OTHER side
    # (|wheel - 50| >= hold_flip_min) than the last tracked wheel of the last hold_flip_s, the last tracked wheel
    # is kept for the rest of that HOLD. Why: run 20:58 lap 3, mid-S: tracked the right lobe (wheel 87-100,
    # e_far +1..+2), one bad fit, then HOLD with the line "2.7 lane widths left" -> full left for 3 s, across the
    # board and off it. 0 = off.
    hold_flip_s: float = 0.0
    hold_flip_min: float = 25.0
    hold_flip_ef: float = 0.6
    hold_flip_jump: float = 1.5
    # 2026-12-13 (demo 15): True = while the flip guard holds, steer FULL lock to the tracked turn's side instead of the
    # last tracked wheel. Runs 16:20 (62 s, wheel 82), 16:57 (16.7 s, 65), 17:03 (18.9 s, 88): the guard held a partial
    # wheel blind for 0.9-2.2 s while the board ahead shrank to nothing -> off the board (good runs: never).
    hold_flip_lock: bool = False
    # v7.0 U entry after a right lock (demo12): a right lock (wheel >= u_right_lock) held at least u_right_min_s
    # arms a window of u_after_right_s after it ends; inside the window, and through a left turn that starts in
    # it (e_far <= u_left_ef, kept u_left_hold_s after the last such frame), speed <= u_speed; before that left
    # turn starts, the target line is moved u_offset lane widths to the RIGHT (outside of the coming left U).
    # Why: run 20:58 the car reached the left U after the S at speed byte 148-149 (= the S itself), ~0.15 lane
    # widths LEFT of centre, and left the U wide (e_near -0.5..-0.9) every lap. On the track only the S's right
    # lobe is followed by a left turn, so this touches only that U. 0 = off.
    u_after_right_s: float = 0.0
    u_right_lock: float = 85.0
    u_right_min_s: float = 0.6
    u_speed: float = 0.0
    u_offset: float = 0.0
    u_offset_ef: float = -0.15                     # the shift ends (at once) when e_far <= this
    u_left_ef: float = -0.4
    u_left_hold_s: float = 0.3
    # v8.0 (demo13), after run 22:45 (U failed 4/4, car on the outer line at the U's bottom at full left 147):
    # see AsgPipeline.u_turn. All off by default.
    u_turn_in: bool = False
    u_early_ef: float = 0.4          # in the window, the U starts when e_far <= this (no right lock in force)
    u_lock_wheel: float = 0.0        # wheel held in the U until the exit is seen (0 = full left)
    u_exit_s: float = 0.25           # tracked (tier 0/1, no HOLD) with e_far > u_left_ef this long = exit
    u_lock_max_s: float = 4.0        # the hold never lasts longer (the spin guard is 4.5 s)
    u_abort_ef: float = 1.0          # 2 tracked frames with e_far >= this (a right turn) end the hold
    u_right_speed: float = 0.0       # speed cap at a right lock (the hump); 0 = off
    u_stall_motion: float = 0.0      # picture change under this = not moving (run 22:45: driving 7-27, stalled < 1)
    u_stall_s: float = 0.3
    u_stall_speed: float = 16.0
    # v9.0 (demo14), after run 23:03 (U cut inside 4/4; lap 4 off the board after the right lobe that follows
    # the U): see AsgPipeline.u_turn / u_entry. All off by default.
    u_inside_en: float = 0.0         # in the U hold, a tracked e_near >= this (car inside the line) lets go; 0 = off
    u_inside_back: float = 0.4       # ... until a tracked e_near <= this (back near the line): hold again
    u_inside_wheel: float = 50.0     # while inside: wheel at most this (straight; never steers right, out)
    u_inside_max_s: float = 0.8      # inside longer than this: hold again (until e_near comes back)
    u_arm_sent: bool = False         # the hump arms the U window only on sent wheels (not the PD under the hold)
    u_rearm_s: float = 0.0           # after a U ends, no new U window for this long; 0 = off
    u_post_min_s: float = 0.0        # after a U, the right turn that follows lasts at least this (no left wheel); 0 = off
    u_post_window_s: float = 1.5     # that right turn must start within this after the U ends
    # v11.0 (demo16), after the 12-11 research over all 8 new-car runs (phone path on board #1): full left
    # lock turns the car at R ~14.5 cm, the right-lobe U is R ~12.4 cm, so the U only fits when full lock starts
    # at the arc start (+-3 cm) and lasts ~164 deg. demo13-15 started ~0.35 s early (e_far 0.4, cut inside
    # +9 cm) and held 180-200 deg (blind exit) -> full-right swing -> off at the top-right corner.
    u_gyro_deg: float = 0.0          # end the U hold after this much LEFT rotation, measured from the picture; 0 = off
    u_gyro_k: float = 0.387          # deg of car rotation per px of top-band image shift (320 px wide; 12-11 phone fit)
    u_gyro_abort_deg: float = 45.0   # the right-turn abort (u_abort_ef) counts only before this much rotation
    u_start_right_dps: float = 0.0   # no U start while the gyro shows the car still turning right faster than this (deg/s, last 0.2 s); 0 = off
    u_arm_gyro_deg: float = 0.0      # the hump's right lock must have turned the car this far (gyro) to arm the U; 0 = off
    u_post_cap: float = 0.0          # after a U ends, |wheel - 50| at most this for u_post_cap_s; 0 = off
    u_post_cap_s: float = 1.0
    # v10.0 (demo15) cross-line guard, after runs 23:03 / 23:17: in a sharp turn the dashes run ACROSS the camera
    # picture; a line seen across can be followed either way, and the PD / HOLD then picked the wrong way (23:03
    # lap 4 49.2 s: chain to the left in the middle of the right turn after the U -> full left, off the board).
    # Uses the curve lane (asg.curve, observe-only is enough). See AsgPipeline.x_guard. 0 = off.
    x_guard_s: float = 0.0           # a lock (|wheel - 50| >= x_lock) this recent + a line across -> keep that side
    x_lock: float = 35.0
    x_side_deg: float = 60.0         # chain direction this far from straight ahead = across
    x_ahead_deg: float = 40.0        # chain this close to straight ahead = road ahead again: guard off at once
    x_min_dashes: int = 3
    x_start_z: float = 0.17          # m: the chain must start this near the car
    x_seen_s: float = 0.4            # the guard stays this long after the last frame with the line across
    x_max_s: float = 1.5             # and never longer than this in one go
    x_after_u_s: float = 0.0         # only within this long after a U that was seen (the turn that follows it); 0 = anywhere
    x_lazy: bool = False             # run the curve lane only in turns (|last wheel - 50| >= x_lazy_w or HOLD)
    x_lazy_w: float = 25.0
    # Universal "too sharp" rule (2026-12-13, AsgPipeline.sharp_turn; needs the curve lane, observe-only is enough).
    # No track order, no memory of earlier turns, both sides alike. From the centre line on the GROUND (curve lane,
    # metres) the visible path's turn and circle-fit radius are measured (AsgPipeline.bend_ahead); a bend of
    # >= sharp_min_deg whose radius is at most sharp_k x the car's full-lock radius on that side (sharp_r_left /
    # sharp_r_right: measured, not tuned) cannot be followed by the PD with the camera delay, so (path starting within
    # sharp_lead m of the camera) the wheel goes to full lock on that side and the speed to at most sharp_speed. The lock stays (also blind / HOLD)
    # until the line ahead reads straight (|turn| < sharp_release_deg over >= sharp_release_len m) on
    # sharp_release_n frames in a row, a sharp bend the other way is seen on 2 frames in a row, or sharp_max_s.
    sharp_k: float = 0.0             # 0 = off
    sharp_r_left: float = 0.145      # m, full-left radius (phone paths 2026-12-11, calibration/main circle 23 cm)
    sharp_r_right: float = 0.125     # m, full-right radius (phone paths; circle 19-20 cm at 0xC0-0xE0)
    sharp_min_deg: float = 30.0
    sharp_lead: float = 0.16        # m: the path's nearest point (the camera sees the ground from ~9-13 cm)
    sharp_speed: float = 20.0
    sharp_view: float = 0.30         # m of the centre path that is looked at
    sharp_release_deg: float = 20.0
    sharp_release_len: float = 0.10
    sharp_release_n: int = 2
    sharp_max_s: float = 3.0
    sharp_lock: bool = True          # False = slow down only (no forced lock): the PD keeps steering
    # v4.0 curve lane (src/mobilcar/curve_lane.py, CurveLaneConfig keys; off unless "enabled": true): whole
    # line shapes on the ground; vets ASG4's centre (item 3), gives the PD's far point by arc length (item 1)
    # and blocks steering against a sharp turn seen ahead (item 2).
    curve: dict = field(default_factory=dict)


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
    stream: StreamConfig = field(default_factory=StreamConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    lap: LapConfig = field(default_factory=LapConfig)
    asg: AsgConfig = field(default_factory=AsgConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _apply(section, values: dict, name: str) -> None:
    known = {f.name for f in fields(section)}
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"Unknown config key '{name}.{key}'")
        setattr(section, key, value)


def derive_steer_curve(cfg: "Config") -> list | None:
    """Steering curve [[Wheel %, deg], ...] from the car's bytes: the servo angle is
    linear in the byte, 0 at steering_center_byte, and full right (steering_max_byte)
    is controller.max_steer_deg * steer_right_scale. An explicit controller.steer_curve
    wins; None when the center byte is not set."""
    car, c = cfg.car, cfg.controller
    if c.steer_curve or car.steering_center_byte is None:
        return c.steer_curve
    lo, hi, mid = float(car.steering_min_byte), float(car.steering_max_byte), float(car.steering_center_byte)
    if not lo < mid < hi:
        return c.steer_curve
    k = c.max_steer_deg * c.steer_right_scale / (hi - mid)         # deg per byte
    w_mid = 100.0 * (mid - lo) / (hi - lo)
    return [[0.0, k * (lo - mid)], [w_mid, 0.0], [100.0, k * (hi - mid)]]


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
        if name.startswith("_"):            # "_comment" etc.: notes, not settings
            continue
        if not hasattr(cfg, name):
            raise KeyError(f"Unknown config section '{name}'")
        _apply(getattr(cfg, name), values, name)
    return cfg
