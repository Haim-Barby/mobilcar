# mobilcar — Lane-following algorithm (final: The Golden Demo)

Version 4.0, 2026-12-14. The section "Final version" below is what drives the car now. The sections after it (v3.0 back to v0.2) are kept as the development history of the control loop.

## Final version: The Golden Demo (2026-12-14)
Launcher: [demo_run/pink_board/The_Golden_Demo.command](../demo_run/pink_board/The_Golden_Demo.command) → [tools/pink30/drive.py](../tools/pink30/drive.py) with [config/universal_pink_anchor.json](../config/universal_pink_anchor.json). Best run: 2026-12-14 21:16, 4 laps in 60 s (overhead video), 0 stops.

### The loop, once per camera frame (25 per second)
```
car camera ──UDP video──► 1. board view ──► 2. lane detection ──► 3. second look: curve lane
                                                                          │
car ◄──UDP 25/s + watchdog── 6. Wheel / Speed ◄── 5. speed ◄── 4. steering + turn rules
                                                                          │
                                              overlay.mp4 + commands.csv ◄┘
```

| Step | What it does | Code |
|---|---|---|
| **0. Video in** | The car's video over UDP (delay ~0.2 s; RTSP ~0.5 s is the fallback). A frozen picture does not count as a new frame. | `src/mobilcar/udp_video.py`, `stream.py` |
| **1. Board view** | Turns the pink board into plain "white paper" with dark lines: finds the pink board by colour, evens out light and shadows, and blanks the floor and the room around it. The overlay still shows the real picture. | `tools/pink30/enhancer.py` |
| **2. Lane detection** | Scans bands below the horizon for the dashed centre line and the two solid edges, filters the result over time, and keeps a turn going when the lines leave the picture (HOLD: full lock toward the bend for up to 2 s). | `src/mobilcar/asg_engine.py`, `vendor/asg4/` |
| **3. Curve lane** | A second detector, ours: puts every dark line on the ground in metres and follows the dash chain from the car. It sees a U-turn that runs across the picture, which step 2 cannot. | `src/mobilcar/curve_lane.py` |
| **4. Steering** | PD on the lane-centre error near and far, read at the position the car will have when the command acts (delay compensation). Inside a bend the car is pulled back to the lane centre (`k_inside 6`). | `asg_engine.py` |
| **4a. Turn rules** | For the blind moments in sharp turns: **mirror guard** (a first blind frame that suddenly reads the line on the other side is ignored); **curve side** (when blind and locked one way while the curve lane saw a sharp turn the other way, lock to the curve lane's side); **anchor** (the curve lane counts only if its dash chain starts at the car, not on another part of the board); **contra gate** and **blip** (one or two odd frames do not flip the lock). | `src/mobilcar/demo17.py` |
| **5. Speed** | Slower in curves and when the line is far from the centre, with a floor of 20 in turns and at full lock (the car stalls lower). Cap 20.5 for the first 25 s, 22 after that. Speed 0 when there is no lane estimate (LOST). | `asg_engine.py`, `tools/pink30/drive.py` |
| **6. Out** | Wheel and Speed are sent over UDP on every processed frame (about 25 times a second) and re-sent by a 20 Hz heartbeat. Watchdog: no new frame or no new command for 0.3 s → Speed 0. `q` / Ctrl+C stops at once. | `src/mobilcar/car_link.py` |

**Board colour.** At the start the program samples the board's colour from the first frames (start the car on the board) and keeps adapting it during the run, so the same code works in different rooms and light.

**Recording.** Every run saves `original.mp4`, `overlay.mp4` (yellow lane centre, edges, Wheel and Speed), `commands.csv` (one row per frame), `timing.csv` and a detection CSV.

### Why it is built like this
- **Delay is the main enemy.** With ~0.5 s of RTSP delay the car turned too late in every sharp turn; UDP video and steering for the future position fixed most of it.
- **Sharp turns are driven partly blind.** In the tight U-turns the lines leave the camera's view for about 1-1.5 s. The turn rules in step 4a exist because almost every exit we recorded started with a wrong decision in such a blind moment.
- **Each rule came from a recorded failure** and was kept only after replay, the simulator and the real car agreed ([TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md) section 3).

### Versions in short
| Version | Date | Main idea |
|---|---|---|
| v0.2-v0.7 | 2026-11-30 to 12-07 | our own detector (trapezoid, bird's-eye) + Pure Pursuit; delay compensation |
| v1.0 | 12-08 | lap controller for the home board |
| v3.0 | 12-09 | ASG4 engine + UDP video + keep the lane centre |
| v4.x | 12-09 to 12-11 | curve lane (second detector), turn clamps |
| demos 1-9 (pink) | 12-13 to 12-14 | board colour balance, curve side, contra gate, blip, anchor |
| **The Golden Demo** | 12-14 | pink board view (enhancer) + demo 9 steering + speed caps |


## v3.0 — low-delay video + ASG4 engine + keep the lane centre (demos 9–11)

Pipeline (`config.asg.enabled`): car UDP video (`udp_video.py`, ASG4 capture worker) → resize 640×360
(no crop, no trapezoid) → ASG4 `LaneDetector` (scan bands below the horizon; dashed centre, solid edges,
paper / dark polarity) → `LaneFilter` (alpha-beta, fallback tiers 0–3) → `EdgeTracker` (keeps the turn
through dropouts, `hold` = full lock toward the bend for ≤ 2 s) → [our `OutsideLine`, off in the demos]
→ `PDImageController`: u = kp·e + kd·ė + kf·e_far (+ inward pull) with e, e_far read at the pose the car
will have when the command lands (command-history replay over `latency_s` = 0.18 s) → Wheel / Speed
in ASG4 units → `CarLink` with `command_map "asg4"`.

Keep the lane centre: while the car is on the inside of the bend ahead (e·e_far < 0) the PD adds
k_inside·e (k_inside 6, cap 0, no share limit), so before a sharp bend the car returns to the
centre instead of riding the inner line. ASG4's default (cap 0.03, pull ≤ 0.8·|kf·e_far|) let the far
term win, the car drifted onto the inner line at the S exit and the 174° corner after the S did not fit.

Speed: ASG4's law v = v_min + (v_max − v_min) / (1 + k_curv·|κ| + k_bend·|e_far − e| + k_err·|e|),
v_min 20, lock floor 28 at full lock, hold floor 20; demos 10/11 add `StraightSpeed`.

Known limits (sim): in a tight bend the near-row error mixes the line's curvature with the car's offset,
so inside the corner after the S the PD can read the car as centred while it is ~2 cm inside; extrapolating
the line to the axle on the ground was too noisy (9 cm p90). An outside-line target (`outside_max`) made
S-bends worse (the outside of one bend is the inside of the next) and is off.

Tried and dropped: detecting the line on the board in cm with the measured fisheye lens (2026-12-11).
It measured the line better but did not fix the U entry; see [NEW_DETECTION_TRIALS.md](NEW_DETECTION_TRIALS.md) E1.



Version 1.0, 2026-12-08 (lap controller, real car). Version 0.7, 2026-12-07 (latency compensation, dead reckoning). Version 0.6, 2026-12-01 (edge side from the car). Version 0.5, 2026-12-01 (any-color center line). Version 0.4, 2026-12-01 (fixed crop, safety). Version 0.3, 2026-12-01 (road crop).
Version 0.2, 2026-11-30. Traces to [SRS v0.2](SRS.md).

## v1.0 — lap controller (real car, home board)

`lap.enabled` (config/archive/real_car_lap.json, demo 11) replaces the Controller with
`src/mobilcar/lap_controller.py`. The old controller stays the default elsewhere.

Why. Measured in the simulator twin (ASG4_OOP, home board, the car's 0.53 s delay and steering):
- The bird's-eye view is not isotropic (fisheye + homography): forward pixels are ~1.45x shorter
  than sideways ones near the car, and not linear. The old delay prediction moved the car about
  1.5x too little, so it turned late (run 19:16: wide at the S entry).
- The bends (centre radius 5-9 cm) are tighter than the car turns (12.4 cm right, 15 cm left). An
  offline optimum (dynamic programming over the car's motion) shows the S and the corner after
  it can be driven with all wheels inside, but only by leaving the S's right U on its right side;
  following the line cannot do that.
- With the true line (`tools/sim_lap.py --oracle`) the planner passes every seed; the remaining
  failures were the detected line: far dashes 4-7 cm off, single bad frames, a mislabelled edge
  at the start.

How (each frame): line -> metres (measured cubic fisheye fit); dashes trusted for 12 cm, then
the centre from the edge lines shifted half a lane in metres; a line that does not continue
the remembered one (at the start: the line under the car) is re-read from the edges, else
refused; the lines of the last 0.6 s that agree are merged (longest confirmed line, median per
point); the pose after the delay is predicted from the commands in flight; rollouts over a
wheel angle per stage (0-0.2, 0.2-0.6, 0.6-1.4, 1.4-3.6 s) are scored by how far each wheel goes
past the edge line (sum and worst moment) along the seen length; the planner counts on 92 % of
each lock and sends its full lock as the full lock.

Simulator result (tools/sim_matrix.py, 2026-12-08): first lap clean 24/24 seeds, two laps 21/24.
Not robust yet to a wrong speed (+-20 %) or delay (+-0.08 s): the speed for Speed 50 % must
match the car (`lap.mps_at_speed`, 0.125 m/s measured).

## v0.7 — latency compensation and dead reckoning (real car, turns)

**v0.7b — the real steering (runs 2026-12-08 00:40 slow, 00:43 normal).** The wheel was at
0 % or 100 % about half of the time in every mode, 0 % even on straights with the car on
the line. Measured on four runs, two ways that agree: (1) the car's radius while it
follows the line steadily at full lock: left ~900-1360 bird px, right ~365-480; (2) the
rotation of the ground between frames vs the Wheel % in force 0.6 s before: only Wheel
0 % turns left, 3-60 % drive straight to slightly right. The servo is linear in the byte
with straight at byte ~0x66 (Wheel ~30 %), so the left side gets only 38 bytes of travel
(~4.6 deg) against 90 on the right (~11 deg); the model assumed straight at 50 and ~21 deg.
Effects: asking for "a little left" drove right, so the controller banged to 0 %; the
model predicted 2x more rotation than the car makes, so it let go of turns early; and the
steering-speed coupling saw a turned wheel on straights and braked (stop-go at Normal).
Fixes (all generic, no section-specific code):
- `car.steering_center_byte` 0x66 -> `derive_steer_curve`: Wheel % -> wheel angle from the
  bytes; the control (Pure Pursuit, PD, smoothing, speed coupling, line-lost logic) runs in
  a linear wheel (50 = really straight, 0 / 100 = the real lock on that side) and only the
  command to the car goes through the curve (`steer_right_scale` 0.37 = 11 deg). Lower
  `steering_min_byte` after `car_calibration/steer_range_test.py` and the curve follows by itself.
- `sharp_commit_frac` 0.9 / `sharp_reach_s` 0.3: when the path at the car (after the delay
  compensation) curves at ~the full lock or more, steer at least what its sharpest part
  needs (full lock if beyond) in its direction, until the path at the car is no longer that
  sharp. Run 00:40 frame 816: Wheel 59 % (right) in a 112 deg left turn because the car was
  on the inside and the near center line to its right; replayed now: 0-1 % (full left).
  Starting it ~0.9 s ahead, or at 60 % of the lock, cut corners on a car with a strong lock.
- `trim_rate` 0.05: a slow learned trim on straights for what the curve does not get right.
- The wheel rate limit holds for the Wheel % sent (the curve is steeper on the right).
Twin (`whiteboard_sim.REAL_CAR_TWIN_V2`, the measured steering, 0.6 s delay), off the track /
mean distance from the line, old -> new: Slow, tight layout 13.2 % / 24.5 px -> 1.2 % /
7.3 px, wider layouts 12-15 px -> 1.6-2.0 px; Normal, wider layouts 15-17 px -> 2.1-2.6 px,
speed 57-59 -> 63-64 %, less speed jitter; Fast: 22 px -> 3.7 px up to the first exit, wheel
reversals 17-21 -> 3.5-7.5 a minute. Limit: a left turn tighter than ~R 900 bird px cannot be
made with byte 0x40 as full left - the ~180 deg left hairpin needs more left travel.

**Zigzag at regular speed: real speed measured from the camera.** Runs 2026-12-07 23:47
(slow) and 23:49 (medium): processing took 11 ms a frame at 25 Hz, but the wheel was at
0 % or 100 % half of the time, 40 swings a minute on the medium run. `car_calibration/calibrate_motion.py`
on that run: 3.30 px/s per Speed % (config 1.86), i.e. the car drove ~1.8x faster than
the model. The delay compensation moved the path too little, the steering came late
and over-corrected. The speed per Speed % changes from run to run (same ~50 %: ~60 px/s
in one run, ~110 px/s in the next), so it is now measured: `odometry.SpeedMeter`
phase-correlates the near half of consecutive bird's-eye frames (the road moves down by
the distance driven), and `Controller.observe_speed` scales the motion model by
measured / modelled (median of 2 s, smoothed over `measure_speed_tau_s` 3 s; on the
medium run it settles at 1.81, the calibration says 1.8). `lookahead_time_s` 1.2: the
steering target is at least 1.2 s of real driving ahead, so a faster car looks farther.
Twin, car 1.8x faster than modelled with 0.84 s delay: off the track 24 % / 31 % ->
20 % / 3.7 %, nominal twin unchanged. Left lock re-measured: 9 deg (two runs), 12 deg
(older runs): `steer_left_scale` 0.35, right 0.70. `steer_center_deg` (wheel angle at
Wheel 50) is fitted by the calibration tool but not consistent yet (1 and 5 deg), left 0.
Recorder: the mp4 is encoded while driving; close() only finalizes it (instant).

**Hairpins / slaloms (`detector.extend_along_borders`).** On the real FPV camera the far
dashes of a tight turn are not detected; the path ended at the turn's entry, so the car
steered into the turn late. The solid borders are seen farther, but in the turn they
break into pieces that are too short or too sideways (> `solid_max_angle_deg`) to count
as borders. `chain_border_fragments` continues each border from its far end through
pieces that start within 45 px, go on in about the same direction (< 100°) and are not
displaced sideways (a center dash is). Two borders that are the same line past a gap are
joined. Then `extend_center_along_borders` offsets the border by half a lane
(`_clean_offset` removes the loop the offset makes inside a curve tighter than half a
lane) and continues the center path along it. Real run 2026-12-07, failed turns: median
path 209 -> 236 px, lateral reach 112 -> 128 px.
Limit: on the twin with the measured lock (18° / 14°) the tightest scaled slaloms are
missed even with no delay: the curve is tighter than the car can turn. A model-predictive
steering (roll the car model over many wheel plans) was tried and did not help there,
so it was not kept. If the real car still runs wide in the hairpins, the next step is
the steering range (`car_calibration/steer_range_test.py`); driving slower does not help:
the turn radius at full lock does not depend on speed.

**What went wrong on the real track (runs of 2026-12-07).** In tight turns the car
turned in late, ran wide until the lines lay across the picture, and lost the line
mid-turn. At the turn exit the wheels were still locked, so it left the turn at an
angle and then left the lane. The wheel swung 100% → 10% → 92% in a row.

**Cause: the delay from camera to wheels.** Processing takes ~15 ms, but the RTSP
picture over WiFi plus the servo add much more. Measured from the recordings:
the cross-correlation between the commanded Wheel and the rotation of the picture
(phase correlation of the far image rows) peaks at 14–16 frames. The same
measurement on the whiteboard simulator with a known delay reads 2–3 frames too
high, so the real delay is **~12–13 frames ≈ 0.5 s**. At that delay the simulator
reproduces the real failures with the v0.6 configs (laps not completed, up to 48%
off the track, wheel at full lock about half the time).

**Fix 1 — steer from where the car will be (`latency_s`).** Every command is kept with
its time. Before steering, the commands of the last `latency_s` seconds (sent, but not yet
acted on when the new command acts) move the car through a bicycle model:
speed `motion_px_s_per_pct × (Speed − motion_dead_pct)` bird's-eye px/s and curvature
`tan(steer)/wheelbase_px`. The path is moved into that predicted pose, then
the speed plan and Pure Pursuit run on it as before. The car turns in before the
bend reaches it and unwinds before the exit, because it "knows" the wheels are
still turned. The overlay still draws the target point on the camera picture.

**Fix 2 — line lost: follow the remembered path (`lost_follow_path`).** The last seen
path is kept. When the line is lost, the same model moves the car along it from
the commands sent since then, and Pure Pursuit follows it. The path is extended
straight along its last direction, so the car finishes the turn it saw and then
leaves it straight. Before, it stayed at full lock (0% / 100%) until the timeout and
spun out. The REQ-10/REQ-11 speed and timeout rules are unchanged. With
`lost_follow_path: false` the old full-lock search is used.

**Simulator results** (`whiteboard_sim`, both tracks, delays 10 / 13 / 16 frames):
v0.6 configs: 13 of 24 runs failed or left the track. v0.7: 24 / 24 laps,
0.0% off the track. The setting tolerates a delay error of about ±0.15 s and a speed
error of ±40%. Too much compensation for a much shorter delay makes the fast
profile weave in chicanes.

**Calibration on the real car (`car_calibration/calibrate_motion.py`).** The first values
came from the simulator's throttle model. They were then measured from the
recordings: the path seen in one frame, moved by the commands that were acting, must
land on the path seen 5 frames later (3,300 frame pairs, error 7.7 px with no motion,
3.9 px fitted). Result:

| | measured | assumed before |
|---|---|---|
| delay camera → wheels | 0.55–0.6 s | – |
| speed | ~4 bird px/s per throttle byte above ~6 (1.7 px/s per % at byte 170) | 3.0 |
| full lock right (Wheel 100%) | ~18° (`steer_right_scale` 0.6) | 30° |
| full lock left (Wheel 0%) | ~13.5° (`steer_left_scale` 0.45) | 30° |

So the car turns **much less** than the controller assumed, and **less to the left
than to the right**. This is why it turned in at only ~40% in sharp turns: the wheel
it asked for was what a 30° car would need. With `steer_map_real_lock` Pure Pursuit
turns the wanted angle into Wheel with the real lock on each side, and the motion
model uses the same lock.

At full lock the turning radius is ~220 bird px to the right and ~300 to the left.
The tightest curves seen on the track are ~85–130 px. Those curves cannot be
followed at Wheel 0%/100% at any speed. `car_calibration/steer_range_test.py` checks whether the
car's servo turns further past the bytes 0x40 / 0xC0 used today; if so, widen
`car.steering_min_byte / steering_max_byte` and calibrate again.

**Twin of the real car** (`whiteboard_sim.REAL_CAR_TWIN`: delay 13 frames, 146 px/s at
byte 170, lock 18.7° / 14.0° at wheelbase 75). On the real layout the curves are too
tight for this lock, so the comparison runs on the layout enlarged ×2.5–3 (curves the
lock can make). Before (v0.6): 1.6–3% off the track and mean error 6–9 px for the
medium and fast profiles. After: **0% off the track** for all four profiles, mean
error about halved (3–5 px). It still works at delays of 9–16 frames, and when the car
turns 30% more than measured.

| config | `latency_s` | `motion_px_s_per_pct` | `motion_dead_pct` | `steer_left_scale` | `steer_right_scale` |
|---|---:|---:|---:|---:|---:|
| real_car_slow | 0.55 | 1.54 | 15.8 | 0.45 | 0.6 |
| real_car_slow_turnfix | 0.55 | 1.70 | 14.3 | 0.45 | 0.6 |
| real_car_medium | 0.55 | 1.86 | 13.0 | 0.45 | 0.6 |
| real_car_whiteboard | 0.55 | 2.19 | 11.1 | 0.45 | 0.6 |

**After each drive:** run `car_calibration/calibrate_motion.py RUN_DIR --config CONFIG` on the run
(commands.csv is now always saved) and copy the values it prints. By hand: if the car
still turns in late, raise `latency_s` by 0.05; if it weaves, lower it.
`latency_s: 0` and `steer_map_real_lock: false` give the v0.6 behaviour.

## v0.6 — the side of a single edge line (what changed from v0.5)
With no dashes in view, a solid line's side (left / right edge) used to be
taken relative to the previous center estimate. When that estimate drifted, a
single edge line was given the wrong side and the "center" was put off the
road (course 2026110811243200 f215-260 in v0.4; the simulator, often). Now it
is taken relative to the **car** (bird's-eye center): while the car is on the
road, a line to its right is the right edge (`detector.edge_side_from_car`).
With dashes in view nothing changes.

| Video | center v0.5 → v0.6 | lost v0.5 → v0.6 | stopped frames v0.5 → v0.6 |
|---|---|---|---|
| 2026110811243200 | 88.8% → **91.0%** | 2.2% → 0.3% | 11 → **0** |
| 2026110811270800 | 91.6% → **94.7%** | 0.4% → 0.4% | 0 → 0 |

Checked by eye on f222, f230, f241: the center estimate is on the dark road
beyond the grass island's edge, not on the grass.

## v0.5 — center line by contrast, any color (what changed from v0.4)
Haim's review: the detector must also see a center line that is not white
(the simulator's is yellow), by contrast.
- **Any color** (`detector.center_any_color`, on): paint = thin and brighter
  than around it (top-hat) and bright enough; the "low saturation = white"
  condition is dropped. White on the mat, yellow in the simulator.
- **Solid center line** (`detector.solid_center`, on): when no dashes are
  found, a solid line is taken as the center line only if a solid line lies
  on each side of it (both edges and the center in view); it is then followed
  while it stays within the center gate. A first version also took a single
  solid line near the expected center: on the course that put the "center" on
  the edge of the grass island (2026110811243200 f222, f241, f797), so that
  rule was removed. Now it fires on 1 course frame per video.
- **Adaptive horizon** (`roi.horizon_adaptive`, **off for the car**, on in the
  simulator): also counts as road what looks like the road just ahead of the
  car (brightness / saturation within `horizon_tol_v` / `horizon_tol_s`), so a
  grey asphalt road is not cut. Off for the car because it lowered center
  detection on 2026110811270800 by 0.4% (91.2% vs 91.6%).

**Course videos** (offline, same videos, same frames):

| Video | center v0.4 | center v0.5 | one_edge v0.4 → v0.5 | lost v0.4 → v0.5 | stopped frames v0.4 → v0.5 |
|---|---|---|---|---|---|
| 2026110811243200 (893 f) | 86.3% | **88.8%** | 6.3% → 4.5% | 2.7% → 2.2% | 14 → 11 |
| 2026110811270800 (736 f) | 91.3% | **91.6%** | 3.8% → 3.9% | 0.3% → 0.4% | 0 → 0 |

(v0.3, the per-frame road crop: 90.6% / 90.9%. The low-camera segment of
2026110811243200, f215-260, is still where v0.5 loses most.)

## v0.4 — fixed crop (what changed from v0.3)
Every frame is cut at **one fixed row**: `crop_margin_px` (12) above the
trapezoid top (`top_y` = 0.58), one more row if needed so the height is even.
At 640x360 that is rows 196..359, a 640x164 frame (`roi.crop_row`). The
trapezoid is the configured one moved up by the same rows (`Roi.cropped`), so
it is the same in every frame.

Why it replaced the v0.3 road crop (the per-frame road end, paint bridge, trim
and hold):
- **Nothing is lost for driving.** The detector never looks above the
  trapezoid top (in v0.3 too: the trapezoid top was never above 0.58 x height),
  so the cut removes only pixels that were never used. A test checks that the
  crop and the full frame give the same lane and the same Wheel / Speed.
- **Speed.** The v0.3 road end cost about 9 ms per frame (connected
  components on every frame, in the live reader thread). The fixed crop is a
  numpy slice: about 0 ms.
- **Same bird's-eye scale in every frame.** In v0.3 the trapezoid top moved
  with the road end, so the lane width and the lookahead in bird's-eye pixels
  changed from frame to frame. Now they are constant.
- **Same video size in every frame,** so nothing is stretched in the videos.
- **KISS:** about 300 lines and 18 parameters less.

The road end below the trapezoid top (camera tilted up) is still found by
`find_horizon` and blanked in the bird's-eye source only (v0.2 behaviour).

**To check on the course videos:** v0.3 reported center-line detection 90.6%
on 2026110811243200 (v0.2: 86.3%), and about the same as v0.2 on the other two
videos. v0.4 detection should equal v0.2 (same trapezoid); if the v0.3 gain on
that video matters, it came from the moving trapezoid top and can be measured
again with `python run.py --video ...` before and after. The v0.3 crop code is
in git history (commit ea2f750).

## v0.2 (unchanged below, except §1, §6, §7 and §8 which also mention v0.4)

**What changed from v0.1 (review by Haim):**
1. **The view reaches much further ahead.** The trapezoid top moved from 68% to
   58% of the frame height (close to where the track ends in the videos), and
   the bird's-eye image is 320x720 instead of 320x320. The far end of the road
   is found in every frame (camera tilt), and nothing above it is used.
2. **The line is not cut.** The center line, both edge lines and the lane area
   are drawn along the whole visible road.
3. **Speed planning by look-ahead.** The bend of the road far ahead is measured.
   Long straight → speed up to `speed_straight_max`; curve coming → slow down
   **before** it, more for a sharper and closer curve.
4. **Hug the inner line in curves.** In a curve the target path moves from the
   center line toward the solid line on the inside of the turn.

## 1. Pipeline
The same steps run for a video file, a still image and the live RTSP stream (REQ-02).

```
frame (RTSP or file)                                   REQ-01, REQ-02
  -> resize to 640x360
  -> v0.4: fixed CROP (12 px above the trapezoid top)   REQ-03      roi.py
  -> horizon: where does the road end in this frame?    REQ-03      roi.py
  -> ROI trapezoid -> bird's-eye (top-down) image       REQ-03      roi.py
  -> lane detection: center line / edges / one edge     REQ-04..06  lane_detector.py
  -> FAR zone: bend ahead -> planned Speed              REQ-08      controller.py
  -> curve: target path moves toward the inner line     REQ-07      controller.py
  -> NEAR zone: Pure Pursuit + PD -> Wheel              REQ-07      controller.py
  -> line-lost logic                                    REQ-10, 11, 22
  -> overlay on the crop (yellow center, Wheel %, Speed %) REQ-12, 13  overlay.py
  -> cropped overlay video, cropped original video, CSV REQ-14..16  recorder.py
  -> UDP to the car (live + --drive only)               REQ-09, 23  car_link.py
```

```mermaid
flowchart LR
  A[RTSP / video file] --> B[Resize]
  B --> CR[v0.4 fixed crop\n= original.mp4]
  CR --> H0[Horizon]
  H0 --> C[ROI trapezoid\nbird's-eye warp]
  C --> D[Lane detector]
  D -->|path + edges| P[Far zone:\nbend ahead, Speed plan]
  P --> T[Inner-line hug\ntarget path]
  T --> E[Near zone:\nPure Pursuit + PD]
  D -->|no cue| F[Line-lost logic]
  E --> G[Wheel, Speed]
  F --> G
  G --> H[Overlay + CSV + videos]
  G -->|live --drive| I[UDP 20 Hz + watchdog]
```

## 2. Region of interest (REQ-03)
A fixed trapezoid (`roi` in the config) covers the road from just in front of
the car up to close to the horizon (top edge at 58% of the frame height). It is
warped to a 320x720 **bird's-eye** image, so the lane lines become roughly
parallel and the dashes have about the same length near and far. The room,
furniture and people outside the trapezoid never reach the detector.

The bottom corners are outside the frame (`bottom_left_x = -0.4`,
`bottom_right_x = 1.4`) because, near the car, the road is wider than the
camera view. The trapezoid sides point at the vanishing point of a straight road
when the camera is level.

**Near and far zones.** In the bird's-eye image the car is at the bottom.
- **Near zone** (bottom `lookahead_near_frac` = 30%): the Pure Pursuit point → steering.
- **Far zone** (up to `lookahead_far_frac` = 90%, or the visible end of the
  road): the bend of the road ahead → speed and inner-line hugging.

**Horizon (end of the visible road).** The camera tilts a lot while driving, so
the road may end below the trapezoid top. Each frame is scanned upward from the
bottom of the trapezoid; a row counts as road if at least `horizon_road_frac`
of its pixels look like the mat (dark, or blue: hue 100–130). After
`horizon_run_rows` non-road rows in a row, the road has ended. Everything above
that row is blanked before the warp, so walls, lamps and doors cannot become
"lane lines". In the 3 course videos the road reaches the trapezoid top in most
frames (median), and ends lower in about 5–10% of frames.

## 3. Lane detection (REQ-04, REQ-05, REQ-06)
Everything is classical image processing on the bird's-eye image.

1. **Is this a road?** The part of the ROI right in front of the car (nearest
   `road_check_frac` = 20%) must be dark (median brightness ≤ `road_v_max`)
   or blue (median saturation ≥ `road_s_min`). A light grey floor is rejected,
   so cracks or tape on the floor are not taken as lane lines.
2. **White paint mask:** bright (V ≥ `white_v_min`), not colored (S ≤
   `white_s_max`) and much brighter than its surroundings (morphological
   top-hat ≥ `tophat_min`). The top-hat removes large bright areas (walls,
   floor) and keeps thin lines.
3. **Edge mask:** white paint OR red / yellow curb colors, closed with a 7x7
   kernel so a red-white curb becomes one solid line.
4. **Blobs:** connected components. For each: length, width, direction and
   thickness (area / length).
   - **Solid edge line:** long (≥ `solid_min_length_px`) and thin.
   - **Dash:** short (≤ `dash_max_length_px`), thin, elongated, pointing
     roughly ahead (≤ `dash_max_angle_deg` from vertical, so stop lines and
     the checkered start line are ignored), not part of a solid line and within
     `center_gate_px` of where the center line was in the previous frame.
5. **Dash chain:** dashes are linked from the car outward: the next dash must
   lie where the previous dash points (tolerance grows with the gap), so the
   chain can follow a curve all the way to the far zone. The longest chain is
   kept (lone white marks are dropped). To start following a line, at least 2
   dashes are needed.
6. **Center path:** a polynomial x = f(y) through the dash pixels, over the full
   height (degree 2 if 3+ dashes cover more than 30% of the height, else a
   straight line). The farthest row with real line pixels is kept
   (`support_top`): the overlay draws the line thick up to there and thinner
   beyond it, up to the end of the visible road.

**Cue priority**

| Cue | When | Center path |
|---|---|---|
| `center` (REQ-04) | dashes found | fit through the dashes |
| `edges` (REQ-05) | no dashes, both edge lines | midpoint of the two edge lines |
| `one_edge` (REQ-06) | no dashes, one edge line (turns) | that line shifted by half a lane (`half_lane_px`, learned when both edges are seen) |
| `memory` | nothing, for up to `memory_frames` frames | previous path (gap between dashes) |
| `lost` | nothing for longer | previous path kept only for the overlay |

**Temporal smoothing:** the new path is blended with the previous one,
`path = smoothing x previous + (1 - smoothing) x new`.

## 4. Control (REQ-07, REQ-08)
The car is at the bottom-center of the bird's-eye image, looking up.

### 4.1 Far zone: what is ahead
The bend is measured on the line seen **farthest** ahead: the center path, or a
solid edge line if it reaches further (edge lines are long, so they often show a
curve before the dashes do).

```
heading(y)  = atan(-dx/dy) of the path at row y          (+ = to the right)
curve_ahead = heading(far point) - heading(near point)   degrees, + = curve right
```

The far point is at `lookahead_far_frac`, but never beyond the visible end of
the road, nor more than 10% beyond the last real line pixels (no guessing far
past the data). `curve_ahead` is smoothed over frames (`plan_smoothing`).

| \|curve_ahead\| | Label | Severity |
|---|---|---|
| < `curve_straight_deg` (8°) | `STRAIGHT` | 0 |
| 8° … 35° | `CURVE L` / `CURVE R` | 0 … 1 (linear) |
| ≥ `curve_sharp_deg` (35°) | `CURVE L` / `CURVE R` | 1 |

**Distance to the curve:** the first row (from the near point outward) where the
heading differs from the near heading by more than `curve_straight_deg`, as a
fraction of the bird height.

### 4.2 Speed planning (anticipation)
```
top       = speed_curve_min + (speed_straight_max - speed_curve_min) x min(1, visible / min_visible_frac)
closeness = 1 - 0.6 x min(1, distance_to_curve / brake_distance_frac)      (0.4 far .. 1 close)
plan      = top - (top - speed_curve_min) x severity x closeness
```
- Long, fully visible straight → `speed_straight_max` (80%).
- Short visible road (camera tilted, end of the track) → lower top speed.
- A curve far away already slows a little (closeness 0.4); as it comes closer
  the speed drops further, down to `speed_curve_min` (35%) for a sharp, close curve.
  So the car brakes **before** the curve, not in it.

The Speed sent is `min(plan, steering limit)`, where the steering limit is
`speed_straight_max x (1 - slow_down x |Wheel - 50| / 50)` (not below
`speed_curve_min`). Speed changes are rate-limited: up by at most `accel_per_s`
(40 %/s), down by at most `decel_per_s` (150 %/s) — the car starts from 0 and
speeds up smoothly, but brakes fast.

### 4.3 Hug the inner line in curves
On a straight (severity 0) the target is the center path. In a curve the target
moves toward the solid line on the inside of the turn (right line in a right
curve):
```
k      = inner_hug_offset x severity               (0.5 x severity by default)
target = center + k x (inner edge line - center)   row by row
```
If the inner edge line is not seen, the shift is `k x half_lane`. The shift is
clipped to `0 … k x half_lane` toward the inside, so a bad edge fit can never
push the target out of the lane or to the wrong side. `inner_hug_offset = 0`
turns hugging off.

### 4.4 Near zone: steering
**Pure Pursuit** on the target path. The lookahead point is the point on the
target path `lookahead_near_frac` of the image height ahead of the car. With
`alpha` = the angle from the car's heading to that point, `Ld` = the distance
to it and `L = wheelbase_px`:

```
delta = atan(2 L sin(alpha) / Ld) x steer_gain
Wheel = 50 + 50 x delta / max_steer_deg      (50 = straight, > 50 = right)
```

**Small PD term.** On the lateral offset `e` of the path next to the car
(pixels): `Wheel += kp_offset x e + kd_offset x de/dt`. The D part damps
oscillation. Wheel is clamped to 0..100.

## 5. Line lost (REQ-10, REQ-11, REQ-22)
When the detector has no cue (state `lost`):
- **REQ-10:** Speed = `lost_speed_factor` (0.5) x the Speed sent just before the loss.
- **REQ-22:** Wheel stays at the last value (last known direction).
- **REQ-11:** after `timeout = 0.5 s x (50 / Speed)`, clamped to 0.25..1.0 s
  (1.0 s if Speed was 0), Speed = 0 (state `stopped`). "Speed" is the last Speed
  sent before the loss.
- A short loss (no stop yet): when the line is found again the car continues
  at once (state `tracking`).
- **REQ-26 (v0.4):** after a stop, the car stays stopped until
  `resume_frames` (5) processed frames **in a row** show the center line or
  both edge lines. A frame with only one edge line, or no cue, restarts the
  count. While waiting the lane and the Wheel are still computed and drawn,
  but Speed stays 0 (state `stopped`); on resume Speed ramps up from 0. This
  stops a single wrong detection (a white mark on the floor) from starting
  the car.

| Speed before loss | 25% | 40% | 50% | 100% |
|---|---|---|---|---|
| Timeout | 1.0 s | 0.625 s | 0.5 s | 0.25 s |

## 6. Communication safety (REQ-23, REQ-24)
- **REQ-23:** `car_link.py` re-sends the current command 20 times per second.
  If no camera frame arrived for `watchdog_s` (0.3 s), it sends Speed 0.
  v0.4: it also sends Speed 0 if the control loop has not given a new command
  for `watchdog_s` (the loop hangs or is too slow while frames still arrive);
  driving resumes with the next fresh command.
- **REQ-24:** the frame reader reconnects to RTSP when the stream drops. While it
  is down, no frames arrive, so the watchdog keeps sending Speed 0.
- On exit (`q`, Ctrl+C) the car gets "stop + straight" 10 times, as in the starter code.
- **Offline runs never open a socket.** UDP is sent only with `--rtsp --drive`.

**UDP packet** (from the starter code `beginner_car_control.py`): 16-byte template
`ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`; byte 9 = steering
(0x40 left .. 0x80 straight .. 0xC0 right), byte 10 = throttle (0x80 stop),
byte 14 = byte9 XOR byte10 XOR byte11. Wheel 0..100 → 0x40..0xC0;
Speed 0..100 → 0x80..`throttle_max_byte` (0x96 by default, **tune on the car**).

## 7. Outputs (REQ-14, REQ-15, REQ-16)
`outputs/run_<date>_<time>/`. v0.4: `commands.csv` is always saved; the two
videos only with `--record` (they are needed once, for the final demo, and
writing every frame costs time in the live loop):
- `overlay.mp4` — every frame with the overlay. Live: a frame that was not
  processed gets the previous result drawn on it, so `overlay.mp4`,
  `original.mp4` and the CSV have the same frames. Live videos are saved at
  the measured stream fps (not a fixed 25 fps), so they play at real speed.
- `original.mp4` — the camera frames cut at the fixed crop row (v0.4), live
  and offline. Every frame has the same size, so nothing is scaled.
- `commands.csv` — `time,frame,wheel,speed,processed`, one row per original
  frame. A frame that was not processed (slow laptop, or `--every N`) gets the
  last command and `processed = 0`. Offline, `time = frame / fps`, so the same
  video and config always give the same CSV (NFR-05).

## 8. Parameters (config/default.json)

| Section.key | Default | Meaning |
|---|---|---|
| roi.top_y / bottom_y | 0.58 / 1.0 | top and bottom of the trapezoid (fraction of frame height) — v0.2: top near the horizon |
| roi.top_left_x / top_right_x | 0.378 / 0.622 | top corners (fraction of frame width), on the lines to the vanishing point |
| roi.bottom_left_x / bottom_right_x | -0.4 / 1.4 | bottom corners (may be outside the frame) |
| roi.bird_width / bird_height | 320 / 720 | bird's-eye image size (tall = near + far road) |
| roi.horizon_auto | true | find the end of the visible road in each frame |
| roi.horizon_road_frac / horizon_run_rows / horizon_margin_px | 0.12 / 20 / 2 | horizon search (see §2) |
| roi.crop_enabled | true | v0.4: cut every frame at the fixed crop row (false = full frame) |
| roi.crop_margin_px | 12 | rows kept above the trapezoid top |
| detector.road_v_max / road_s_min | 105 / 50 | "is this the dark blue road" check |
| detector.road_check_frac | 0.2 | the road check looks only at the nearest 20% |
| detector.white_v_min / white_s_max | 120 / 70 | white paint color |
| detector.tophat_size / tophat_min | 31 / 50 | paint must be thin and brighter than its surroundings |
| detector.curb_s_min / curb_v_min | 90 / 90 | red / yellow curb color |
| detector.dash_max_length_px | 140 | dash length limit (bird px) |
| detector.dash_max_angle_deg | 60 | dash must point roughly ahead |
| detector.solid_min_length_px | 170 | solid edge line minimum length (bird px) |
| detector.line_max_thickness_px | 25 | thicker blobs are patches, not lines |
| detector.center_gate_px | 60 | search window around the previous center line |
| detector.half_lane_px | 140 | center-to-edge distance for REQ-06 (bird px) |
| detector.smoothing | 0.5 | weight of the previous path |
| detector.memory_frames | 3 | frames to bridge a dash gap |
| controller.resume_frames | 5 | REQ-26: frames in a row with the center line or both edges before driving again after a stop |
| controller.lookahead_near_frac | 0.30 | **Pure Pursuit lookahead** (near zone, main steering knob) |
| controller.wheelbase_px / steer_gain / max_steer_deg | 80 / 1.0 / 30 | steering scale |
| controller.kp_offset / kd_offset | 0.10 / 0.02 | PD term on the lateral offset |
| controller.lookahead_far_frac | 0.90 | far point for the bend ahead (far zone) |
| controller.curve_straight_deg / curve_sharp_deg | 8 / 35 | bend thresholds: straight / full curve |
| controller.plan_smoothing | 0.7 | weight of the previous frame's bend estimate |
| controller.inner_hug_offset | 0.5 | in a full curve, go this fraction of the way to the inner line (0 = off) |
| controller.speed_straight_max / speed_curve_min | 80 / 35 | Speed on a long straight / in a sharp curve |
| controller.brake_distance_frac | 0.8 | a curve closer than this (x bird height) gets the full slow-down |
| controller.min_visible_frac | 0.6 | full speed only if this much road ahead is visible |
| controller.slow_down | 0.3 | extra slow-down with sharp steering |
| controller.accel_per_s / decel_per_s | 40 / 150 | max Speed change per second, up / down |
| controller.lost_* | 0.5, 0.5 s, 50, 0.25–1.0 s | REQ-10 / REQ-11 |
| car.ip / port / send_rate_hz / watchdog_s | 172.16.11.1 / 23458 / 20 / 0.3 | starter code values, REQ-23 |
| car.throttle_max_byte | 0x96 (150) | throttle byte at Speed 100% — **tune on the car** |

## 9. Overlay (REQ-12, REQ-13)
- **Lane area** (translucent green) between the two edge lines (or center ± half
  lane where an edge is not seen), along the whole visible road.
- **Edge lines** (magenta) along the whole visible road.
- **Center line** (yellow): thick where real line pixels were seen, thinner where
  it is continued to the end of the visible road. Orange when the line is lost.
- **Target path** (cyan) when hugging the inner line in a curve.
- Red dot = Pure Pursuit point (near zone); blue dot = far point (far zone);
  orange line = end of the visible road when it is below the trapezoid top.
- Text: `Ahead: STRAIGHT / CURVE L nn deg / CURVE R nn deg`, `Wheel %`, `Speed %`,
  cue and state; bird's-eye debug view in the top-right corner.

A still image (`--image`) has no speed ramp, so it shows the planned Speed.

## 10. v0.2 results on recorded videos (offline, honest)
Videos: the 3 FPV videos in the course Drive folder (`2026110811243200.mp4`,
`2026110811251900.mp4`, `2026110811270800.mp4`, 1920x1080, 25 fps, about 30 s each,
driven by hand) and the starter repo video (`20260629103348.mp4`, lab floor, no track).

There are no labelled frames yet, so **REQ-04 accuracy is not measured**.

| Video | Frames | center | one_edge | edges | memory | lost | Ahead: STRAIGHT / CURVE L / CURVE R |
|---|---|---|---|---|---|---|---|
| 2026110811243200 | 893 | 86.3% | 6.3% | 0.2% | 4.5% | 2.7% | 756 / 40 / 73 |
| 2026110811251900 | 712 | 91.4% | 2.7% | 0% | 3.7% | 2.2% | 572 / 63 / 61 |
| 2026110811270800 | 736 | 91.3% | 3.8% | 0% | 4.6% | 0.3% | 605 / 80 / 49 |
| 20260629103348 (no track) | 1505 | 6.0% | 0.1% | 0% | 1.1% | 92.9% | — |

(v0.1: center 80–90%, lost 2–5%; no-track false tracking 9% → 7% in v0.2.)

By eye:
- The yellow line, edge lines and lane area now reach the far end of the road.
- When a curve is clearly visible ahead, `Ahead: CURVE L/R` appears and the
  planned Speed drops while the Wheel is still near straight, i.e. before the
  turn (e.g. `2026110811270800` frames 486–490: 76% → 51%). The cyan target
  moves to the inside of the curve.
- The bend estimate is noisy: the hand-driven car bounces and yaws a lot, so
  many curves are seen only for a few frames, and the dashes are seen only in
  the near half of the bird's-eye view in about half of the frames (motion blur).
- When the center line locks onto the wrong line while an edge line shows a curve,
  the target path and the yellow line disagree (sample 04). Clipping keeps the
  target inside the lane, but the steering is then wrong.
- On these videos the Speed sent is often limited by the steering limit and the
  ramp, not by the plan, because the recorded Wheel swings a lot (the car was
  driven by hand, not by this controller).

## 11. Known limitations and next steps
1. Label ~200 frames and measure REQ-04 (px error, % of frames). The SRS sets no pixel tolerance or share for REQ-04 (not specified, not measured).
2. The bend thresholds (8° / 35°) are in bird's-eye pixels, whose x and y
   scales differ; calibrate them on the car or in the simulator.
3. Lens (fisheye) distortion is not corrected; a one-time camera calibration
   would make the bird's-eye view (and the bend estimate) more accurate.
4. The videos were driven by hand, so they cannot show whether the control
   loop drives well (REQ-18): that needs the simulator (REQ-17) or the car.
5. Tune `lookahead_near_frac`, `steer_gain`, `kd_offset`, the speed limits,
   `inner_hug_offset` and `throttle_max_byte` on the car.
6. Measure fps and delay on the race laptop (NFR-02, NFR-03). On the box the
   pipeline alone runs at about 85 fps (640x360), video decoding not included.
7. Check whether the car firmware stops by itself when UDP stops (SRS 4.4).
