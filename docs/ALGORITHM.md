# mobilcar — Lane-following algorithm v0.6

Version 0.6, 2026-12-01 (edge side from the car). Version 0.5, 2026-12-01 (any-color center line). Version 0.4, 2026-12-01 (fixed crop, safety). Version 0.3, 2026-12-01 (road crop).
Version 0.2, 2026-11-30. Traces to [SRS v0.2](SRS.md).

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
1. Label ~200 frames and measure REQ-04 (px error, % of frames) — fills the SRS TBDs.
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
8. Build the phone web page (REQ-19..21).
