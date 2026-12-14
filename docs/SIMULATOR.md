# Simulator — mobilcar (ToDo 4)

Version 1.0, 2026-12-14: section 0 is the simulator we used to tune the real car. Sections 1-8 (v0.2, 2026-12-01) describe the Donkey Car Simulator, used first. Follows the review in [SIMULATIONS.md](SIMULATIONS.md) (ToDo 3). Traces to SRS REQ-17, REQ-18, REQ-23, REQ-24, NFR-06.

## 0. The simulator we use for the real car (v1.0)
### 0.1 Why we moved on from Donkey
The Donkey Car Simulator (sections 1-8) runs our pipeline in a closed loop, but it is not like our car: a grey road with a yellow line, a big car, no measured delay, and tracks much wider than the board. Our first versions drove it well and then failed on the real board in the tight turns. To be close to the real video **and** to the way the real car moves, we needed the real board, the real car's turning and the real delay.

### 0.2 What we use
Our FPV board simulator, in [simulator/](../simulator/) (camera renderer, car model, noise model, referee and tracks), driven by [tools/sim_lap.py](../tools/sim_lap.py). What makes it close to our car:

| Part | How it matches the real car |
|---|---|
| **Track** | Traced from a photo of our real board, 70 x 100 cm, 1 cm steps ([tools/trace_pink_board.py](../tools/trace_pink_board.py); files in `simulator/app/sim/tracks/`): `pink_b` (the pink board), `x_home` and `x_home_rev` (the first home board, both ways). |
| **Camera picture** | Each frame is drawn from the car's position with a pinhole camera at the car's height, pitch and field of view, so the lane appears where it appears in the real video. |
| **Car motion** | The turning limits measured on our car (`SIM_CAR_SET=max_steer_left_deg=20.7,max_steer_right_deg=24.5`; the default car file is our first, faulty car). |
| **Delay** | 0.24 s from frame to wheels, close to the measured delay with UDP video (section 1.1 of [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md)). |
| **Noise** | Frame gaps, processing time and line dropouts are sampled from a model fitted on real recorded runs. |
| **Referee** | Counts laps and exits. An exit = both front or both rear wheels past an edge line, the same rule as on the board. |
| **Same code** | The same detection and control code as the car; only the camera and the car link are replaced. |

To check that a rule is not tuned to one board, every version also runs on 5 small tracks at the real car's scale (oval, tight, U-turn, hairpin, chicane) that were never used for tuning.

### 0.3 How to run
Everything is in this repository (no download needed).

```bash
# one run with video, the pink board, 60 s (also: double-click demo_run/simulator/demo3_sim_universal.command)
SIM_CAR_SET=max_steer_left_deg=20.7,max_steer_right_deg=24.5 .venv/bin/python tools/sim_lap.py \
  --config config/universal_pink_anchor.json --track pink_b --latency 0.24 --seeds 0 --seconds 60 --video --out outputs/sim_pink
# the benchmark: 8 tracks x 12 seeds
SIM_CAR_SET=max_steer_left_deg=20.7,max_steer_right_deg=24.5 .venv/bin/python tools/bench_tracks.py outputs/bench \
  config/universal_pink_anchor.json --seeds 0 1 2 3 4 5 6 7 8 9 10 11 --latency 0.24
```

### 0.4 Results
On the pink board, 24/24 seeds drove a clean first lap with 0 exits (demo 9 anchor, the steering of The Golden Demo). On all 8 tracks: 90-92 of 96 first laps clean, depending on the version. Full table: [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md) section 5.2.

### 0.5 How close is it? (honest limits)
- **The board colour is not simulated.** The simulator draws a white board with dark lines. The pink board, light and shadows were tested on real recordings instead (replay, and [tools/surface_trials.py](../tools/surface_trials.py), which repaints a real recording in other board colours).
- **The car model is kinematic.** It has no slip and no motor dead zone, so a lower speed in a turn changes nothing in the simulator, while on the car it does.
- **The tightest U-turns are at the car's physical limit.** Small differences in the turning circle decide them. Versions that passed in the simulator sometimes failed there on the car, so the real car is always the final test.
- **The camera geometry far ahead is only approximate** (the real lens is a fisheye; the simulator camera is a pinhole).

## 1. Decision (v0.2: Donkey Car Simulator)
**Donkey Car Simulator** (Unity `sdsandbox`, release v22.11.06), driven through
its **TCP API directly**, not through the Gym wrapper.

- The control pipeline is the same as on the car: the same frame reader,
  lane detector, controller, heartbeat and watchdog. Only the two ends change:
  `SimCapture` gives camera frames like `cv2.VideoCapture`, and `SimLink`
  sends Wheel / Speed like `CarLink`, as a `control` message instead of a UDP
  packet (`src/mobilcar/sim_link.py`).
- No new Python package is needed (JSON over a TCP socket, about 300 lines).
  The PyPI `gym-donkeycar` (1.0.13) is from 2019 and does not run on current
  Python (it uses `asyncore`); the GitHub version adds `gym` and other packages.

## 2. How to run
1. Download the simulator for your computer from the
   [gym-donkeycar releases](https://github.com/tawnkramer/gym-donkeycar/releases)
   (v22.11.06: `DonkeySimWin.zip`, `DonkeySimMac.zip`, `DonkeySimLinux.zip`),
   unzip it and start `donkey_sim` (on Linux / Mac: `chmod +x` first).
   Or set `sim.exe_path` in the config and `run.py` starts it.
2. Run:

```bash
python run.py --sim                         # scene from the config (generated_road)
python run.py --sim warren --seconds 60     # another scene, one minute
python run.py --sim --record                # also save original.mp4 / overlay.mp4
```

Outputs in `outputs/run_<date>_<time>/`: `commands.csv` (as on the car),
`sim_telemetry.csv` (`time, sim_time, sim_frame, cte, speed, hit, laps`, one
row per frame, aligned with `commands.csv`) and `sim_summary.json` (laps,
lap times, best lap, max / mean |cte|, hits, real-time factor).

## 3. Answers to the open points of the review (SIMULATIONS.md §6)
All checked by running the Linux simulator on 2026-12-01.

| # | Open point | Result |
|---|---|---|
| 1 | Screenshots vs the course video | Done, see §4. **None of the tracks looks like the mat.** |
| 2 | Gym wrapper or Unity TCP API (C-2 real time) | TCP API. The simulator keeps driving the car with the last command; the pipeline reads the newest frame as on RTSP. See §5 for a condition on the computer. |
| 3 | Camera size and FOV | `cam_config` works: the simulator sends 640×360 frames, the pipeline size. v0.2: camera matched by eye to a course frame, see §4.1. |
| 4 | Lap counter | The simulator sends `collision_with_starting_line` (with a time stamp) at each start-line crossing; `SimSession` counts laps and lap times from it (crossings less than `min_lap_s` apart are ignored). |

Also checked: steering +1 turns right (yaw grows), so Wheel > 50 % = right
holds with `steering_sign = +1`; Speed 0 sends `brake = 1`. Scenes in this
release: `generated_road`, `warehouse`, `sparkfun_avc`, `generated_track`,
`roboracingleague_1`, `waveshare`, `mini_monaco`, `warren`, `circuit_launch`,
`mountain_track`.

## 4. Look: the main gap (C-4)

![course video vs generated_road](img/course_vs_sim.jpg)

![tracks](img/sim_tracks.jpg)

| | Course mat | Simulator tracks checked |
|---|---|---|
| Road | dark blue-grey mat | light grey asphalt (`generated_road`, `generated_track`), grass (`warren`), concrete floor (`roboracingleague_1`) |
| Center line | **white, dashed** | **yellow** (solid on `generated_road`, dashed on `warren`), or none (`roboracingleague_1`) |
| Edges | white / red-white / yellow curbs | white lines |
| Camera | very low, horizon about half way | higher, more road and sky |

**The v0.4 detector does not work on them as they are** (still images, one
frame each):

![detector on sim frames](img/sim_detector_v04.jpg)

- `generated_road`, `warren`: `lost` — the road fails the "dark road" check and
  a yellow line is not a center-line dash.
- `roboracingleague_1`: `center`, but on the checkered start line, not a lane
  line.

So the simulator gives new layouts, real-time control and steering / throttle
(C-1..C-3), but not the look of the mat (C-4). v0.2 closes part of the gap:

### 4.1 Onboard camera

Straight sections of `2026110811270800.mp4` show the lane converging near
mid-height. The simulator approximates that view with a 72° vertical field
of view and 1° downward pitch. The mount offsets (Y 0.35, Z 1.3) clear the
body at the bottom of the frame. These are visual estimates in simulator units.

The live overlay and recordings use the full 16:9 frame. The detector still
uses the road trapezoid. Its vanishing point is at (0.5, 0.488) and its
width is scaled by 0.76 for the lane geometry observed at the Warren start.
On simulator turf, the colored-edge mask requires bright paint with local
contrast. This keeps the yellow-green ground from merging with the lane edges.

![Onboard camera at the Warren start](img/sim_camera.jpg)

### 4.2 Yellow → white (v0.2, `sim.recolor_yellow`)
The simulator's look is built into the app, so the center lines cannot be made
white dashed there. `SimCapture` turns yellow paint white before the pipeline:
yellow (hue 12-32, saturated) **and** brighter than its surroundings, then
isolated specks removed. Yellow-green grass has the same hue but is not
brighter than the grass around it (`warren`: 0.8% of the pixels change, the
lines). By default the solid stripe stays solid (`sim.dash_center = false`):
it is a lane divider, so pairing it with the adjacent road edge gives the
center of the lane the car is in. Optional dash conversion remains available
for tracks whose stripe is the desired driving center.

![recolor: before / after](img/sim_recolor.jpg)

### 4.3 The detector (v0.5, see ALGORITHM.md)
The center line is found by contrast in any color, a solid center line between
two solid lines is accepted, and in the simulator the horizon uses the color of
the road just ahead (grey asphalt is not the mat). The course videos did not
get worse (88.8% / 91.6% center, v0.4: 86.3% / 91.3%).

### 4.4 Closed loop: our code drives the simulator — not yet (v0.2)
Run on `generated_road`, 200 frames = 10 s of simulator time, with the full
pipeline deciding Wheel / Speed (lockstep on simulator time, so valid even on
the slow build machine):

![closed loop](img/sim_closed_loop_v05.jpg)

1. The car starts in the right lane; the center line is on its left. It steers
   to it at full lock (Wheel 0%) and crosses the road at a steep angle.
2. It leaves the road on the left (|cte| 3 m after 3.5 s, 42 m after 10 s).
3. On the sand beside the road the detector still reports `center` on sand
   texture, so the car does not stop.

Cues: center 60%, one_edge 15%, memory 14%, lost 11%. Two causes, both work
for the next stage (ToDo 5): (a) the trapezoid / bird's-eye mapping was set for
the course camera; the simulator camera is similar but not equal, so the line
angle and the steering are exaggerated — the ROI has to be calibrated for the
simulator camera (or the camera matched more closely); (b) the "is this a road"
check (`is_dark_road`) passes on sand, so a lost road is not detected.

### 4.5 Bugs found in closed loop and fixed (v0.3, 2026-12-01)
All in simulator runs only (`pipeline.apply_sim_settings`); the car's settings
are unchanged (course videos still 88.8% / 91.6% center).

| # | Bug | Fix |
|---|---|---|
| 1 | The trapezoid was built around the car camera's vanishing point (row 185 of 360); the sim camera's is at row 194, so the trapezoid top was 15 rows from the horizon, the far road was hugely stretched and straight lines looked like curves -> oversteer | `move_trapezoid_to_vp`: the same trapezoid around the sim vanishing point (`sim.vp_x` 0.508, `vp_y` 0.538, measured on `waveshare`) |
| 2 | The car starts on the checkered start line, sees no line, never moves | start creep: before ANY line was seen, 20% straight for at most 3 s (`sim.start_creep_*`; off for the car) |
| 3 | The solid yellow stripe was alternately treated as a center cue or an edge, causing target jumps | Earlier fix: optionally convert it to white dashes (`recolor_yellow(dash=True)`). The simulator now defaults to keeping it solid and centering between it and the adjacent road edge; see §4.6, item 10 |
| 4 | Steering at full lock swung the car (the sim car turns sharper) | `sim.steering_scale` 0.4, `throttle_max` 0.25 |
| 5 | Sunlit patches between tree shadows passed as paint | sim paint is V >= 220 after the recolor: `sim.paint_v_min` 210 keeps 100% of the paint and 6% of that noise |

Rendering: `-screen-quality Fastest` and a 320×180 camera image give 2.3 fps
instead of 0.33 on the CPU-only build machine (`sim.quality_args`, `img_w/h`).

### 4.6 More bugs fixed, and the status (2026-12-01, later)

| # | Bug | Fix |
|---|---|---|
| 6 | One sim lane is ~460 px in the bird's-eye view (the mat's: 140): one edge line put the center far too close to it, and both edges were never in view | `widen_trapezoid` by `sim.lane_scale` 3.3: the lane comes out at the mat's width |
| 7 | A single edge line got the wrong side when the previous estimate drifted | `detector.edge_side_from_car` (also on the car, see ALGORITHM v0.6: the course got better) |
| 8 | `generated_track` changes its road texture per load (tan, grey, pinkish); a light road failed the dark-mat check and nothing was detected | `sim.road_check` false (the car keeps the check) |
| 9 | The far edge of the simulator ROI ended well below the horizon | `sim.roi_top_gap` brings the ROI closer to the horizon so it sees a little farther ahead; the car ROI and calibrated lane width are unchanged |
| 10 | The solid yellow divider was followed as the lane center, pulling the car toward the neighboring lane | Keep it solid and pair it with the nearest road edge; their midpoint is the driven lane center (`sim.dash_center` false, simulator-only `detector.solid_center` false) |
| 11 | Planning looked only 90% of the bird's-eye view ahead | `sim.lookahead_far_frac` extends the planning point to 96%; the car keeps its 90% setting |
| 12 | The camera pointed 8° upward while the ROI vanishing point was calibrated for a different scene | Set `sim.cam_rot_x` to 0° and align the sim ROI vanishing point at the image center (`sim.vp_x`, `sim.vp_y` = 0.5, 0.5) |

Closed-loop runs on `generated_track` after these fixes (first frame where
|cte| > 3, i.e. off the road):

| steering_scale / throttle_max | on the road for | note |
|---|---|---|
| 0.4 / 0.25 | 112 frames (5.6 s) | straights fine (both edges, Speed ~80%); too little steering for the first sharp curve |
| 1.0 / 0.25 | 71 frames | swings |
| 0.7 / 0.25 | 90 frames | |
| **0.6 / 0.15** | **149 frames (7.4 s)** | the default now |

**Status (Mac, 2026-12-01):** the simulator lap counter recorded laps at
`real_time_factor` 1.0. On `warren`, three runs completed one lap under 60 s
with |cte| well below 3: 38.61 s (max |cte| 0.48), 38.68 s (0.51) and
41.79 s (1.35). Other `warren` runs also counted a lap under 60 s but |cte|
went above 3. On `generated_track` (`outputs/run_20261201_184455`) the counter
recorded two laps, 30.99 s and 26.89 s, mean |cte| 1.087, but |cte| went
above 3 on 131 frames (max 4.069). The table above treated |cte| > 3 as off
the road; the off-lane rule is still open (REQ-18, §7). Not yet tested on
the physical car.

## 5. Real time needs a fast enough computer
The simulator advances its clock by 0.05 s per rendered frame. On a computer
that renders 20 fps or more it runs in real time. On a slower one it runs in
slow motion, and the timing (latency, watchdog, lap times) no longer matches
the car. `sim_summary.json` reports `real_time_factor` = simulator seconds per
wall-clock second; `run.py` warns below 0.8.

On the CPU-only build machine (2 cores, no GPU) it rendered about 0.2-0.4 fps
(`real_time_factor` 0.011): good for checking the protocol, not for driving.
On this Mac it measured `real_time_factor` 1.0. The class laptop: not measured.

## 6. Tests
`tests/test_sim_link.py` runs against a fake simulator that speaks the same
protocol: the scene handshake, the camera config, frames, Wheel / Speed
mapping, laps from the start line, the REQ-23 watchdog through the simulator,
an unknown scene, no simulator, and a full `run_sim` through the live pipeline.
Run against the real simulator: `generated_road` and `warren` loaded, frames
went through the pipeline and the commands were applied.

## 7. Open points: status on 2026-12-14
These points were written on 2026-12-01 about the Donkey Car Simulator (sections 1-6). Status now:
1. **Closed loop in the Donkey simulator (`4.4 / `4.6):** answered by the recorded lap in section 8 (ToDo 5): `warren`, 1 lap in 38.61 s. Donkey was later replaced for tuning the real car by our own board simulator (section 0), whose referee counts laps and exits.
2. C-4 decided 2026-12-01 (Haim): recolor in the sim link + detector by contrast (done, `4.2-4.3). The Donkey simulator still draws most center lines solid. Our board simulator draws the real board traced from a photo (section 0.2).
3. On this Mac, `real_time_factor` is 1.0. The class laptop: not measured.
4. Match `sim.throttle_max` to the real car's speed (Speed 100 % = ? m/s): not done for Donkey. Our board simulator uses the turning limits measured on the car (section 0.2); a speed match in m/s is not documented.
5. Off-lane rule for the benchmark (REQ-18): settled in our board simulator. An exit = both front or both rear wheels past an edge line (`simulator/app/sim/referee.py`, section 0.2).

## 8. ToDo 5: control loop in the simulation — recorded lap

ToDo 5: "Given a simulation video, design a control loop framework for driving
the car in the simulation." The video below is a recorded run of our control
loop (§1: the same lane detector, controller, heartbeat and watchdog as on the
car) driving the Donkey Car Simulator on `warren`. The simulator's lap counter
recorded one full lap.

**Video:** [media/sim_warren_lap.mp4](media/sim_warren_lap.mp4) — the overlay
video of the whole 60 s run (H.264, 640×360, 7.1 MB). The overlay shows the
detected lane lines, the yellow target (lane center), "Ahead: STRAIGHT /
CURVE", and Wheel / Speed in %. The checkered start line is in view at the
start (about 2 s) and again when the lap is completed (about 41 s).

| Run | Scene | Laps | Lap time | Max \|cte\| | Mean \|cte\| | Hits | real_time_factor |
|---|---|---|---|---|---|---|---|
| `outputs/run_20261201_173105` (Mac, 2026-12-01 17:31) | `warren` | 1 | 38.61 s | 0.48 | 0.079 | none | 1.0 |

Source: `sim_summary.json` of that run. The lap counter goes from 0 to 1 at
41.53 s of the recording; the lap is timed between two start-line crossings
(§3, item 4).
`commands.csv` of the run (Wheel / Speed per frame) is in
[media/sim_warren_lap_commands.csv](media/sim_warren_lap_commands.csv).

Reproduce (with the simulator in `sim/`, §2):

```bash
demo_run/simulator/run_sim.command warren 60            # starts the simulator, then: python run.py --sim warren --record --seconds 60
python run.py --sim warren --seconds 60 --record
```
