# Training Mechanism and Benchmark — mobilcar

Version 0.1 (draft), 2026-12-08, Haim Barby.

## 1. Purpose
This document is assignment ToDo 7: it defines how the car's control is
"trained" and how we measure whether it is good enough, in the simulator and on
real videos. The test strategy (ToDo 8) is a separate document.

**Traces to:** Ex4 assignment ToDo 7; [SRS](SRS.md) REQ-02, REQ-04, REQ-17,
REQ-18, REQ-25, NFR-01, NFR-02, NFR-03, NFR-05, NFR-06.

**Goal (from the assignment):** pass = one full lap in under 60 s without
leaving the lane; race goal = as many laps as possible in 1 minute.

## 2. What is "trained"
The algorithm is classic, not machine learning: lane detection from the
picture, then Pure Pursuit with a PD correction (see [ALGORITHM.md](ALGORITHM.md)).
There are no weights to learn. **Training means tuning a small set of numbers
in `config/default.json`** until the benchmark (§4) gives the best result.

| Group | Parameters (names as in `config/default.json`) | What they change |
|---|---|---|
| Looking ahead | `controller.lookahead_near_frac`, `controller.lookahead_far_frac` | how far ahead the car aims and how early it sees a curve |
| Steering | `controller.steer_gain`, `controller.max_steer_deg`, `controller.kp_offset`, `controller.kd_offset`, `controller.plan_smoothing` | how hard and how smoothly it turns |
| Speed | `controller.speed_straight_max`, `controller.speed_curve_min`, `controller.brake_distance_frac`, `controller.accel_per_s`, `controller.decel_per_s` | how fast on straights and in curves |
| Curve rules | `controller.curve_straight_deg`, `controller.curve_sharp_deg`, `controller.inner_hug_offset` | when a bend counts as a curve |
| Detection | `detector.white_v_min`, `detector.white_s_max`, `detector.tophat_min`, `detector.min_blob_area`, `detector.smoothing`, `detector.memory_frames` | which pixels count as line paint |
| Simulator only | `sim.steering_scale`, `sim.throttle_max`, `sim.lane_scale` | the simulator camera and car (SIMULATOR.md §4.5-4.6) |

Rules for tuning:
1. Change **one parameter at a time**, in a copy of the config (`--config my.json`), and re-run the same benchmark.
2. Keep a change only if the benchmark result gets better and no other result gets worse.
3. Tune on the **training set** (§4.3); check on the **check set**. A setting that only works on one track is not accepted (NFR-06: no re-tuning on a new track).
4. Write every kept change in the results table (§6) with the date and the config file name.

## 3. The training loop
```
change one parameter → simulator run → real-video replay → real car → results table
        ↑                                                                  |
        └────────────────── keep or undo, repeat ←─────────────────────────┘
```

| Step | Where | What is checked | Needs the car? |
|---|---|---|---|
| 1 | Simulator (Donkey, scene `warren`) | closed loop: laps, lap time, |cte|, hits | no |
| 2 | Real videos, offline | detection on real pictures and the commands it would send | no |
| 3 | Real car | the final proof: a lap under 60 s on the class track | yes |

- **Step 1, simulator.** The car drives in a closed loop: the simulator reacts
  to our commands. `sim_summary.json` reports laps, lap times, max and mean
  |cte| (distance from the lane center) and hits. Fast, repeatable, safe.
- **Step 2, real videos.** `python run.py --video <file>` runs the same pipeline
  on a recorded FPV video (REQ-02). This is **open loop**: the video does not
  react to the commands, so it can check detection and the plausibility of
  Wheel / Speed, but not whether the car stays in the lane.
- **Step 3, real car.** `--rtsp --drive` with a low speed first (README, "Before
  `--drive`"). Only this step can show a pass.

## 4. Benchmark
### 4.1 Metrics and pass thresholds
Values marked **(proposal)** are proposed in this document and still have to be
agreed; the others come from the SRS.

| # | Metric | How it is measured | Pass threshold | Source |
|---|---|---|---|---|
| M1 | Lap completed | lap counter (simulator) or start-line crossing (car) | at least 1 full lap | assignment |
| M2 | Lap time | `lap_times_s` in `sim_summary.json`; stopwatch / video on the car | **< 60 s** | assignment, REQ-18 |
| M3 | Laps in 1 minute | laps completed in a 60 s run | **≥ 1** (race goal: maximize) | assignment, REQ-18 |
| M4 | Stays in the lane | simulator: max \|cte\|; real video: share of frames with cue `lost` or stopped | sim: max \|cte\| ≤ 3 **(proposal)**; car: no wheel crosses an edge line | NFR-01, REQ-18 |
| M5 | Detection accuracy | center within TBD px of a hand label in at least TBD% of frames | TBD (no labels yet) | REQ-04, REQ-25 |
| M6 | Detection rate (no labels needed) | share of frames per cue: `center`, `edges`, `one_edge`, `memory`, `lost` | `lost` ≤ 3% of frames **(proposal)** | ALGORITHM.md §10 |
| M7 | Speed of the loop | processed frames per second | ≥ 15 fps | NFR-02 |
| M8 | Latency | frame arrival → command sent | ≤ 100 ms | NFR-03 |
| M9 | Smoothness | mean \|Wheel(t) − Wheel(t−1)\| over `commands.csv`, in % per frame | lower is better; no threshold yet (TBD) | **(proposal)** |

**Off-lane rule.**
- Car (NFR-01): leaving the lane means a wheel crosses an edge line.
- Simulator **(proposal)**: a frame with \|cte\| > 3 is off the lane. This is the
  value SIMULATOR.md §4.6 already used; SIMULATOR.md §7 item 5 and the SRS §4.4
  still list the rule as open. A run passes only if it has a full lap in under
  60 s and **no** off-lane frame.
- Real video **(proposal)**: there is no cte on a video, so a run is flagged when
  the cue is `lost` or the car stops (REQ-11) for more than 0.5 s in a row.

### 4.2 What is saved per run
`commands.csv` (`time,frame,wheel,speed,processed`) for every run; with
`--record` also `original.mp4` and `overlay.mp4`; simulator runs also
`sim_telemetry.csv` and `sim_summary.json`. M7 and M8 need the timing log
(`timing.csv`, written by a local tool that is **not in GitHub yet**); until it
is added, M7 and M8 are TBD.

### 4.3 Benchmark set
| Set | Where | Items |
|---|---|---|
| Training | simulator | scene `warren` |
| Check | simulator | scene `generated_track` (other scenes optional) |
| Training | real videos | the 3 course FPV videos `2026110811243200`, `2026110811251900`, `2026110811270800` (ALGORITHM.md §10) |
| Negative check | real video | `20260629103348` (lab floor, no track): the car must **not** follow a track that is not there, so `lost` should stay high |
| Final | real car | the class track, on the day |

Videos are kept in the course Drive folder, not in git (README).

## 5. Current results
Only numbers that are already in this repository.

**Simulator (Mac, 2026-12-01; SIMULATOR.md §4.6, §8).** The simulator
`real_time_factor` was 1.0.

| Scene | Run | Laps | Lap time (s) | Max \|cte\| | Off-lane frames (cte > 3) | Result by §4.1 |
|---|---|---|---|---|---|---|
| `warren` | `run_20261201_173105` | 1 | 38.61 | 0.48 | none (max 0.48) | pass |
| `warren` | `run_20261201_173418` | 1 | 38.68 | 0.51 | none (max 0.51) | pass |
| `warren` | `run_20261201_183640` | 1 | 41.79 | 1.35 | none (max 1.35) | pass |
| `generated_track` | `run_20261201_184455` | 2 | 30.99; 26.89 | 4.069 | 131 | **fail** (|cte| above 3 on 131 frames) |

Other `warren` runs counted a lap under 60 s but with \|cte\| above 3
(SIMULATOR.md §4.6). The recorded video of the first run is in
[media/sim_warren_lap.mp4](media/sim_warren_lap.mp4).

**Real videos, offline (ALGORITHM.md, section v0.6).** Center-line detection `center`
91.0% and 94.7% on `2026110811243200` and `2026110811270800`; `lost` 0.3% and
0.4%. The v0.2 table in ALGORITHM.md §10 lists the same videos with all cues.

**Real car: not measured yet (TBD).** No lap on the real car has been recorded
in this repository. Detection accuracy (M5), latency (M8) and fps (M7) are TBD.

## 6. Procedure and results table
1. Copy `config/default.json` to a new file, change **one** parameter (§2).
2. Simulator: start `donkey_sim` (SIMULATOR.md §2), then
   ```bash
   python run.py --sim warren --seconds 60 --record --config my.json
   python run.py --sim generated_track --seconds 60 --config my.json
   ```
   or `./run_sim.command warren 60`. Read `outputs/run_<date>_<time>/sim_summary.json`.
3. Real videos: for each video in §4.3
   ```bash
   python run.py --video <video.mp4> --config my.json
   ```
   Read `commands.csv`. The cue shares (M6) come from the same pipeline; today
   they are produced by a local script that is **not in GitHub yet**.
4. Real car (only after steps 2-3 pass, car on a stand first):
   `python run.py --rtsp --drive --record --config my.json`.
5. Add one row to the table, keep or undo the change.

| Date | Config | Changed | Where | Scene / video | Laps | Lap time (s) | Max \|cte\| | Lost % | Pass? | Kept? |
|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | |

## 7. Open points (TBD)
1. Off-lane rule in the simulator (\|cte\| > 3) and on videos is a proposal; the SRS §4.4 still lists the pixel tolerance and the % of frames (REQ-04/05/06) as TBD.
2. M5 needs labelled frames. None exist yet, so REQ-25 is not measured.
3. M7 / M8 need the timing log tool to be added to the repository.
4. The cue shares (M6) and the open-loop replay are done by local scripts; they are not in GitHub yet.
5. Real car: no benchmark run yet. The class track and laptop are not yet measured.
6. M9 (smoothness) has no threshold.
7. This document is not yet linked from the README or the SRS traceability matrix (SRS §4.3, to be filled with the test documents of ToDo 8).
