# Training mechanism and benchmark (To Do 7)

Version 1.0, 2026-12-15, Haim Barby. (Version 0.1 of 2026-12-08, written before the real car drove, is in the git history.)

**Traces to:** Ex4 To Do 7; [SRS](SRS.md) REQ-02, REQ-04, REQ-17, REQ-18, REQ-25, NFR-01, NFR-02, NFR-03, NFR-05, NFR-06.
**Goal:** pass = one full lap in under 60 s without leaving the lane; race goal = as many laps as possible in 60 s.

## 1. What is "trained"
The car is driven by classic vision and control rules (lane detection, then pursuit steering; see [ALGORITHM.md](ALGORITHM.md)), not by a neural network. There are no weights to learn. **Training means measuring the car and the board, and tuning the numbers in the JSON config files until the benchmark (section 4) improves.** It has three parts:

| Part | What is learned | How | When |
|---|---|---|---|
| A. Car calibration | delay from camera to wheels, straight-ahead value, steering dead zone, turning circle per wheel value | [car_calibration/calibrate_car.py](../car_calibration/calibrate_car.py) (launcher `car_calibration/calibrate_my_car.command`); results in `car_calibration/results/<car>/` | once per car |
| B. Board calibration | the board's colour, so the picture is white-balanced to it | automatic, in the first frames of every run (start the car on the board) | every run |
| C. Rule tuning | thresholds, speeds and the rules for sharp turns, in `config/*.json` | the training loop (section 3) | after every recorded run with a problem |

### 1.1 Car calibration results (the car used in all races, 2026-12-09)
| Measured | Value |
|---|---|
| Camera delay, RTSP video | 0.52 s (p10-p90: 0.50-0.55 s, 29 samples) |
| Command to seen wheel motion | 0.52 s (servo itself: ~0.003 s, so almost all the delay is the video) |
| Camera delay, UDP video (used by The Golden Demo) | about 0.2 s |
| Processing time per frame | 12 ms |
| Turning circle, full left / full right | 23 cm / 20 cm (outer diameter) |
| Steering dead zone | no turn between bytes 0x78 and 0x88 |

**What this changed:** the first controllers assumed a 30° steering lock and no delay. With the measured values the car aims at where it will be when the command acts, and the simulator twin uses the same delay and turning circles. Moving the video from RTSP to UDP cut the delay from ~0.5 s to ~0.2 s.

## 2. Rules for tuning
1. Change **one thing at a time**, in a copy of the config, and keep the old demo runnable.
2. Re-run the benchmark (section 4). Keep the change only if the failing case gets better and **no good case gets worse**.
3. A setting that only works on one track is not accepted (NFR-06): the simulator check uses 8 tracks.
4. The real car decides. The simulator and replay only filter out bad changes before the car.
5. Commit every change in git with the run it was made for, so any version can be brought back.

## 3. The training loop
```
recorded run with a problem → find the frames where it went wrong → change one rule
      ↑                                                                    ↓
real car run (recorded)  ←  simulator, 8 tracks  ←  replay all recorded runs
```

| Step | Where | Closed loop? | What it shows | Tool |
|---|---|---|---|---|
| 1 | Recorded real runs | no (the video does not react) | what the new code would decide on the exact frames where the car failed, and that good runs stay the same | [tools/replay_run.py](../tools/replay_run.py), [tools/eval_full.py](../tools/eval_full.py) |
| 2 | Simulator: 8 tracks x 12 seeds, measured delay and turning circles | yes | laps, exits, stops | [tools/bench_tracks.py](../tools/bench_tracks.py), [tools/sim_matrix.py](../tools/sim_matrix.py) |
| 3 | Real car on the board | yes | the final answer | launchers in [demo_run/](../demo_run/) |

### 3.1 Example of one full cycle (2026-12-13)
1. **Problem.** Run 21:32 (base version) spun twice before the right U by the sign. The frames show the car blind in a turn, holding full LEFT, while the second detector had seen a sharp RIGHT turn.
2. **Change.** New rule "curve side": when the car is blind and locked to one side, but the curve detector saw a sharp turn the other way, lock to the curve detector's side (`universal_pink_curveside.json`, demo 2).
3. **Replay.** On 30 recorded runs: all 6 spins changed to the right side, and 0 frames of the good runs changed.
4. **Simulator.** 90/96 clean first laps, the same as the base version (no harm).
5. **Real car.** Run 21:59: about 5 laps in 94 s (Drive folder name), exits not measured; the rule fired once, at the sign hump, and saved that turn.

## 4. Benchmark
### 4.1 Metrics
| # | Metric | How it is measured | Pass |
|---|---|---|---|
| M1 | Lap completed | simulator lap counter; on the car, the overlay and the phone video | at least 1 lap |
| M2 | Lap time | simulator `lap_times_s`; on the car, the video | < 60 s |
| M3 | Laps in 60 s | as M1, in the first 60 s | ≥ 1; race goal: as many as possible |
| M4 | Stays in the lane | simulator: exits (a wheel leaves the lane); car: the video | 0 exits |
| M5 | Lane tracked (TRK) | share of frames where the detector tracks the lane (detection CSV) | higher is better |
| M6 | Stops | the car stops when the line is lost (speed 0 for ≥ 0.3 s after moving), from `commands.csv` | 0 |
| M7 | Blind full locks | wheel at full lock for ≥ 1.2 s (the car turning without seeing the lane), per minute, from `commands.csv` | lower is better |
| M8 | Loop time | frame in → command out, `timing_summary.json` | ≤ 40 ms (one frame at 25 fps) |
| M9 | Frame rate | `timing_summary.json` | ≥ 15 fps |

### 4.2 Benchmark sets
| Set | Where | Items |
|---|---|---|
| Simulator, closed loop | our simulator ([SIMULATOR.md](SIMULATOR.md)) | 8 tracks: the pink board (`pink_b`), the home board both ways, and 5 small tracks (oval, tight, U-turn, hairpin, chicane); 12 seeds each; delay 0.24 s; 40 s per run |
| Simulator, look | Donkey Car Simulator | scenes `warren` and `generated_track` |
| Real videos, open loop | the course FPV videos and all our recorded runs | detection rate (M5) and replay of new rules |
| Real car | the pink board, 70 x 100 cm | full runs, all recorded ([races/](../races/)) |

### 4.3 What is saved per run
`commands.csv` (`time,frame,wheel,speed,processed`, one row per video frame), `original.mp4`, `overlay.mp4`, `timing.csv` and `timing_summary.json` (M8, M9), and for newer demos a detection CSV (M5) and `lap_map.json` (laps seen by the map, display only).

## 5. Results
### 5.1 Simulator: the Donkey Car Simulator (2026-12-01)
| Scene | Run | Laps | Lap time (s) | Max \|cte\| | Result |
|---|---|---|---|---|---|
| `warren` | `run_20261201_173105` | 1 | 38.61 | 0.48 | pass |
| `warren` | `run_20261201_173418` | 1 | 38.68 | 0.51 | pass |
| `generated_track` | `run_20261201_184455` | 2 | 30.99; 26.89 | 4.07 | fail (off the lane on 131 frames) |

Video of the first run: [media/sim_warren_lap.mp4](media/sim_warren_lap.mp4).

### 5.2 Simulator: 8 tracks with the measured car (2026-12-14)
Each cell: clean first laps out of 12 runs, then exits. Delay 0.24 s, the car's measured turning circles.

| Config (demo) | pink board | home | home reversed | oval | tight | U-turn | hairpin | chicane | **Total clean** | **Exits** |
|---|---|---|---|---|---|---|---|---|---|---|
| `universal_pink` (base, demo 1) | 11, X4 | 12, X0 | 12, X0 | 12, X0 | 11, X2 | 12, X0 | 12, X0 | 8, X7 | 90/96 | 13 |
| `universal_pink_curveside` (demo 2) | 11, X3 | 12, X0 | 12, X0 | 12, X0 | 11, X3 | 12, X0 | 12, X0 | 8, X7 | 90/96 | 13 |
| `universal_pink_steady` (demo 7) | 12, X0 | 12, X1 | 11, X1 | 12, X0 | 11, X3 | 12, X0 | 12, X2 | 10, X4 | **92/96** | **11** |

No run stopped. The chicane is the hardest track for every version.

### 5.3 Real videos, open loop
Centre-line detection on the course FPV videos `2026110811243200` and `2026110811270800`: centre found in 91.0 % and 94.7 % of frames, lane lost in 0.3 % and 0.4 % ([ALGORITHM.md](ALGORITHM.md), v0.6).

### 5.4 Real car: recorded races on the pink board
Computed from each run's files. In the simulator, laps and exits are counted by the referee (sim referee, section 5.2). On the real car, laps and exits (M1-M4) are counted by hand from the overhead phone video, not from the CSV. `commands.csv` holds only time, frame, wheel, speed and processed, so it cannot show a lap or an exit. "Laps the map saw (lap map)" is what the lap map counted while driving; it is not an exit count. The map is display only and runs only in demos with map 19. The map's own off-line check (`room_map._classify_off_lines`, `lap_map.json`) describes only the one lap chosen for the map, so it is not an exit count for the whole run. Where the overhead count is not recorded in the repo, the value is "not measured". M6 and M7 were computed from `commands.csv` with the thresholds in section 4, and M8 from `timing_summary.json`; there is no script in the repo for this.

| Run | Demo | Length (s) | Stops (M6) | Blind locks / min (M7) | Loop time, mean (M8) | Laps the map saw (lap map) | Laps (overhead video) | Exits (overhead video) |
|---|---|---|---|---|---|---|---|---|
| **2026-12-14 21:16** | **The Golden Demo** | 78.8 | **0** | 7.6 | 13.5 ms | – (no map) | **4 in 60 s** (overhead video) | **0** (overhead video) |
| 2026-12-13 12:15 | base (demo 1) | 77.4 | 1 | 7.8 | 11.2 ms | – | not measured | not measured |
| 2026-12-13 13:23 | demo 1 + map | 55.2 | 0 | 9.8 | 11.4 ms | 3 (lap map) | not measured | 0 (seen by eye at the run) |
| 2026-12-13 14:29 | demo 1 + map | 58.6 | 0 | 9.2 | 10.8 ms | 4 (lap map) | not measured | not measured |
| 2026-12-13 17:17 | flip lock | 77.4 | 2 | 7.0 | 11.0 ms | – | not measured | not measured |
| 2026-12-13 21:32 | base (demo 1) | 64.2 | 2 | 8.4 | 10.5 ms | – | not measured | not measured |
| 2026-12-13 21:59 | curve side (demo 2) | 94.2 | 2 | 7.0 | 11.3 ms | – | not measured; about 5 laps (Drive folder name); overhead covers part of the run | not measured |
| 2026-12-14 12:34 | steady (demo 7) | 53.0 | 1 | 6.8 | 15.1 ms | – | not measured | not measured |
| 2026-12-14 13:25 | anchor (demo 9) | 62.5 | 0 | **4.8** | 16.1 ms | 3 (lap map) | not measured | not measured |
| 2026-12-14 15:41 | blip (demo 8) | 125.1 | 3 | 9.6 | 14.8 ms | 6 (lap map) | not measured | not measured |
| 2026-12-14 20:03 | demo 100 | 139.6 | 3 | 8.6 | 17.7 ms | 5 (lap map) | not measured | not measured |

**Exit and clean lap.** An exit is every time the car crosses an edge line, and each exit counts separately, even if the car then completes the lap. On the real car, NFR-01 defines leaving the lane as a wheel crossing an edge line, and exits are counted by hand from the overhead video. In the simulator, an exit is both front wheels or both rear wheels past an edge line ([simulator/app/sim/referee.py](../simulator/app/sim/referee.py)); the car is then put back on the centre line, stopped, and the run goes on, so every exit is counted. A clean lap is a completed lap with 0 exits. **Sources.** On the real car, lane exits are checked by hand from the overhead phone video (a phone video from above; on Drive for runs 01, 02, 06 and 09, see [races/](../races/)). In the simulator, laps and exits come from the referee (sim referee): on the pink board, 24/24 seeds drove a clean first lap with 0 exits (demo 9 anchor, [SIMULATOR.md](SIMULATOR.md) section 0.4); on 8 tracks x 12 seeds, clean first laps 90/96 with 13 exits (base, demo 1), 90/96 with 13 exits (curve side, demo 2) and 92/96 with 11 exits (steady, demo 7) (section 5.2). `room_map` (`room_map._classify_off_lines`) detects off-lines only in the one lap chosen for the map; it is a helper tool, not an exit count for the run. The white-board runs (Drive 08, 09, 10) have no lap map; their laps and exits are not measured. For Drive 09 the folder name says "U passed 4 of 4" (Drive folder name).

The Golden Demo run: lane tracked (M5) in 68.0 % of frames; frame rate (M9) 24.9 fps; 0 frozen frames.

**What the numbers say**
- **M8 and M9 pass in every run:** 10.5-17.7 ms per frame is well under the 40 ms between frames, so the laptop is never the bottleneck.
- **The real bottleneck is driving blind in sharp turns (M7):** every run has about 5-10 full locks (4.8-9.8) of more than 1.2 s per minute, because in the tight turns the lane leaves the camera's view.
- **Stops (M6) were 0 in 4 runs** (13:23, 14:29, 13:25 and The Golden Demo); The Golden Demo is the longest of them (78.8 s). It caps the speed at 20.5 for the first 25 s and at 22 after that.
- **The spread between runs is large:** the same code gave very different runs on different days. That is why one good run is not enough, and every version is judged on several runs.

## 6. Open points
1. Laps and exits per real run (M1-M4) are counted by hand from the overhead phone videos. They are filled in section 5.4 only for The Golden Demo (4 laps in 60 s, 0 exits, overhead video) and for the exits of run 2026-12-13 13:23 (0 exits, seen by eye at the run); the other runs are "not measured" until their overhead counts are recorded.
2. M5 (TRK) is in the detection CSV of the newer demos only.
3. Detection accuracy against hand-labelled frames (REQ-25) was not measured; M5 is used instead.
