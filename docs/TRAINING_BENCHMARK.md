# Training mechanism and benchmark (To Do 7)

> DRAFT. Lines marked **TODO** still need a decision from the team.

## 1. What "training" means here
The car is driven by hand-written vision and control rules, not by a learned neural network. "Training" is therefore the loop that sets the rules' numbers from measurements:

1. **Calibrate the car** ([tools/calibrate_car.py](../tools/calibrate_car.py), launcher `calibrate_my_car.command`). It measures, for each car on this laptop: the delay from camera to wheels, the steering dead zone, the straight-ahead value, and the left and right turning circles. The results are saved per car in `calibration/`.
2. **Calibrate the board at start.** When a run starts on the board, the program samples the board's colour and balances the white of the picture, so the same code works in different rooms and light.
3. **Tune on recordings.** Every real run is saved (`original.mp4` + `commands.csv`). A changed rule is replayed on all saved runs ([tools/replay_run.py](../tools/replay_run.py), [tools/eval_full.py](../tools/eval_full.py)). It is kept only if it fixes the failing frames and does not change the frames of good runs.
4. **Tune in the simulator.** The same controller drives a simulated twin of the car and board (see section 2) with the measured delay and turning circles.
5. **Confirm on the real car.** A change counts only after it works on the real track ([why](HISTORY.md)).

**TODO:** do we also count the lap map (the car learns the track shape while driving, display only) as part of training?

## 2. Benchmark
### 2.1 In the simulator
| Tool | What it runs | Pass |
|---|---|---|
| [tools/bench_tracks.py](../tools/bench_tracks.py) | Every controller on 8 tracks (pink board, home board both ways, 5 small tracks) x several random seeds | A clean first lap: no wheel leaves the lane |
| [tools/sim_matrix.py](../tools/sim_matrix.py) | Seeds x delay x speed | The car drives the whole minute with no exit (so at least 1 lap) |
| [tools/sim_lap.py](../tools/sim_lap.py) | One 60 s run, with video | Laps in 60 s, exits |

### 2.2 On real videos
| Metric | From |
|---|---|
| Laps in 60 s, exits from the lane | The phone video from outside + the overlay video |
| Stops (line lost) and video freezes | `commands.csv`, `timing_summary.json` |
| % of frames where the lane was tracked (TRK) | the detection CSV |
| Long full wheel locks per minute (driving blind in a turn) | `commands.csv` |
| Time per frame (must stay well under 40 ms) | `timing.csv` |

**TODO:** pick 2-3 headline numbers for the results table (suggestion: laps in 60 s, exits per minute, % TRK).
