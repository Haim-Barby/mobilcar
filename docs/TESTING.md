# Testing strategy (To Do 8)

> DRAFT. Lines marked **TODO** still need a decision from the team.

We test at four levels, from fast and cheap to slow and real. A change moves to the next level only after it passes the one before.

| Level | What | How to run | When |
|---|---|---|---|
| 1. Unit tests | Detection, control, overlay, CSV and video output, car link, simulator link, each demo's rules. Road frames are drawn by the test (synthetic) with a known lane centre. | `.venv/bin/python -m pytest` | Every change |
| 2. Replay of real runs | A recorded run is fed again through the new code. Good runs must stay the same frame by frame; the failing frames must change. | [tools/replay_run.py](../tools/replay_run.py) | Every change to detection or control |
| 3. Simulator | The closed loop on 8 tracks x seeds, and with more or less delay and speed (see [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md)) | [tools/bench_tracks.py](../tools/bench_tracks.py) | Before a new demo goes to the car |
| 4. Real car | Full runs on the board, every run recorded | a launcher in [demo_run/](../demo_run/) | Last step; the only one that decides |

## Real car test protocol
1. Connect the laptop to the car's WiFi and check the wheels turn the right way.
2. Start the car on the board. Film the run with a phone from outside.
3. Run for at least 60 s. The run is saved in `outputs/` (original, overlay, CSV).
4. Write down: laps, exits and where on the track each exit happened.

**Pass:** one full lap in under 60 s without leaving the lane (the assignment minimum).
**Goal:** as many laps as possible in 60 s.

## Safety tests
- The car stops if commands stop (watchdog), if the video freezes, and on `q` / Ctrl+C.
- **TODO:** list the stop rules that are on in The Golden Demo.

## Lessons
- Replay is open loop: the video does not react to new commands. It shows what the code would decide, not where the car would go.
- The simulator passed versions that failed on the car, so the real car is the final test.
