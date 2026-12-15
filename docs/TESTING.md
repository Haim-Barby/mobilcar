# Testing strategy (To Do 8)

Version 1.0, 2026-12-15, Haim Barby. **Traces to:** [SRS](SRS.md) section 3; the benchmark metrics M1-M9 in [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md).

## 1. Approach
We test at four levels, from fast and cheap to slow and real. A change moves to the next level only after it passes the one before. Only level 4 can show that the car passes; levels 1-3 stop bad changes before they reach the car.

| Level | What is tested | How to run | Closed loop? | When | Pass |
|---|---|---|---|---|---|
| 1. Unit tests | detection, control, overlay, CSV and video output, car link and watchdog, video stream, simulator link, the rules of each demo | `.venv/bin/python -m pytest` | – | every change | all tests pass |
| 2. Replay of recorded runs | the new code on the exact frames of real runs | [tools/replay_run.py](../tools/replay_run.py), [tools/eval_full.py](../tools/eval_full.py) | no | every change to detection or control | the failing frames change; good runs stay the same frame by frame |
| 3. Simulator | the full loop on 8 tracks x 12 seeds, with the car's measured delay and turning circles | [tools/bench_tracks.py](../tools/bench_tracks.py), [tools/sim_matrix.py](../tools/sim_matrix.py) | yes | before a new demo goes to the car | no fewer clean first laps and no more exits than the current best version |
| 4. Real car | full runs on the board, every run recorded | a launcher in [demo_run/](../demo_run/) | yes | last step | the assignment rule (section 4.2) |

## 2. Level 1: unit tests
- **Synthetic frames.** Most tests draw their own road picture (dark road, white dashed centre line, solid edges) with a known lane centre, so the right answer is known exactly ([tests/synthetic.py](../tests/synthetic.py)).
- **Real cases.** Some tests rebuild the exact situation of a real run where a bug was found, so the bug cannot come back (for example, the single false detector jump that blocked the curve-side rule in run 19:44).
- **Fakes instead of hardware.** The car is replaced by a local UDP socket and the simulator by a fake TCP server, so the tests run on any laptop without a car.
- **Result (2026-12-14):** the commit that fixed the isolation bug reported 526 pass, 2 skipped, 0 fail. Measured again on b4455bf, 528 tests collected in 45 files: **Mac: 526 pass, 2 skipped, 0 fail; review machine: 525 pass, 2 skipped, 1 fail** (`test_plan_is_fast_enough_for_25_fps`, timing; review machine = a shared Linux box, Python 3.13). The one failure is `tests/test_lap_controller.py::test_plan_is_fast_enough_for_25_fps`, a performance test (it checks that one planning step takes under 30 ms) that can fail on a slower or busy machine. The test itself is unchanged. The 2 skipped tests replay old-car runs from 2026-12-08 (22:48 in `test_v15_s_exit_slow.py`, 23:20 in `test_v20_ff_steer.py`) whose recordings are not in git; they run only where those recordings exist.
- **Isolation.** Some demos add their rules to the shared detection classes for the whole program. A fixture in [tests/conftest.py](../tests/conftest.py) puts the classes back after every test, so one test can never change the result of another. (Before this fix, 6 tests in `test_v42_clamp_ramp.py` failed in the full run and passed alone.)

## 3. Levels 2 and 3
- **Replay** is open loop: the video does not react to the new commands. It shows what the new code would decide on the frames where the car failed, not where the car would have gone. Example: the curve-side rule (run 21:32) was replayed on 30 runs; all 6 spins changed side, and no frame of a good run changed.
- **Simulator** results per version are in [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md) section 5.2 (for example 92/96 clean first laps for demo 7).
- **Known gap:** some versions passed in the simulator and still failed on the car (the tight U-turns), so a simulator pass is never accepted on its own.

## 4. Level 4: the real car
### 4.1 Protocol
1. Charge the car. Connect the laptop to the car's WiFi.
2. Put the car on the board (it samples the board's colour in the first frames).
3. Film the whole run with a phone from outside.
4. Double-click the launcher. Let it run at least 60 s; stop with `q` or Ctrl+C.
5. The run folder opens by itself: `original.mp4`, `overlay.mp4`, `commands.csv`, `timing.csv`, and a detection CSV.
6. Write down laps in the first 60 s, exits, and where on the track each exit happened.
7. Run every version at least 3 times: the spread between runs of the same code is large.

### 4.2 Pass rule
- **Pass:** one full lap in under 60 s without a wheel crossing the edge line (NFR-01).
- **Race goal:** as many laps as possible in 60 s.

### 4.3 Results
See the race table in [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md) section 5.4 and the recordings in [races/](../races/).

## 5. Safety tests
The stop rules that are on in The Golden Demo:

| Rule | What happens | Requirement | Test |
|---|---|---|---|
| Lane lost | the detector has no lane estimate → Speed 0 until the lane is tracked again | REQ-11, REQ-26 | `test_controller.py`, `test_asg_engine.py` |
| Watchdog | no new frame or no new command for 0.3 s → Speed 0 | REQ-23 | `test_outputs.py`, `test_sim_link.py` |
| Frozen video | a stream that repeats the same picture does not count as new frames, so the watchdog stops the car | REQ-23 | `test_latency_tools.py` |
| Video drop | the UDP video falls back to RTSP and reconnects; no forward Speed until frames arrive | REQ-24 | `test_udp_video.py` |
| Operator stop | `q` or Ctrl+C sends Speed 0 at once | REQ-20 | by hand, every run |
| Speed cap | Speed ≤ 20.5 for the first 25 s, ≤ 22 after that | – | `test_pink30_detection.py` |

## 6. Traceability: requirement → test
| Requirement | Level 1 (unit test) | Levels 2-4 | Status |
|---|---|---|---|
| REQ-01 live video | `test_udp_video.py` | every car run | verified |
| REQ-02 recorded video, same pipeline | `test_outputs.py` | replay of every run | verified |
| REQ-03 road crop | `test_crop.py`, `test_lane_detector.py` | – | verified |
| REQ-04..06 centre line, two edges, one edge | `test_lane_detector.py`, `test_any_color.py`, `test_asg_engine.py` | course videos: centre found in 91.0 % / 94.7 % of frames | verified without hand labels (see REQ-25) |
| REQ-07, REQ-08 Wheel and Speed every frame | `test_controller.py`, `test_asg_engine.py` | `commands.csv` has a row per frame | verified |
| REQ-09 UDP to the car, no human | `test_outputs.py` | every car run | verified |
| REQ-10, REQ-22 lane lost: slow down, keep direction | `test_controller.py` | – | verified |
| REQ-11, REQ-26 stop when lost; restart after good frames | `test_controller.py`, `test_turn_fix.py`, `test_latency_comp.py` | stops counted per run (M6) | verified |
| REQ-12, REQ-13 overlay: yellow centre, Wheel, Speed | `test_outputs.py` | every `overlay.mp4` | verified |
| REQ-14..16 original video, overlay video, CSV | `test_outputs.py` | every run folder | verified |
| REQ-17 simulator, same pipeline | `test_sim_link.py` | Donkey sim and our simulator | verified |
| REQ-18 lap report | – | simulator: automatic; car: counted from the video | partly: by hand on the car |
| REQ-20 operator stop | – | `q` / Ctrl+C on every car run | verified |
| REQ-23 watchdog | `test_outputs.py`, `test_sim_link.py`, `test_latency_tools.py` | – | verified |
| REQ-24 reconnect | `test_udp_video.py` | seen on the car (video freezes) | verified |
| REQ-25 detection accuracy on labelled frames | – | – | not done: no labelled frames; M5 (TRK) used instead |
| NFR-01 one lap < 60 s in the lane | – | real car: 4 laps in 60 s with 0 lane exits (overhead video; run 21:16, pink board, the recorded class demo) | met |
| NFR-02 ≥ 15 fps | – | 24.9 fps (run 21:16) | verified |
| NFR-03 ≤ 100 ms frame → command | – | 10.5-17.7 ms mean in all races | verified |
| NFR-05 same video, same CSV | `test_outputs.py` (`test_same_input_same_csv`) | replay of good runs gives the same commands | verified |
| NFR-06 new track without re-tuning | – | simulator, 8 tracks; car on the pink and white boards | partly |
