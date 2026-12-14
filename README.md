# mobilcar: autonomous FPV RC car (Ex4: The Amazing Race)

A laptop watches the live video of a mini RC car, finds the lane, and steers the car around the track with no human in the loop.

**The Golden Demo** (side camera, with the car's own camera in the top-right corner):

https://github.com/user-attachments/assets/73dc85ff-8267-41ee-8f2c-f4f752d77e37

| Original camera | Overlay (lane centre + Wheel / Speed) |
|---|---|
| [Drive: 01_pink_..._GOLDEN_DEMO / original.mp4](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) | [Drive: 01_pink_..._GOLDEN_DEMO / overlay.mp4](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) |

**Best run (2026-12-14, 21:16, The Golden Demo):** **4 laps in the first 60 s**, 78.8 s of driving, 0 stops. Videos and CSV of the 10 best runs (pink and white boards): [Google Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link).

## The problem
An FPV mini RC car streams its camera over WiFi. The system must drive it around the track for as many laps as possible in 1 minute without leaving the lane. To pass, it must complete one full lap in under 1 minute.

## Scope
- **In scope:** the live camera stream, lane detection, steering and speed commands (forward only), an overlay video, a CSV of all commands, and the same pipeline on recorded videos and in a simulator.
- **Out of scope:** reverse, obstacles, other cars on the track.

## Quick start
You need Python 3.9 or newer and a Mac or Linux laptop.

```bash
git clone https://github.com/Haim-Barby/mobilcar
cd mobilcar
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

**1. Overlay on a video (no car needed).** This draws the lane centre in yellow and writes Wheel and Speed on every frame.
```bash
.venv/bin/python run.py --video path/to/fpv_video.mp4 --show --record
```

**2. Simulator.** Our board simulator is included ([simulator/](simulator/)). Double-click [demo_run/simulator/demo3_sim_universal.command](demo_run/simulator/demo3_sim_universal.command) or see [docs/SIMULATOR.md](docs/SIMULATOR.md) section 0.

**3. The real car.** Connect the laptop to the car's WiFi, put the car on the track, and double-click
[demo_run/pink_board/The_Golden_Demo.command](demo_run/pink_board/The_Golden_Demo.command). Press `q` or Ctrl+C to stop.

Each run is saved in `outputs/run_<date>_<time>/`:
- `original.mp4`: the camera video
- `overlay.mp4`: the same video with the overlay
- `commands.csv`: one row per video frame: `time,frame,wheel,speed`

## Demos
| Folder | What it is |
|---|---|
| [demo_run/pink_board/](demo_run/pink_board/) | **The Golden Demo** (final version), plus the base version and two earlier steps |
| [demo_run/simulator/](demo_run/simulator/) | Donkey Car Simulator (2 tracks) and our own board simulator |
| [demo_run/white_board/](demo_run/white_board/), `black_*_board/` | Other boards (the black boards were tested in the simulator only) |

## Documents (assignment To Do list)
| # | Item | Where |
|---|---|---|
| 1 | Problem and scope | this README |
| 2 | SRS | [docs/SRS.md](docs/SRS.md) |
| 3 | Review of simulations | [docs/SIMULATIONS.md](docs/SIMULATIONS.md) |
| 4 | Our simulation | [docs/SIMULATOR.md](docs/SIMULATOR.md) |
| 5 | Control loop | [docs/ALGORITHM.md](docs/ALGORITHM.md) |
| 6 | Overlay | Quick start step 1 and [races/](races/) |
| 7 | Training and benchmark | [docs/TRAINING_AND_BENCHMARK.md](docs/TRAINING_AND_BENCHMARK.md) |
| 8 | Testing strategy | [docs/TESTING.md](docs/TESTING.md) |
| 9 | Recorded races | [races/](races/) |
| 10 | Class demo | [The Golden Demo video](https://github.com/user-attachments/assets/73dc85ff-8267-41ee-8f2c-f4f752d77e37) |
| 11 | Results and conclusions | [docs/RESULTS.md](docs/RESULTS.md) |

## Extra: building the track map in real time
While it drives, the car also builds a map of the track from its own camera, with no map given in advance. After one lap the map closes and is saved, and the car keeps driving on it. Click the animation for the full video (86 s); details and the map from the real car are in [extras/live_track_mapping/](extras/live_track_mapping/).

[![Live track mapping in the simulator](extras/live_track_mapping/live_mapping.gif)](extras/live_track_mapping/live_mapping_simulator.mp4)

The full development log (every version, old demos and benchmarks) is in [docs/HISTORY.md](docs/HISTORY.md).

## Project layout
```
run.py            command-line entry (video / live car / simulator)
src/mobilcar/     detection, control, overlay, recording, car link
config/           parameters (JSON); config/archive/ = old versions
demo_run/         double-click launchers, one folder per board
simulator/        our board simulator (camera, car model, tracks, referee)
tools/            drivers, simulator bench, replay and analysis tools
tests/            pytest unit tests
races/            selected recorded runs (CSV in git, videos on Drive)
docs/             SRS, reviews, algorithm, tests, results, history
extras/           extra work: live track mapping
```

## Tests
```bash
.venv/bin/python -m pytest
```

## What we used
Python, OpenCV, NumPy, pytest, and the Donkey Car Simulator (not in git; see [docs/SIMULATOR.md](docs/SIMULATOR.md)). The car receives Wheel / Speed over UDP at about 25 commands per second.
