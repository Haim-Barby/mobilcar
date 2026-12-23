# mobilcar: autonomous FPV RC car (Ex4: The Amazing Race)

A laptop watches the live video of a mini RC car, finds the lane, and steers the car around the track with no human in the loop.

**The Golden Demo** (side camera, with the car's own camera in the top-right corner):

https://github.com/user-attachments/assets/73dc85ff-8267-41ee-8f2c-f4f752d77e37

| Original camera | Overlay (lane centre + Wheel / Speed) |
|---|---|
| [Drive: 01_pink_2026-12-14_21-16_GOLDEN_DEMO_4laps / original.mp4](https://drive.google.com/file/d/1gK12RAy4z6uVwEKoT2kcVbJNaFQTXAHj/view?usp=share_link) | [Drive: 01_pink_2026-12-14_21-16_GOLDEN_DEMO_4laps / overlay.mp4](https://drive.google.com/file/d/1HQEM1f812eqaNh-PmJ1VdEeC6zhq5IgA/view?usp=share_link) |

**Best run (2026-12-14, 21:16, The Golden Demo):** **4 laps in the first 60 s** (overhead video), 78.8 s of driving, 0 stops. Videos and CSV of the 10 best runs (pink and white boards): [Google Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link).

## Repository map
Start here: this README (problem, scope, quick start), then the assignment checklist below.

| Folder / file | What it is | Status |
|---|---|---|
| [run.py](run.py), [run_demo17.py](run_demo17.py) | Command-line entries: overlay on a video, live car, simulator | active |
| [src/mobilcar/](src/mobilcar/) | Detection, control, overlay, recording, car link | active |
| [tools/](tools/) | Demo drivers (The Golden Demo runs [tools/pink30/drive.py](tools/pink30/drive.py)), simulator bench, replay and analysis tools ([README](tools/README.md)) | active |
| [config/](config/) | Parameters (JSON), one file per version ([README](config/README.md)). [config/archive/](config/archive/) holds the oldest versions | active; archive = history |
| [demo_run/](demo_run/) | Double-click launchers, one folder per board, plus the simulator launchers ([README](demo_run/README.md)); the final one is [demo_run/pink_board/The_Golden_Demo.command](demo_run/pink_board/The_Golden_Demo.command) | active |
| [car_calibration/](car_calibration/) | Measure a car: launchers, tools and results ([README](car_calibration/README.md)) | active |
| [simulator/](simulator/) | Our board simulator (camera, car model, tracks, referee) | active |
| [tests/](tests/) | pytest unit tests | active |
| [races/](races/) | Recorded races: CSV in git, videos on Drive ([README](races/README.md)) | active (results) |
| [docs/](docs/) | SRS, simulation review, simulator, algorithm, training, testing, results | active |
| [vendor/asg4/](vendor/asg4/) | Vendored detection and control code from ASG4_OOP | active (dependency) |
| [extras/](extras/) | Extra work: live track mapping, with the GIF shown below | extra |
| outputs/ | Run output folder, created when a run is saved; not in git | generated |
| [archive/](archive/) | Older work, kept for the record ([README](archive/README.md)): [archive/demos/](archive/demos/) (49 old launchers), [archive/frozen_pink_1215/](archive/frozen_pink_1215/) (frozen copy of the 12:15 code of 2026-12-13), [archive/run_demo10.py](archive/run_demo10.py) | historical |
| [docs/HISTORY.md](docs/HISTORY.md) | The old long README: version-by-version development log | historical |

Root files: [requirements.txt](requirements.txt), [pytest.ini](pytest.ini). AI tools: see [AGENTS.md](AGENTS.md).

## Assignment checklist (Ex4 To Do 1-11)
| # | To Do | Answered by | Evidence |
|---|---|---|---|
| 1 | Repository, problem and scope | This README, sections "The problem" and "Scope" | ok |
| 2 | SRS | [docs/SRS.md](docs/SRS.md) | ok |
| 3 | Review of simulations | [docs/SIMULATIONS.md](docs/SIMULATIONS.md) | ok |
| 4 | Optimal simulation | [docs/SIMULATOR.md](docs/SIMULATOR.md) section 0 and [simulator/](simulator/) | ok |
| 5 | Control loop in the simulation | [docs/SIMULATOR.md](docs/SIMULATOR.md) section 8, video [docs/media/sim_warren_lap.mp4](docs/media/sim_warren_lap.mp4), [docs/ALGORITHM.md](docs/ALGORITHM.md) | ok |
| 6 | Overlay on a real car video | Quick start step 1 ([run.py](run.py)); [The Golden Demo overlay video](https://drive.google.com/file/d/1HQEM1f812eqaNh-PmJ1VdEeC6zhq5IgA/view); overlay videos of the races are on Drive, linked from [races/](races/) | ok: overlay videos of the real car are on the public Drive folder |
| 7 | Training mechanism and benchmark | [docs/TRAINING_AND_BENCHMARK.md](docs/TRAINING_AND_BENCHMARK.md) | ok: in the simulator the referee counts laps and exits (sim referee). On the real car, laps and exits are counted by hand from the overhead phone video ([races/](races/): overhead videos of runs 01, 02, 06, 09). The Golden Demo: 4 laps in 60 s, 0 exits (overhead video). Run 2026-12-13 13:23: 0 exits (seen by eye at the run). The other real-car runs: not measured (no overhead count recorded yet) |
| 8 | Testing strategy | [docs/TESTING.md](docs/TESTING.md) and [tests/](tests/) | ok |
| 9 | Recorded races: original video, overlay video, CSV | [races/](races/) (CSV in git) and the [Drive folder](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) linked there | ok: CSV in git, videos on the public Drive folder |
| 10 | Recorded class demo | [The Golden Demo video](https://github.com/user-attachments/assets/73dc85ff-8267-41ee-8f2c-f4f752d77e37) at the top of this README | ok: The Golden Demo video is the recorded class demo |
| 11 | Conclusions | [docs/RESULTS.md](docs/RESULTS.md) | ok |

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

The launchers and the commands below use `.venv`, so create it once with the command above.

**Windows** (PowerShell; tested on Windows 11 with the real car in December 2026, see [windows/README.md](windows/README.md) for the differences from the Mac): install with `py -m venv .venv` and `.venv\Scripts\pip install -r requirements.txt`, then use `.venv\Scripts\python` wherever this README says `.venv/bin/python`. The `.command` launchers are Mac-only, so run the command inside them instead, e.g. The Golden Demo: `.venv\Scripts\python tools\pink30\drive.py --drive --no-map --config config\universal_pink_anchor.json --start-max-speed 20.5 --start-cap-s 25 --max-speed 22.0`.

Before a run with the real car, connect the laptop to the car's Wi-Fi.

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
- `commands.csv`: one row per video frame: `time,frame,wheel,speed,processed`

## Demos
| Folder | What it is |
|---|---|
| [demo_run/pink_board/](demo_run/pink_board/) | **The Golden Demo** (final version), plus the base version and two earlier steps |
| [demo_run/simulator/](demo_run/simulator/) | Donkey Car Simulator (2 tracks) and our own board simulator |
| [demo_run/white_board/](demo_run/white_board/), `black_*_board/` | Other boards (the black boards were tested in the simulator only) |
| [car_calibration/](car_calibration/) | Measure a new car before driving it: delay, straight-ahead, turning circles |

Every launcher is listed in [demo_run/README.md](demo_run/README.md).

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

## Extra: real-car runs on Windows (May Caspi)
Phone videos from above and the car's camera of real-car runs on Windows (2026-12-22), good runs and runs that left the lane: [Drive folder](https://drive.google.com/drive/folders/1ri2O8B_a-8NH2SU_ASEzmrAbCXNJEaLO?usp=drive_link). These runs were made with May's fork ([Maycaspi110/mobilcar](https://github.com/Maycaspi110/mobilcar), go.py race --fix 7 to 9), not with the code of this repository; they are not part of the results above. Differences between Windows and the Mac: [windows/README.md](windows/README.md).

## Extra: building the track map in real time
While it drives, the car also builds a map of the track from its own camera, with no map given in advance. After one lap the map closes and is saved, and the car keeps driving on it. Click the animation for the full video (86 s); details and the map from the real car are in [extras/live_track_mapping/](extras/live_track_mapping/).

[![Live track mapping in the simulator](extras/live_track_mapping/live_mapping.gif)](extras/live_track_mapping/live_mapping_simulator.mp4)

The full development log (every version, old demos and benchmarks) is in [docs/HISTORY.md](docs/HISTORY.md).

## Project layout
```
README.md  requirements.txt  pytest.ini
run.py  run_demo17.py   command-line entries (video / live car / simulator)

demo_run/         double-click launchers, one folder per board          (README inside)
car_calibration/  measure a car: launchers, tools and results            (README inside)
docs/             SRS, simulation review, simulator, algorithm, training, testing, results, history
races/            recorded races (CSV in git, videos on Drive)
extras/           extra work: live track mapping

src/mobilcar/     detection, control, overlay, recording, car link
config/           parameters (JSON), one file per version                 (README inside)
simulator/        our board simulator (camera, car model, tracks, referee)
vendor/asg4/      the lane engine used by src/mobilcar/asg_engine.py
tools/            demo drivers, simulator bench, replay and analysis     (README inside)
tests/            pytest unit tests

archive/          older demos and code, kept for the record              (README inside)
```

## Tests
```bash
.venv/bin/python -m pytest
```

## What we used
Python, OpenCV, NumPy, pytest, and the Donkey Car Simulator (not in git; see [docs/SIMULATOR.md](docs/SIMULATOR.md)). The car receives Wheel / Speed over UDP on every processed frame (about 25 a second), re-sent by a 20 Hz heartbeat.
