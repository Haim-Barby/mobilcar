# AGENTS.md: notes for AI tools and new readers

## Purpose
mobilcar drives an FPV mini RC car autonomously (Ariel University, Intro to Software Engineering, Ex4 "The Amazing Race"): as many laps as possible in 1 minute without leaving the lane; minimum to pass is one full lap in under 1 minute. A laptop reads the car's camera, finds the lane, and sends Wheel / Speed over UDP. Python, OpenCV, NumPy.

## Where to start
1. [README.md](README.md): problem, scope, repository map, assignment checklist, quick start.
2. [docs/RESULTS.md](docs/RESULTS.md): final result (The Golden Demo, run 2026-12-14 21:16: 4 laps in the first 60 s).
3. [docs/ALGORITHM.md](docs/ALGORITHM.md): the control loop of the final version.

## Entry points
- Overlay on a recorded video (no car needed): `.venv/bin/python run.py --video path/to/video.mp4 --show --record`
- `run.py --help` lists all options (video, image, RTSP, simulator).
- Final real-car demo: [demo_run/pink_board/The_Golden_Demo.command](demo_run/pink_board/The_Golden_Demo.command), which runs `tools/pink30/drive.py` with `config/universal_pink_anchor.json`. It needs the car.
- Our board simulator: [simulator/](simulator/), see [docs/SIMULATOR.md](docs/SIMULATOR.md) section 0 and `tools/sim_lap.py`.

## Setup and tests
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```
pytest collects only `tests/` (see `pytest.ini`). One test, `tests/test_lap_controller.py::test_plan_is_fast_enough_for_25_fps`, is a performance test and can fail on a slow or busy machine.

## Folders that are history: do not treat as current code
- `archive/`: older work ([archive/README.md](archive/README.md)). It holds `archive/demos/` (49 old launchers; the tests read them, so do not move them), `archive/frozen_pink_1215/` (a frozen copy of older code, used only by one archived launcher) and `archive/run_demo10.py`.
- `config/archive/`: old parameter files. Some old tools and tests still load them.
- `docs/HISTORY.md`: old development log; demo numbers there are historical.
- `vendor/asg4/` and `simulator/` are third-party or simulator code, not the main pipeline.

## Other folders
- `car_calibration/`: launchers, tools and results for measuring a car.
- `demo_run/`: current launchers; `demo_run/simulator/run_sim.command` starts the Donkey Car Simulator.
- `extras/live_track_mapping/`: extra work, live track mapping.

## Rules for changes
- Do not delete or move earlier versions, archives or backups.
- Do not commit the class-list spreadsheet (`.xlsx` is ignored by git) or any secret.
- Run outputs and videos go to `outputs/` and are not committed (`*.mp4` is ignored, except `docs/media/sim_warren_lap.mp4` and `extras/live_track_mapping/live_mapping_simulator.mp4`).

## Data formats
- `commands.csv` (every run, in `races/<date_time>/`): one row per video frame, about 25 frames per second. Columns: `time,frame,wheel,speed,processed`.
  - `time`: seconds from the start of the run.
  - `frame`: frame number, starting at 0, no gaps.
  - `wheel`: steering 0-100, 50 = straight, above 50 = right.
  - `speed`: 0-100, forward only; 0 = stopped.
  - `processed`: 1 if the command was computed on this frame, 0 if the frame repeats the last command.
- `demo30_detection.csv` (only `races/20261214_211621/`): detection log, one row per processed frame: `time,state,tier,conf,source,curve_source,board_frac,ref_r,enh_ms,wheel,speed`.
- Each run folder also has `original.mp4` and `overlay.mp4` (not in git; on Drive) and sometimes `lap_map.png`.
- Config files are JSON in `config/`.
