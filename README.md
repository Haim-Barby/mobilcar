# mobilcar — Autonomous FPV RC Car (Ex4: The Amazing Race)

## Problem
An FPV mini RC car streams live video over RTSP (WiFi). The system must drive
the car autonomously, with no human in the loop, and complete as many laps as
possible in 1 minute without leaving the lane. Minimum to pass: one full lap
in under 1 minute.

## Approach (scope)
- **Input:** live RTSP stream from the car; recorded videos for training and testing
  (same pipeline for both), and the Donkey Car Simulator (same pipeline again,
  see [docs/SIMULATOR.md](docs/SIMULATOR.md)).
- **Region of interest:** each frame is cropped to a trapezoid covering the road
  ahead, which removes the room, furniture and sky.
- **Primary cue:** the white dashed center line on the dark road.
- **Fallback:** when the dashed line is not visible, the lane center is estimated
  from the two solid edge lines, or from the nearest solid line in a turn.
- **Output:** Wheel 0–100% (50% = straight) and Speed 0–100% (no reverse),
  sent over UDP, plus an overlay with the lane center (yellow) and both values.
- **Line lost:** slow down and search in the last known direction; stop if the
  line is not found within a time limit (TBD).
- **Generality:** any track with a dark road and a white center line; no prior map.

## Out of scope
Reverse driving, obstacle avoidance, other cars on the track.

## Status
v0.2 — lane-following algorithm with look-ahead: the view reaches close to the
horizon, the lane is drawn along the whole visible road, the speed rises on
long straights and drops **before** curves, and in a curve the car moves toward
the inner solid line. Steering is Pure Pursuit + a small PD term. Tested offline
on the course FPV videos; not yet tested on the physical car. The web app (REQ-19..21) is not built yet.
Details: [docs/ALGORITHM.md](docs/ALGORITHM.md).

v0.5 — simulator link (ToDo 4): `python run.py --sim` drives the Donkey Car
Simulator with the same pipeline as the car (`sim_link.py`). The link works;
the simulator tracks still do not look exactly like the mat (grey road,
yellow center line); the detector follows them by contrast — see
[docs/SIMULATOR.md](docs/SIMULATOR.md) §4 and §7.

v0.5 — the center line is found by contrast in any color (white on the mat,
yellow in the simulator), and a solid center line between two lines is
accepted. Course videos: 88.8% / 91.6% center (v0.4: 86.3% / 91.3%). The
simulator camera is matched to the car's and its yellow paint becomes white.
On the Mac, at `real_time_factor` 1.0, `warren` completed laps under 60 s,
and `generated_track` recorded two laps (30.99 s and 26.89 s). Details and
the |cte| notes are in [docs/SIMULATOR.md](docs/SIMULATOR.md).

v0.4 — fixed crop: every frame is cut at one fixed row, 12 px above the top of
the ROI trapezoid (640x360 → 640x164). The detector never used anything above
that row, so driving is unchanged, the crop costs ~0 ms (the v0.3 per-frame
road crop cost ~9 ms), and every frame and video has the same size.
`original.mp4` and `overlay.mp4` are both this crop. Also in v0.4: the car
gets Speed 0 when the control loop stops giving fresh commands (not only when
frames stop), after a line-lost stop it drives again only after 5 good frames
in a row, and videos are saved only with `--record`.

## One click: simulator + our code (Mac)
Put the simulator in `sim/` (`sim/DonkeySimMac/donkey_sim.app`, see
[docs/SIMULATOR.md](docs/SIMULATOR.md)), then **double-click `run_sim.command`**
in Finder, or in Terminal:

```bash
./run_sim.command                  # generated_track, until you press q in the window
./run_sim.command warren 60        # another scene, 60 seconds
```

It creates `.venv` the first time, starts the simulator, drives it with
`run.py --sim --record` (window open, `q` = stop), closes the simulator and
opens the run folder: `overlay.mp4`, `original.mp4`, `commands.csv`,
`sim_telemetry.csv`, `sim_summary.json` (laps, lap times, real-time factor).

## Quick start
You need Python 3.9+.

```bash
git clone https://github.com/Haim-Barby/mobilcar
cd mobilcar
pip install -r requirements.txt
python run.py --video path/to/fpv_video.mp4
```

The result is in `outputs/run_<date>_<time>/`:
- `commands.csv` — one row per frame: `time,frame,wheel,speed,processed` (always)

With `--record` (v0.4: videos are not saved by default, only when you want
them, e.g. the final demo) also:
- `overlay.mp4` — the video with the lane center (yellow), edge lines (magenta),
  lane area (green), target path in curves (cyan), the lookahead point (red),
  the far point (blue), the ROI (cyan), `Ahead: STRAIGHT / CURVE L / CURVE R`
  and the `Wheel` / `Speed` values
- `original.mp4` — camera frames before drawing the overlay. Simulator runs keep the full 16:9 view. Real-car runs use the configured road crop.
  Both videos have one frame per camera frame (live too) and play at the
  measured stream speed.

Training videos: the course Drive folder
(https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k).
Videos are not stored in git.

## Usage

| Command | What it does |
|---|---|
| `python run.py --video race.mp4` | Offline run on a recorded video. **Never sends anything to the car.** |
| `python run.py --video race.mp4 --show` | Same, and shows the overlay while it runs (`q` = quit). |
| `python run.py --video race.mp4 --record` | Same, and also saves `original.mp4` + `overlay.mp4`. |
| `python run.py --video race.mp4 --every 2` | Processes every 2nd frame (simulates a slower laptop). |
| `python run.py --image frame.png` | One still image → `outputs/frame_overlay.png`. |
| `python run.py --rtsp` | Live from the car (`rtsp://172.16.11.1/live/ch00_1`), **watch only** — no commands are sent. |
| `python run.py --rtsp --drive` | Live, and **drives the car** over UDP. `q` / Ctrl+C stops the car. |
| `python run.py --rtsp --drive --record` | Live, drives the car, and saves both videos (the demo run). |
| `python run.py --sim` | Drives the **Donkey Car Simulator** (start `donkey_sim` first) with the same pipeline as the car. |
| `python run.py --sim warren --seconds 60` | Another simulator scene, for one minute. |
| `python run.py --rtsp rtsp://OTHER/URL` | Live from another stream URL. |
| `python run.py --video race.mp4 --config my.json` | Use other parameters. |

Every run saves `commands.csv`; add `--record` to also save `original.mp4` and `overlay.mp4`.

**Before `--drive`:** connect the laptop to the car's WiFi, put the car on a
stand (wheels in the air), check that the wheels turn the right way, then start
with a low `car.throttle_max_byte` in the config.

## Configuration
All numbers are in [`config/default.json`](config/default.json): ROI trapezoid and
horizon, detection thresholds, near / far lookahead, curve thresholds
(`curve_straight_deg`, `curve_sharp_deg`), speeds (`speed_straight_max`,
`speed_curve_min`, `brake_distance_frac`, `accel_per_s`), inner-line hugging
(`inner_hug_offset`), line-lost timeout, car IP / port.
Copy it, change values, and pass it with `--config`. The meaning of every
parameter is in [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Tests
```bash
pip install pytest
python -m pytest
```
The tests use synthetic road frames (dark road, white dashed center line,
solid edge lines) with a known lane center.

## Project structure
```
run.py                     command line entry point
config/default.json        all parameters
src/mobilcar/
  config.py                loads the JSON config
  roi.py                   fixed crop, trapezoid ROI, horizon, bird's-eye warp (REQ-03)
  lane_detector.py         center line / edge lines detection (REQ-04..06)
  controller.py            far zone speed plan, inner-line hug, Pure Pursuit + PD,
                           line-lost logic (REQ-07, 08, 10, 11, 22, 26)
  overlay.py               full lane / center line, Ahead, Wheel / Speed (REQ-12, 13)
  recorder.py              overlay video, original video, CSV (REQ-14..16)
  car_link.py              UDP packets to the car + 300 ms watchdog (REQ-09, 23)
  pipeline.py              video / image / live / simulator runs, reconnect (REQ-01, 02, 24)
  sim_link.py              Donkey Car Simulator over TCP: frames in, Wheel / Speed out (REQ-17)
tests/                     pytest unit tests on synthetic frames
docs/SRS.md                requirements
docs/ALGORITHM.md          how the algorithm works, parameters, REQ trace
docs/SIMULATIONS.md        review of existing simulators (ToDo 3)
docs/SIMULATOR.md          the simulator we use and how to run it (ToDo 4)
```


## What we used

| What | What it is for |
|---|---|
| Python 3.9+ | The control program (`run.py`, `src/mobilcar`). |
| OpenCV (`opencv-python`) | Read the RTSP stream and recorded videos, resize to 640×360, bird's-eye warp, lane detection, draw the overlay. |
| NumPy | Image arrays, line fits and the controller. |
| pytest | Unit tests on synthetic road frames and a fake simulator server. |
| Donkey Car Simulator (Unity `sdsandbox`, v22.11.06) | The FPV simulation for ToDo 4 and 5. Same Wheel / Speed pipeline as the car. The app is not in git; download it from the [gym-donkeycar releases](https://github.com/tawnkramer/gym-donkeycar/releases) into `sim/`. |
| JSON over TCP (`src/mobilcar/sim_link.py`) | Talks to that simulator directly. The PyPI `gym-donkeycar` package from 2019 does not run on current Python. |
| Recorded course FPV videos | Offline overlay and detection checks (ToDo 6, assignment item 2a). Not stored in git. |
| UDP `172.16.11.1:23458`, about 20 Hz | Wheel / Speed commands to the real car. **Not yet tested on the physical car.** |
