# mobilcar — Autonomous FPV RC Car (Ex4: The Amazing Race)

## Problem
An FPV mini RC car streams live video over RTSP (WiFi). The system must drive
the car autonomously, with no human in the loop, and complete as many laps as
possible in 1 minute without leaving the lane. Minimum to pass: one full lap
in under 1 minute.

## Approach (scope)
- **Input:** live RTSP stream from the car; recorded videos for training and testing
  (same pipeline for both). A simulator is planned at a later stage.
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
on the course FPV videos; not yet tested on the physical car. The web app (REQ-19..21) and the simulator
(REQ-17) are not built yet. Details: [docs/ALGORITHM.md](docs/ALGORITHM.md).

v0.3 — road crop: every frame is cut to the road (from a few pixels above the
road end down to the bottom), so the people and the room are not in the videos
at all and about half of the pixels are gone. `original.mp4` (live, and now
also offline) and `overlay.mp4` are both this crop. The road end is held over
a few frames, so a road seen a moment ago is not cut when one frame loses the
far road (see "Crop algorithm" in docs/ALGORITHM.md).

## Quick start
You need Python 3.9+.

```bash
git clone https://github.com/Haim-Barby/mobilcar
cd mobilcar
pip install -r requirements.txt
python run.py --video path/to/fpv_video.mp4
```

The result is in `outputs/run_<date>_<time>/`:
- `overlay.mp4` — the video with the lane center (yellow), edge lines (magenta),
  lane area (green), target path in curves (cyan), the lookahead point (red),
  the far point (blue), the ROI (cyan), `Ahead: STRAIGHT / CURVE L / CURVE R`
  and the `Wheel` / `Speed` values
- `original.mp4` — the camera frames cropped to the road (v0.3), no overlay
- `commands.csv` — one row per frame: `time,frame,wheel,speed,processed`

Training videos: the course Drive folder
(https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k).
Videos are not stored in git.

## Usage

| Command | What it does |
|---|---|
| `python run.py --video race.mp4` | Offline run on a recorded video. **Never sends anything to the car.** |
| `python run.py --video race.mp4 --show` | Same, and shows the overlay while it runs (`q` = quit). |
| `python run.py --video race.mp4 --every 2` | Processes every 2nd frame (simulates a slower laptop). |
| `python run.py --image frame.png` | One still image → `outputs/frame_overlay.png`. |
| `python run.py --rtsp` | Live from the car (`rtsp://172.16.11.1/live/ch00_1`), **watch only** — no commands are sent. |
| `python run.py --rtsp --drive` | Live, and **drives the car** over UDP. `q` / Ctrl+C stops the car. |
| `python run.py --rtsp rtsp://OTHER/URL` | Live from another stream URL. |
| `python run.py --video race.mp4 --config my.json` | Use other parameters. |

Every run also saves `original.mp4`: the camera video cropped to the road (v0.3; live runs used to save the full frame).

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
  roi.py                   trapezoid ROI, horizon, bird's-eye warp (REQ-03)
  lane_detector.py         center line / edge lines detection (REQ-04..06)
  controller.py            far zone speed plan, inner-line hug, Pure Pursuit + PD,
                           line-lost logic (REQ-07, 08, 10, 11, 22)
  overlay.py               full lane / center line, Ahead, Wheel / Speed (REQ-12, 13)
  recorder.py              overlay video, original video, CSV (REQ-14..16)
  car_link.py              UDP packets to the car + 300 ms watchdog (REQ-09, 23)
  pipeline.py              video / image / live runs, reconnect (REQ-01, 02, 24)
tests/                     pytest unit tests on synthetic frames
docs/SRS.md                requirements
docs/ALGORITHM.md          how the algorithm works, parameters, REQ trace
```

