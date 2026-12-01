# Simulator — mobilcar (ToDo 4)

Version 0.1, 2026-12-01. Follows the review in [SIMULATIONS.md](SIMULATIONS.md)
(ToDo 3). Traces to SRS REQ-17, REQ-18, REQ-23, REQ-24, NFR-06.

## 1. Decision
**Donkey Car Simulator** (Unity `sdsandbox`, release v22.11.06), driven through
its **TCP API directly**, not through the Gym wrapper.

- The control pipeline is the same as on the car: the same frame reader,
  lane detector, controller, heartbeat and watchdog. Only the two ends change:
  `SimCapture` gives camera frames like `cv2.VideoCapture`, and `SimLink`
  sends Wheel / Speed like `CarLink`, as a `control` message instead of a UDP
  packet (`src/mobilcar/sim_link.py`).
- No new Python package is needed (JSON over a TCP socket, about 300 lines).
  The PyPI `gym-donkeycar` (1.0.13) is from 2019 and does not run on current
  Python (it uses `asyncore`); the GitHub version adds `gym` and other packages.

## 2. How to run
1. Download the simulator for your computer from the
   [gym-donkeycar releases](https://github.com/tawnkramer/gym-donkeycar/releases)
   (v22.11.06: `DonkeySimWin.zip`, `DonkeySimMac.zip`, `DonkeySimLinux.zip`),
   unzip it and start `donkey_sim` (on Linux / Mac: `chmod +x` first).
   Or set `sim.exe_path` in the config and `run.py` starts it.
2. Run:

```bash
python run.py --sim                         # scene from the config (generated_road)
python run.py --sim warren --seconds 60     # another scene, one minute
python run.py --sim --record                # also save original.mp4 / overlay.mp4
```

Outputs in `outputs/run_<date>_<time>/`: `commands.csv` (as on the car),
`sim_telemetry.csv` (`time, sim_time, sim_frame, cte, speed, hit, laps`, one
row per frame, aligned with `commands.csv`) and `sim_summary.json` (laps,
lap times, best lap, max / mean |cte|, hits, real-time factor).

## 3. Answers to the open points of the review (SIMULATIONS.md §6)
All checked by running the Linux simulator on 2026-12-01.

| # | Open point | Result |
|---|---|---|
| 1 | Screenshots vs the course video | Done, see §4. **None of the tracks looks like the mat.** |
| 2 | Gym wrapper or Unity TCP API (C-2 real time) | TCP API. The simulator keeps driving the car with the last command; the pipeline reads the newest frame as on RTSP. See §5 for a condition on the computer. |
| 3 | Camera size and FOV | `cam_config` works: the simulator sends 640×360 frames, the pipeline size. FOV, camera height and tilt are in the config (`sim.fov`, `cam_offset_y`, `cam_rot_x`), **not yet matched** to the car camera. |
| 4 | Lap counter | The simulator sends `collision_with_starting_line` (with a time stamp) at each start-line crossing; `SimSession` counts laps and lap times from it (crossings less than `min_lap_s` apart are ignored). |

Also checked: steering +1 turns right (yaw grows), so Wheel > 50 % = right
holds with `steering_sign = +1`; Speed 0 sends `brake = 1`. Scenes in this
release: `generated_road`, `warehouse`, `sparkfun_avc`, `generated_track`,
`roboracingleague_1`, `waveshare`, `mini_monaco`, `warren`, `circuit_launch`,
`mountain_track`.

## 4. Look: the main gap (C-4)

![course video vs generated_road](img/course_vs_sim.jpg)

![tracks](img/sim_tracks.jpg)

| | Course mat | Simulator tracks checked |
|---|---|---|
| Road | dark blue-grey mat | light grey asphalt (`generated_road`, `generated_track`), grass (`warren`), concrete floor (`roboracingleague_1`) |
| Center line | **white, dashed** | **yellow** (solid on `generated_road`, dashed on `warren`), or none (`roboracingleague_1`) |
| Edges | white / red-white / yellow curbs | white lines |
| Camera | very low, horizon about half way | higher, more road and sky |

**The v0.4 detector does not work on them as they are** (still images, one
frame each):

![detector on sim frames](img/sim_detector_v04.jpg)

- `generated_road`, `warren`: `lost` — the road fails the "dark road" check and
  a yellow line is not a center-line dash.
- `roboracingleague_1`: `center`, but on the checkered start line, not a lane
  line.

So the simulator gives new layouts, real-time control and steering / throttle
(C-1..C-3), but not the look of the mat (C-4). This is the open decision of
ToDo 4, see §7.

## 5. Real time needs a fast enough computer
The simulator advances its clock by 0.05 s per rendered frame. On a computer
that renders 20 fps or more it runs in real time. On a slower one it runs in
slow motion, and the timing (latency, watchdog, lap times) no longer matches
the car. `sim_summary.json` reports `real_time_factor` = simulator seconds per
wall-clock second; `run.py` warns below 0.8.

On the CPU-only build machine (2 cores, no GPU) it rendered about 0.2-0.4 fps
(`real_time_factor` 0.011): good for checking the protocol, not for driving.
The class laptop has to be measured (TBD).

## 6. Tests
`tests/test_sim_link.py` runs against a fake simulator that speaks the same
protocol: the scene handshake, the camera config, frames, Wheel / Speed
mapping, laps from the start line, the REQ-23 watchdog through the simulator,
an unknown scene, no simulator, and a full `run_sim` through the live pipeline.
Run against the real simulator: `generated_road` and `warren` loaded, frames
went through the pipeline and the commands were applied.

## 7. Open points (TBD)
1. **C-4, the look** — decide: (a) make the detector work on these tracks too
   (yellow center line, grey road), (b) convert the simulator image to look like
   the mat before the pipeline, (c) a custom track or a changed simulator
   build, or (d) build our own simulator from the mat. Owner: Haim.
2. Match the camera (`sim.fov`, `cam_offset_y`, `cam_rot_x`) to a course frame.
3. Measure `real_time_factor` on the class laptop.
4. Match `sim.throttle_max` to the real car's speed (Speed 100 % = ? m/s).
5. Off-lane rule for the benchmark (REQ-18): what |cte| counts as leaving the lane.
