# Review of Existing FPV Car Simulators — mobilcar

Version 1.0, 2026-12-14, Haim Barby (review written 2026-12-01 as v0.1; v1.0 closes the open points with the results in [SIMULATOR.md](SIMULATOR.md) section 3).

## 1. Purpose
This document is assignment ToDo 3: a short technical review of existing
simulators for an FPV RC car. It does not choose a simulator and it does not
describe how to connect one to the control pipeline. That is ToDo 4.

**Traces to:** Ex4 assignment ToDo 3; assignment item 2b; SRS REQ-17, REQ-18,
NFR-06.

## 2. Criteria
The simulator is reviewed against four criteria.

| ID | Criterion | Source |
|---|---|---|
| C-1 | New track layouts the algorithm has not seen | NFR-06; README "any track", "no prior map" |
| C-2 | Real time: the car keeps moving if the control is late, as the real car does | Assignment 2b (real-time control); car UDP about 20 Hz; NFR-03 |
| C-3 | FPV view of a small RC car; the command is steering and throttle, mappable to Wheel / Speed | Assignment 2b; REQ-17 |
| C-4 | Camera image as similar as possible to the course FPV video | Assignment 2b |

C-4 was not in the first comparison. The course video is a printed indoor mat:
dark asphalt, a dashed white center line, yellow edge markings, a checkered
start line, colorful scenery beside the road, and the room above the road. The
camera sits very low. The pipeline works at 640×360. The road crop and the lane
detector were built for this look.

Also relevant later, not a must for this review: lap time and laps per minute
(REQ-18), and KISS.

## 3. Simulators reviewed

### 3.1 Donkey Car Simulator (`gym-donkeycar` + Unity `sdsandbox`)
**Fits C-1, C-2, C-3 best among the existing simulators reviewed.**

- Built for small RC cars with a front camera. The action is steering and
  throttle, so it maps to Wheel / Speed.
- The simulator is a Unity process with Unity physics and graphics. It can run
  as its own process. Donkey documents telemetry at about 20 Hz.
- Track variety: `donkey-generated-track-v0`, generated roads, warehouse,
  Mini Monaco, Warren, Thunderhill, Circuit Launch, and others. Tracks can be
  imported without rebuilding the simulator.
- Camera field of view is set in `cam_config` (`fov`).
- Gym `info` includes `last_lap_time` in seconds.
- Install: a simulator binary for Windows, macOS or Linux, and
  `pip install gym-donkeycar`. The project also documents installing from the
  GitHub repository.

**Corrections and open checks**
- The default Gym image is 120×160×3, not the car's 1080p and not the
  pipeline's 640×360. A larger camera was not checked in a run.
- `env.step()` in the Gym wrapper waits for the next observation. "The car
  keeps driving if the algorithm is slow" holds for the Unity process when it
  is not paused for the client. It is not automatic in a lockstep `step()`
  loop. This project uses the Unity TCP API directly, not the Gym wrapper ([SIMULATOR.md](SIMULATOR.md) section 3).
- A lap *count* was not in the Gym `info` example checked (`cte`, `pos`,
  `speed`, `hit`, `last_lap_time`). Lap count: the simulator sends `collision_with_starting_line` at each start-line crossing, and our `SimSession` counts laps from it ([SIMULATOR.md](SIMULATOR.md) section 3).
- Visual match to the printed mat (C-4): checked with screenshots ([SIMULATOR.md](SIMULATOR.md) section 4). None of the Donkey tracks looks like the mat
  with a course frame. Donkey documents a white center line on the generated
  track. That is not the same as this mat's dashed center, yellow edges,
  checker and room.

### 3.2 MetaDrive
Strongest of the group at C-1: it can generate many different road maps.
It provides RGB images and a first-person view, and installs with pip. The
roads are urban, full-scale, with intersections and several lanes. The loop is
synchronous: the simulator waits for `step()`, so real time (C-2) has to be
built. It is a poor match for C-3 and C-4 (not this small RC car, not this
mat). Backup if more track variety is required.

### 3.3 Duckietown
Visually the closest of the group to a dark road with a dashed center line and
edge lines. The center line is yellow, not white. The robot is differential
drive, not steering. The previous version is marked obsolete; Duckiematrix is
still beta. Weak on C-3 and on KISS.

### 3.4 AWS DeepRacer, CARLA, Webots
More realistic, and much heavier (Docker, ROS or a GPU). Not KISS.

## 4. Comparison

| Simulator | C-1 new tracks | C-2 real time | C-3 FPV RC steer / throttle | C-4 like the course video | KISS |
|---|---|---|---|---|---|
| Donkey Car Simulator | Yes | Unity process can; Gym `step()` is typically lockstep | Yes | No (screenshots, SIMULATOR.md section 4) | Yes |
| MetaDrive | Strongest | No; must be built | No | No | Medium |
| Duckietown | Some | Not assessed here | No | Partial | No |
| DeepRacer, CARLA, Webots | Yes | Varies | Varies | No | No |

## 5. Finding of this review
Among existing simulators, Donkey Car Simulator is the closest fit to C-1, C-2
and C-3. MetaDrive is the backup if more track variety is needed. This is not
the ToDo 4 decision. C-4 was answered later: Donkey does not look like the mat, and the project moved to its own board simulator ([SIMULATOR.md](SIMULATOR.md) sections 0 and 4).

## 6. Open points: closed
All five points were answered by running the simulator on 2026-12-01 ([SIMULATOR.md](SIMULATOR.md) section 3).
1. Screenshot compared with a course FPV frame: done. None of the Donkey tracks looks like the mat (SIMULATOR.md section 4).
2. Gym wrapper or Unity TCP API: the TCP API is used (SIMULATOR.md section 3).
3. Camera size and FOV: the simulator sends 640×360 frames, the pipeline size (SIMULATOR.md section 3).
4. Lap counter: available through `collision_with_starting_line`; `SimSession` counts laps from it (SIMULATOR.md section 3).
5. ToDo 4, choose a simulator: done. Donkey was used first; the simulator used to tune the real car is our own board simulator in [simulator/](../simulator/) (SIMULATOR.md section 0).

## 7. References
- Ex4 assignment, "The Amazing Race: Real-time Autonomous Control of RC cars",
  Intro2SE, Ariel University.
- [docs/SRS.md](SRS.md) REQ-17, REQ-18, NFR-06.
- [Donkey Simulator](https://docs.donkeycar.com/guide/deep_learning/simulator/)
- [gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar)
