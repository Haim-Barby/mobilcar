# Software Requirements Specification — mobilcar
Version 1.0, 2026-12-15, Haim Barby (v0.2 draft: 2026-11-30). v1.0 fills the "Verified by" column from [TESTING.md](TESTING.md) and marks what changed after the real car drove.

## 1. Introduction
### 1.1 Purpose
This document specifies what the mobilcar system must do to drive an FPV mini RC car autonomously around a track (Intro2SE Ex4, "The Amazing Race").

### 1.2 Scope
The system receives the car's live video, finds the lane center, and sends steering and speed commands with no human in the loop. Goal: maximum laps in 1 minute without leaving the lane; minimum to pass: one full lap in under 1 minute. It also produces an overlay video, a command log, and runs the same control on recorded videos and on a simulator.

### 1.3 Definitions and acronyms
- **FPV** — first-person view; the camera mounted on the car.
- **RTSP** — the streaming protocol the car uses for live video.
- **ROI** — region of interest; the trapezoid of the frame that contains the road ahead.
- **Center line** — the white dashed line in the middle of the dark road.
- **Edge lines** — the solid lines at both sides of the road.
- **Wheel** — steering command, 0–100%, 50% = straight, >50% = right.
- **Speed** — throttle command, 0–100%, forward only.
- **Overlay** — the video with the lane center drawn in yellow and the Wheel and Speed values written on it.
- **Lap** — one full pass around the track back to the start line.

### 1.4 References
- Ex4 assignment, "The Amazing Race: Real-time Autonomous Control of RC cars", Intro2SE, Ariel University.
- Starter code: https://github.com/naomital/my-car-control
- Course document conventions (Intro2SE 02a, Boaz Ben-Moshe).

## 2. Overall description
### 2.1 Product perspective
A laptop connects to the car's WiFi, reads the RTSP stream, computes the commands, and sends them to the car over UDP. The same control pipeline also takes a recorded video file or a simulator as input.

### 2.2 User classes and characteristics
- **Student operator** — any student, not necessarily from CS; starts and stops a run from the laptop (a double-click to start, `q` / Ctrl+C to stop).
- **Developer** — tunes the detection and control, runs benchmarks and tests.
- **Lecturer / TA** — watches the live race and checks the recorded results.

### 2.3 Operating environment
A laptop with Python, on the car's WiFi network; the car's camera stream; the class track (dark road, white dashed center line, solid edge lines).

### 2.4 Constraints
- No human in the loop while the car drives.
- Forward driving only; no reverse.
- The car's control protocol is fixed by its firmware (from the starter code).
- KISS: a common student must be able to run it.

### 2.5 Assumptions and dependencies
- The track has a dark road with a white center line; the layout may change and is not known in advance.
- Lighting in class is similar to the training videos.
- The car's IP, ports and stream URL are those in the starter code unless reconfigured.

## 3. Specific requirements
### 3.1 Functional requirements

**Video input**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-01 | The system shall read live video from the car's RTSP stream. | Must | Assignment | UC-01 | test_udp_video.py; every car run (UDP video, RTSP fallback) |
| REQ-02 | The system shall read a recorded video file through the same pipeline as the live stream. | Must | Assignment ToDo 6, 7 | UC-02 | test_outputs.py; replay of every run |
| REQ-03 | The system shall crop each frame to a trapezoid ROI of the road ahead. | Must | Haim | UC-01 | test_crop.py. **Changed in v3.0:** the final engine scans its own bands below the horizon instead of a trapezoid |

**Lane detection**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-04 | The system shall detect the white dashed center line inside the ROI, so that on a labelled frame set the estimated lane center is within a pixel tolerance of the label in at least a set share of frames. **Not specified:** no pixel tolerance or share was ever set, because REQ-04 accuracy was not measured (no labelled set of our own pipeline, see REQ-25). The only accuracy bars in the repo belong to the simulator package: median centre error <= 5 % and p95 <= 12 % of the lane width (`simulator/app/tests/test_detector_gt.py`). | Must | Haim | UC-01 | test_lane_detector.py, test_asg_engine.py; course videos 91.0 % / 94.7 % centre found (no labelled set, see REQ-25) |
| REQ-05 | When the center line is not detected, the system shall estimate the lane center from the two solid edge lines, with the same accuracy criterion as REQ-04. | Must | Haim | UC-01 | test_lane_detector.py, test_asg_engine.py |
| REQ-06 | When only one solid edge line is detected (e.g. in a turn), the system shall estimate the lane center from that line, with the same accuracy criterion as REQ-04. | Must | Haim | UC-01 | test_lane_detector.py, test_asg_engine.py |

**Control**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-07 | The system shall compute a Wheel command (0–100%) for every processed frame. | Must | Assignment | UC-01 | test_controller.py, test_asg_engine.py; one CSV row per frame |
| REQ-08 | The system shall compute a Speed command (0–100%, forward only) for every processed frame. | Must | Assignment | UC-01 | test_controller.py, test_asg_engine.py; one CSV row per frame |
| REQ-09 | The system shall send the Wheel and Speed commands to the car over UDP without human input. | Must | Assignment guideline 4 | UC-01 | test_outputs.py; every car run |
| REQ-10 | When no lane cue is detected, the system shall reduce Speed to 50% of its current value. | Must | Haim | UC-01 | test_controller.py (v0.x controller). **Changed in v3.0:** in a sharp turn the edge tracker HOLDs the turn at speed 20 for ≤ 2 s instead |
| REQ-22 | When no lane cue is detected, the system shall keep steering toward the last known lane direction. | Must | Haim | UC-01 | test_controller.py; v3.0: HOLD toward the bend |
| REQ-11 | When no lane cue is detected for longer than a speed-dependent timeout, timeout = 0.5 s × (50 / Speed), clamped to 0.25–1.0 s, the system shall stop the car. Speed is the last Speed sent; when it is 0 the timeout is 1.0 s. | Must | Haim | UC-01 | test_controller.py, test_turn_fix.py. **Changed in v3.0:** Speed 0 as soon as the engine has no lane estimate (LOST) |
| REQ-26 | After a stop under REQ-11, the system shall send forward Speed again only after 5 consecutive processed frames in which the center line or both edge lines are detected. | Must | Review, safety | UC-01 | test_controller.py |

**Overlay and recording**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-12 | The system shall draw the estimated lane center in yellow on each frame. | Must | Assignment 2a, ToDo 6 | UC-02 | test_outputs.py; every overlay.mp4 |
| REQ-13 | The system shall write the current Wheel and Speed values on each frame. | Must | Assignment 2a, ToDo 6 | UC-02 | test_outputs.py; every overlay.mp4 |
| REQ-14 | The system shall save the original video of a run when recording is requested (`--record`, e.g. the final demo). | Must | Assignment ToDo 9 | UC-03 | test_outputs.py; every run folder (now saved on every car run) |
| REQ-15 | The system shall save the overlay video of a run when recording is requested, with one frame per original frame. | Must | Assignment ToDo 9 | UC-03 | test_outputs.py (test_live_record_overlay_has_every_frame) |
| REQ-16 | The system shall save a CSV with one row per original frame: time, frame, wheel, speed, processed. A frame that was not processed carries the last command sent and processed = 0. | Must | Assignment ToDo 9 | UC-03 | test_outputs.py; races/*/commands.csv |

**Simulation and benchmark**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-17 | The system shall drive a simulated FPV car with the same control pipeline. | Must | Assignment 2b, ToDo 4, 5 | UC-04 | test_sim_link.py (Donkey); tools/bench_tracks.py (8 tracks, [SIMULATOR.md](SIMULATOR.md)) |
| REQ-18 | The system shall report, per run in simulation or on the car, whether a full lap was completed in under 60 s without leaving the lines, plus lap time and laps per minute. | Must | Assignment ToDo 7, Haim | UC-04 | simulator referee (laps, exits); on the car counted from the video. Partly met |
| REQ-25 | The system shall report, per run on a labelled recorded video, the detection accuracy defined in REQ-04. | Must | Assignment ToDo 7 | UC-04 | **Not met:** no labelled frames; TRK share (M5) used instead |

**Communication failures**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-23 | When no frame has been received for 300 ms, or no new command has been computed for 300 ms, the system shall send Speed = 0. | Must | Review, safety | UC-01 | test_outputs.py, test_sim_link.py, test_latency_tools.py (frozen video) |
| REQ-24 | When the RTSP stream or WiFi connection drops, the system shall try to reconnect and shall not send forward Speed until frames arrive again. | Must | Review, safety | UC-01 | test_udp_video.py; seen on the car |

**Operator stop**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-20 | The operator shall be able to stop the car at any time; the stop command shall be sent within 200 ms. | Must | Safety | UC-01 | `q` / Ctrl+C on the laptop: the drive loop sends Speed 0 at once (by hand, every run) |

### 3.2 External interface requirements
- **Car video:** RTSP, default `rtsp://172.16.11.1/live/ch00_1` (starter code).
- **Car control:** UDP packets to `172.16.11.1:23458`, byte layout as in the starter code, sent on every processed frame (about 25 a second) and re-sent by a 20 Hz heartbeat.
- **Operator:** the laptop: a double-click launcher starts a run; `q` / Ctrl+C stops it. A live window shows the overlay.
- **Output files:** original video, overlay video, CSV `time,frame,wheel,speed,processed`.

### 3.3 Non-functional requirements

| ID | Requirement | Priority | Source |
|---|---|---|---|
| NFR-01 | The car shall complete one full lap of the class track in under 60 seconds without leaving the lane, where leaving the lane means a wheel crossing an edge line, measured on the class track under class lighting. | Must | Assignment guideline 1 |
| NFR-02 | The system shall process frames at no less than 15 fps on the race laptop. | Must | Haim (to be re-checked on the physical car) |
| NFR-03 | The delay from frame arrival to command sent shall be at most 100 ms. | Must | Haim (to be re-checked on the physical car) |
| NFR-04 | A student outside CS shall start a run within 10 minutes of reading the README. | Should | Guideline 5 (KISS) |
| NFR-05 | Given the same video and settings, the system shall produce the same CSV. | Should | Testing, ToDo 8 |
| NFR-06 | With no re-tuning, the system shall complete one lap in under 60 s on a track layout it has not seen before. | Must | README scope, guideline 1 |

**Status of the non-functional requirements (2026-12-14)**

| ID | Status | Evidence |
|---|---|---|
| NFR-01 | **Met** | The Golden Demo, run 2026-12-14 21:16 (the recorded class demo): 4 laps in 60 s with 0 lane exits on the pink board (overhead video, [races/](../races/)) |
| NFR-02 | Met | 24.9 fps on the car |
| NFR-03 | Met | 10.5-17.7 ms mean from frame to command in all recorded races |
| NFR-04 | Met by design (not timed) | README quick start: install once, then one double-click on a Mac |
| NFR-05 | Met | `test_outputs.py::test_same_input_same_csv` |
| NFR-06 | Partly, by design | A detector for every board, colour, light and surface without any tuning was beyond the scope we set: it would need far more code, data and tuning, slow the loop and add failure modes. The base version ([config/universal.json](../config/universal.json)) moves between boards with a colour setting only (pink = [config/universal_pink.json](../config/universal_pink.json): white balance on the board). The Golden Demo adds rules tuned on the pink board ([config/universal_pink_anchor.json](../config/universal_pink_anchor.json)): steering rules (anchor, curve side, contra gate) and adaptive board white balance; a new board would need those rules checked in the simulator and on the board. Simulator: 8 tracks with one config |

## 4. Appendices
### 4.1 Use cases
- **UC-01 Race autonomously** — operator starts a run from the laptop; the car drives until stopped or the lane is lost.
- **UC-02 Annotate a recorded video** — developer runs a video file and gets the overlay video.
- **UC-03 Record a race** — every run saves original video, overlay video and CSV.
- **UC-04 Run a benchmark** — developer runs the pipeline on recorded videos or the simulator and gets a score.

```mermaid
flowchart LR
  Operator((Student operator)) --> UC01[UC-01 Race autonomously]
  Developer((Developer)) --> UC02[UC-02 Annotate a recorded video]
  Developer --> UC04[UC-04 Run a benchmark]
  UC01 --> UC03[UC-03 Record a race]
  TA((Lecturer / TA)) --> UC03
```

### 4.2 Data dictionary
| Field | Type | Meaning |
|---|---|---|
| time | seconds, float | time from run start |
| frame | integer | index of the original video frame |
| wheel | 0–100 | steering command, 50 = straight |
| speed | 0–100 | forward throttle command |
| processed | 0 or 1 | 1 if the command was computed on this frame |

### 4.3 Traceability matrix
Requirement → test → status: [TESTING.md](TESTING.md) section 6. Results per metric: [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md) section 5.

### 4.4 Open points
- NFR-02, NFR-03: measured on the car: 24.9 fps, 10.5-17.7 ms frame → command (met).
- Car video: the final version reads the car's UDP video (delay ~0.2 s instead of ~0.5 s for RTSP) and falls back to RTSP.
- NFR-04: met by design (README quick start); the time for a new student to start a run was not timed.
- REQ-04/05/06: pixel tolerance and % of frames. Not specified: the labelling was not done, and REQ-04 accuracy was not measured.
