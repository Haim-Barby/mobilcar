# Software Requirements Specification — mobilcar
Version 0.2 (draft), 2026-11-30, Haim Barby.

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
- **Student operator** — any student, not necessarily from CS; starts and stops a run from a smartphone browser.
- **Developer** — tunes the detection and control, runs benchmarks and tests.
- **Lecturer / TA** — watches the live race and checks the recorded results.

### 2.3 Operating environment
A laptop with Python, on the car's WiFi network; the car's camera stream; a smartphone browser on the same network; the class track (dark road, white dashed center line, solid edge lines).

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
| REQ-01 | The system shall read live video from the car's RTSP stream. | Must | Assignment | UC-01 | |
| REQ-02 | The system shall read a recorded video file through the same pipeline as the live stream. | Must | Assignment ToDo 6, 7 | UC-02 | |
| REQ-03 | The system shall crop each frame to a trapezoid ROI of the road ahead. | Must | Haim | UC-01 | |

**Lane detection**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-04 | The system shall detect the white dashed center line inside the ROI, so that on a labelled frame set the estimated lane center is within TBD px of the label in at least TBD% of frames. | Must | Haim | UC-01 | |
| REQ-05 | When the center line is not detected, the system shall estimate the lane center from the two solid edge lines, with the same accuracy criterion as REQ-04. | Must | Haim | UC-01 | |
| REQ-06 | When only one solid edge line is detected (e.g. in a turn), the system shall estimate the lane center from that line, with the same accuracy criterion as REQ-04. | Must | Haim | UC-01 | |

**Control**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-07 | The system shall compute a Wheel command (0–100%) for every processed frame. | Must | Assignment | UC-01 | |
| REQ-08 | The system shall compute a Speed command (0–100%, forward only) for every processed frame. | Must | Assignment | UC-01 | |
| REQ-09 | The system shall send the Wheel and Speed commands to the car over UDP without human input. | Must | Assignment guideline 4 | UC-01 | |
| REQ-10 | When no lane cue is detected, the system shall reduce Speed to 50% of its current value. | Must | Haim | UC-01 | |
| REQ-22 | When no lane cue is detected, the system shall keep steering toward the last known lane direction. | Must | Haim | UC-01 | |
| REQ-11 | When no lane cue is detected for longer than a speed-dependent timeout, timeout = 0.5 s × (50 / Speed), clamped to 0.25–1.0 s, the system shall stop the car. Speed is the last Speed sent; when it is 0 the timeout is 1.0 s. | Must | Haim | UC-01 | |
| REQ-26 | After a stop under REQ-11, the system shall send forward Speed again only after 5 consecutive processed frames in which the center line or both edge lines are detected. | Must | Review, safety | UC-01 | |

**Overlay and recording**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-12 | The system shall draw the estimated lane center in yellow on each frame. | Must | Assignment 2a, ToDo 6 | UC-02 | |
| REQ-13 | The system shall write the current Wheel and Speed values on each frame. | Must | Assignment 2a, ToDo 6 | UC-02 | |
| REQ-14 | The system shall save the original video of a run when recording is requested (`--record`, e.g. the final demo). | Must | Assignment ToDo 9 | UC-03 | |
| REQ-15 | The system shall save the overlay video of a run when recording is requested, with one frame per original frame. | Must | Assignment ToDo 9 | UC-03 | |
| REQ-16 | The system shall save a CSV with one row per original frame: time, frame, wheel, speed, processed. A frame that was not processed carries the last command sent and processed = 0. | Must | Assignment ToDo 9 | UC-03 | |

**Simulation and benchmark**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-17 | The system shall drive a simulated FPV car with the same control pipeline. | Must | Assignment 2b, ToDo 4, 5 | UC-04 | tests/test_sim_link.py (link only; see SIMULATOR.md §7) |
| REQ-18 | The system shall report, per run in simulation or on the car, whether a full lap was completed in under 60 s without leaving the lines, plus lap time and laps per minute. | Must | Assignment ToDo 7, Haim | UC-04 | |
| REQ-25 | The system shall report, per run on a labelled recorded video, the detection accuracy defined in REQ-04. | Must | Assignment ToDo 7 | UC-04 | |

**Communication failures**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-23 | When no frame has been received for 300 ms, or no new command has been computed for 300 ms, the system shall send Speed = 0. | Must | Review, safety | UC-01 | |
| REQ-24 | When the RTSP stream or WiFi connection drops, the system shall try to reconnect and shall not send forward Speed until frames arrive again. | Must | Review, safety | UC-01 | |

**Operator app**

| ID | Requirement | Priority | Source | Use case | Verified by |
|---|---|---|---|---|---|
| REQ-19 | The system shall provide a web page, usable from a smartphone, to start a run. | Must | Requirement 2 (KISS) | UC-01 | |
| REQ-20 | The web page shall let the operator stop the car at any time; the stop command shall be sent within 200 ms of the press. | Must | Requirement 2, safety | UC-01 | |
| REQ-21 | The web page shall show the live overlay video. | Should | Requirement 2 | UC-01 | |

### 3.2 External interface requirements
- **Car video:** RTSP, default `rtsp://172.16.11.1/live/ch00_1` (starter code).
- **Car control:** UDP packets to `172.16.11.1:23458`, byte layout as in the starter code, re-sent about 20 times per second.
- **Operator:** HTTP web page on the laptop, opened from a smartphone browser on the same network.
- **Output files:** original video, overlay video, CSV `time,frame,wheel,speed`.

### 3.3 Non-functional requirements

| ID | Requirement | Priority | Source |
|---|---|---|---|
| NFR-01 | The car shall complete one full lap of the class track in under 60 seconds without leaving the lane, where leaving the lane means a wheel crossing an edge line, measured on the class track under class lighting. | Must | Assignment guideline 1 |
| NFR-02 | The system shall process frames at no less than 15 fps on the race laptop. | Must | Haim (to be re-checked on the physical car) |
| NFR-03 | The delay from frame arrival to command sent shall be at most 100 ms. | Must | Haim (to be re-checked on the physical car) |
| NFR-04 | A student outside CS shall start a run from a smartphone within TBD minutes of reading the README. | Should | Requirement 2 (KISS) |
| NFR-05 | Given the same video and settings, the system shall produce the same CSV. | Should | Testing, ToDo 8 |
| NFR-06 | With no re-tuning, the system shall complete one lap in under 60 s on a track layout it has not seen before. | Must | README scope, guideline 1 |

## 4. Appendices
### 4.1 Use cases
- **UC-01 Race autonomously** — operator starts a run from the phone; the car drives until stopped or the lane is lost.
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
To be filled when the SDD and STD exist.

### 4.4 Open points
- REQ-11, NFR-02, NFR-03: values set by Haim on 2026-11-30; to be re-tuned after tests on the physical car.
- NFR-04: time for a new student to start a run.
- REQ-04/05/06: pixel tolerance and % of frames, to be set after labelling.
- Car firmware: does the car stop by itself when UDP packets stop arriving? To be checked in testing.
