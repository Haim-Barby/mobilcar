<!--
LECTURER GUIDELINES: IMPLEMENTATION (lecture 02a, slides 20, 21; lecture 03a, slides 8, 16)
(Hidden on GitHub, visible when editing.)

Assignment steps 4-7, 9 & Requirements 1-2:
- Autonomous control loop without human in the loop (based on `naomital/my-car-control`)
- Real-time FPV video overlay (yellow lane middle line + Wheel % and Speed % controls)
- Optimal FPV car simulation matching real video and controls
- Training/calibration mechanism & benchmark suite
- KISS smartphone web application supporting manual play/driving, autonomous
  1-minute race control, and full To Do #9 race recording (`original.mp4`,
  `overlay.mp4`, `telemetry.csv` with `<time, frame, wheel, speed>` at original FPS).

Docs as code (lecture 02a, slide 21):
- Definition of done: a feature is not done until its docs and tests are updated.
- A change to behaviour updates the doc in the same commit / PR.
- Record the sources and licenses of any reused code below.
-->

# Application & Autonomous Control Framework (`app/`)

This directory contains the executable implementation of **Ex4: The Amazing Race**.

## Submodules

- `vision/` — Real-time FPV lane boundary & middle-line detector and yellow centerline + Wheel % / Speed % HUD overlay renderer (Preliminary Gate 2a, To Do #6).
- `control/` — Closed-loop autonomous steering (`wheel` %) and forward-only throttle (`speed` %) controller, manual smartphone teleoperation controller, and hardware adapter for the RC car (To Do #5, Guideline 4).
- `sim/` — FPV car simulator and prerecorded video replay harness matching the physical mini RC car camera and control dynamics (Preliminary Gate 2b, To Do #4).
- `telemetry/` — Frame-synchronized race recorder writing `original.mp4`, `overlay.mp4`, and `telemetry.csv` (`<time, frame, wheel, speed>`) at the original video frame rate into `races/<race_id>/` (To Do #9).
- `training/` — Parameter calibration, training, and automated benchmark runner for simulation and real videos (To Do #7).
- `web/` — KISS smartphone web application for manual driving/play from the phone, 1-minute autonomous race start/stop/kill-switch, live FPV overlay streaming, and race recording/downloading (Requirement #2, To Do #9) (not part of this submission).
- `tests/` — Automated unit and integration tests corresponding to [../../docs/TESTING.md](../../docs/TESTING.md) (To Do #8).

## Reused Code and Attribution

- [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master) — Reference starting point for autonomous RC mini car hardware control.
