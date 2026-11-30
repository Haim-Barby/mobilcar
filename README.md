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
