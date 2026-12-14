# Results and conclusions (To Do 11)

> DRAFT. Lines marked **TODO** still need numbers or a decision from the team.

## Final result
- **The Golden Demo, run 2026-12-14 21:16:** 78.8 s of driving, 0 stops, lane tracked in 68 % of frames. **TODO:** laps in the first 60 s, exits.
- Class demo: **TODO** date, laps, video link.
- All recorded races: [races/](../races/).

## What worked
- **The same pipeline everywhere:** recorded video, simulator and live car run the same detection and control code.
- **Low delay:** sending the video over UDP instead of RTSP cut the camera-to-wheel delay from about 0.5 s to about 0.2 s.
- **Board-colour balance at start:** the same code drove in different rooms and light.
- **Measured car model:** the delay, the turning circles and the dead zone were measured on the real car, not assumed.

## What was hard
- **The tight U-turns are at the car's physical limit.** In some of them the car cannot turn tighter than the turn even at full lock, so it must enter wide and late.
- **Driving blind in sharp turns:** in a sharp turn the lines leave the camera's view, so the car holds full lock for about 1-1.5 s without seeing the lane.
- **Large spread between runs:** the same code on the same board gave very different runs (light, battery, the car's start position).
- **The simulator is not the car:** versions that passed in the simulator failed on the real track. The real car was the final judge.

## Requirements not met
- **TODO:** the smartphone web app (SRS REQ-19..21): built / not built, and why.

## If we had more time
- **TODO** (suggestions: a camera with a wider view, a lap map that also steers, the web app).
