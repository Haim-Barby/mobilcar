#!/bin/bash
# Demo 9 ANCHOR (2026-12-14, after run 13:25 of demo 8) = demo 8 blip + TWO general changes + the room map (map 19).
# (1) Anchored curve side. Run 13:25 lap 1: the curve lane followed a line of ANOTHER part of the track that crossed in
#     front of the car (the "two lines" on the overlay), its right cue locked full RIGHT 1.3 s in a correct left turn
#     -> off the board (again at 15.56 s with the next line over). Now a curve-lane reading counts only if its dash chain
#     starts at the car (first dash <= 13 cm ahead, <= 5 cm to the side).
# (2) Anchored turn clamp. Every lap the right U by the sign was seen by the curve lane 0.2-0.4 s before ASG4, which kept
#     steering LEFT meanwhile -> the car entered the U from its outside and rode onto the board's edge. At the 90-deg
#     left a full-RIGHT burst at the entry. Now, while ASG4 tracks and an anchored sharp turn is in view, the wheel does
#     not steer more than 5 % the other way (unless ASG4 itself clearly sees a turn that way, or the car is already inside).
# Code: src/mobilcar/demo17.py (cs_anchor_*, ac_*); config/universal_pink_anchor.json. Other demos unchanged.
# If the car still wobbles on the straights: demo11_anchor_smooth.command (= this + a softer centring pull).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# START THE CAR ON THE BOARD (the first frames measure the board colour).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_anchor.json --map-drive 19 --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
