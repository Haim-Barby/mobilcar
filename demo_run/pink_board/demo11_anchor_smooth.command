#!/bin/bash
# Demo 11 ANCHOR SMOOTH (2026-12-14) = demo 9 anchor + ONE change: a softer centring pull (asg.pd.inside_max_share 2.0).
# Run 13:25: on the straights the centring pull (k_inside) switched between full right and full left in single frames
# (the wobble). Here it is at most 2 x the turn term, so it fades out smoothly on a straight. Replay of 38 runs:
# full-lock flips 309 -> 37. The sim says it takes the U a little closer to the inner line: run demo 9 FIRST, and this
# one if the car still wobbles on the straights.
# Code: src/mobilcar/demo17.py; config/universal_pink_anchor_smooth.json. Other demos unchanged.
# START THE CAR ON THE BOARD (the first frames measure the board colour).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_anchor_smooth.json --map-drive 19 --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
