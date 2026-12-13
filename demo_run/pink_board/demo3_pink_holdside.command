#!/bin/bash
# Demo 3 [demo_run/pink_board, was demo16_pink_holdside.command] PINK HOLD SIDE (2026-12-13) = demo 2 (flip lock, runs 17:17 / 17:18) + TWO changes for the moment the car
# goes blind in a sharp turn (HOLD):
#  1. if the ground bend reader (curve lane) saw a sharp bend in the last 0.5 s, the HOLD steers full lock to THAT side;
#  2. if the wheel was not yet turned hard when the line was lost, it keeps that wheel 0.2 s before locking, so the
#     next frame can decide the side.
# Why: in demo 2 every fall was the sharp U by the sign, right after the opposite bend: the car went blind while the
# far point still pointed into the old bend, and locked the wrong way (5 of 8 passes).
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_holdside.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
