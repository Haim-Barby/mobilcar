#!/bin/bash
# Demo 2 CURVE SIDE (2026-12-13, after run 21:32) = demo 1 basic version (tag basic-v1) + ONE change, nothing else.
# The problem (run 21:32, 2 spins): at the end of the left bend, just before the sharp RIGHT U by the sign, the line
# goes blind; the HOLD kept full LEFT from ASG4's stale far point for ~2 s and the car turned a full circle, while
# the curve lane (the dashes on the ground) saw the right U the whole time.
# The change: in a HOLD that steers to one side, if the curve lane's last 0.4 s say the OTHER side (at least one
# sharp-turn cue + net 2 votes), lock to the curve lane's side until the line is tracked again (at most 2 s).
# Code: src/mobilcar/demo17.py CurveSide; config/universal_pink_curveside.json = universal_pink.json + cs_* keys.
# The overlay source text shows "/cside" while it acts.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_curveside.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
