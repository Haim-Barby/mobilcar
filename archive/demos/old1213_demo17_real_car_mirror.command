#!/bin/bash
# Demo 17 (v12.0): demo 16 + the MIRROR GUARD (demos 1-16 unchanged; run by run_demo17.py, not run.py).
# In a sharp turn the line leaves the picture and the car goes "blind" (HOLD). Sometimes the first blind frame
# sees the line mirrored to the wrong side (e.g. in the right hump it suddenly reads "far left") and the old code
# steered full LEFT in the middle of a right turn -> off the board. Demo 17 notices that jump and keeps the wheel
# at the lock on the side of the turn it was really in, until it sees the line again (at most 2 s).
# Simulator (48 runs): demo 16 had 23 exits, demo 17 has 11. Everything else is exactly demo 16.
# Drive in the NORMAL direction only (hump turns right, the U after it turns left).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/real_car_v12_mirror.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
