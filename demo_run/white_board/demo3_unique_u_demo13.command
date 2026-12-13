#!/bin/bash
# Demo 3 [demo_run/white_board, was demo9_unique_u_demo13.command] UNIQUE U (old white home board ONLY, normal direction): old demo 13 (v8.0) unchanged.
# Track-specific: after the right hump it locks full LEFT early for the left U. The only demo that passed that U on the car
# (run 23:03, 4/4, cutting inside). Do NOT use on other tracks or reversed: the U lock fires in the wrong places.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v8_uturnin.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
