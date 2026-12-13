#!/bin/bash
# Demo 4 [demo_run/white_board, was demo10_unique_u_demo17.command] UNIQUE U (old white home board ONLY, normal direction): old demo 17 (v12.0) unchanged.
# Track-specific: wide U entry after the right hump + full-left U lock until the picture shows 150 deg + mirror guard.
# Better than demo 3 (this folder) in the simulator, never run on the car. Do NOT use on other tracks or reversed.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/real_car_v12_mirror.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
