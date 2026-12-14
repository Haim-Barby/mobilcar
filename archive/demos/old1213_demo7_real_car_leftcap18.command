#!/bin/bash
# Demo 7 (v5.0, cap 18): = demo 6 with the left-turn speed cap at 18 % instead of 16 %.
# Use it if demo 6 stalls at full lock in the left U after the S.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v5_leftcap18.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
