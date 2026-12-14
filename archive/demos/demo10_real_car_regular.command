#!/bin/bash
# Demo 10: full lap, regular speed - like demo 9, faster where the road ahead is straight (v3.0)
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # archived: the repo root is one folder up
.venv/bin/python run.py --rtsp --drive --record --config config/archive/real_car_v3_regular.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
