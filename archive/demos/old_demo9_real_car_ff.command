#!/bin/bash
# Demo 9: Real car, v2.0 steering by the line curvature (ff_steer) + slow until the road is straight
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # archived: the repo root is one folder up
.venv/bin/python run.py --rtsp --drive --record --config config/archive/real_car_ff.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
