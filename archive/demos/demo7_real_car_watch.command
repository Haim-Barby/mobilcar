#!/bin/bash
# Demo 7: Live camera analysis from the real car (watch-only, NO commands sent!)
# Connect Mac WiFi to the car first. Press q or Ctrl+C to close.
cd "$(dirname "$0")/../.." || exit 1   # archived: the repo root is one folder up
.venv/bin/python run.py --rtsp --record --config config/archive/real_car_whiteboard.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
