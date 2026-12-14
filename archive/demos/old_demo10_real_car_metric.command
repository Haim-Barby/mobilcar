#!/bin/bash
# Demo 10: New standalone metric 3-tier center-keeping & anti-drunk algorithm
# (Center -> Both Shoulders Middle -> Single Certain Shoulder | Dual-Frame Odometry & Stability | Turn Slowdown)
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # archived: the repo root is one folder up
.venv/bin/python archive/run_demo10.py --rtsp --drive --record --config config/archive/demo10_real_car.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
