#!/bin/bash
# Demo 12: = demo 9 (v3.0 ASG4 engine, low-delay video) + v4.0 curve lane:
#  - rejects a centre line that is really a solid line, and fills lost frames from the dash chain
#  - far point read along the dash chain (bends that run sideways)
#  - no steering against a sharp turn seen ahead (no right burst at the left U after the S)
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # archived: the repo root is one folder up
.venv/bin/python run.py --rtsp --drive --record --config config/archive/real_car_v4_curve.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
