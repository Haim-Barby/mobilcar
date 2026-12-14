#!/bin/bash
# Demo 4: Real car over WiFi — SLOW (איטי, בטוח לעיקולים חדים)
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_slow.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
