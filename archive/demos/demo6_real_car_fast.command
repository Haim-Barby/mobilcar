#!/bin/bash
# Demo 6: Real car over WiFi — FAST (מהיר בישר, בלימה חזקה ופנייה חדה בעיקולים)
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # archived: the repo root is one folder up
.venv/bin/python run.py --rtsp --drive --record --config config/archive/real_car_whiteboard.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
