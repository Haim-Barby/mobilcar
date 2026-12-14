#!/bin/bash
# Demo 5 (v3.0, was demo 9): ASG4 baseline - full lap, safe speed. Fallback if the v5.0 demos misbehave.
# ASG4 engine + low-delay video + keep lane centre before bends (k_inside 6). Speed-up to 28 % at full lock.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v3_lap.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
