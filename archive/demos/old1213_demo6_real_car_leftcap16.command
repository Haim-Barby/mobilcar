#!/bin/bash
# Demo 6 (v5.0, was demo 14): MAIN CANDIDATE - demo 5 + slower left turns.
# No speed-up at full lock (lock_v_floor 20) and speed <= 16 % while a left turn is ahead (the car's weaker lock side).
# If the car stops at full lock in the left U: use demo 7 (same, 18 %).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v5_leftcap.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
