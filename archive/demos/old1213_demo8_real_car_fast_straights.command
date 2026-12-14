#!/bin/bash
# Demo 8 (v5.0 + fast straights): = demo 6 + 40 % where the road ahead reads straight (as the old v3 regular),
# with a 0.1 s brake when the speed drops; the left cap still gives 16 % into left turns (40 -> 16).
# Only after demo 6 takes the left U reliably.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v5_leftcap_fast.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
