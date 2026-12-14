#!/bin/bash
# Demo 9 (v4.2, was demo 13): best curve-lane variant, for A/B against demo 6.
# = demo 5 + curve lane (vets the centre line, far point along the dash chain) + continuous turn clamp.
# Sim (2026-12-09): more exits in the S than demo 5; kept only for comparison.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v42_ramp.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
