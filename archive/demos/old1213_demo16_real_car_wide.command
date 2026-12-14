#!/bin/bash
# Demo 16 (v11.0): demo 13 + the left U taken WIDE (demos 5-15 unchanged).
# After the hump (right turn), the car first moves ~3.5 cm to the RIGHT of the line, then goes full LEFT into the U.
# Why: full left turns this car at ~14.5 cm radius and the U is ~12.4 cm, so from the centre the car cannot follow
# the U (it cuts inside or runs wide); from a little outside its circle fits the U.
# - full left starts a bit later than demo 13 (demo 13 started early and cut inside)
# - full left ends after ~150 deg of turning, measured from how the walls move in the camera picture (the line is
#   not visible in the second half of the U), then the wheel is straight until the line is seen again
# Drive in the NORMAL direction only (hump turns right, the U after it turns left).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v11_wide.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
