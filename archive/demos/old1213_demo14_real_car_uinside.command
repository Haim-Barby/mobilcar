#!/bin/bash
# Demo 14 (v9.0): demo 13 + three fixes from run 23:03 (demos 11/12/13 unchanged).
# 1) In the U the wheel no longer stays full left blindly: if the camera sees the car inside the line, it
#    straightens (never steers right) until the car is back near the line (or 0.8 s), then full left again.
# 2) No false second U: the wheel under the U hold is not counted as the hump, and no new U for 3 s after one.
# 3) The right turn right after the U keeps turning right at least 0.9 s (lap 4: a false "left" ended it early
#    and the car went over the board's edge).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v9_uinside.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
