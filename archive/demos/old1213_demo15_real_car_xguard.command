#!/bin/bash
# Demo 15 (v10.0): demo 13 (the best U so far) + the cross-line detector (demos 11-14 unchanged).
# In the right turn right after the U the dashes run ACROSS the camera picture. Such a line can be read either way,
# and in run 23:03 lap 4 it was read as "left" in the middle of the right turn -> full left -> off the board.
# Now, right after a U, while the detector sees the dashes across, the wheel keeps turning right; it lets go as soon
# as the dashes point ahead again. The detector (dashes on the ground) only watches and runs only in turns.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v10_xguard.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
