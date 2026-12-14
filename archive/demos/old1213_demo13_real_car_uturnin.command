#!/bin/bash
# Demo 13 (v8.0): demo 12 + an earlier, held turn-in for the left U after the S (demos 11/12 unchanged).
# 1) After the hump (the S's right lobe) the U starts earlier, and the wheel stays full left until the
#    camera sees the U's exit (no wrong-way frame at turn-in, no letting go on a false line at the exit).
# 2) Slower already in the hump (byte 147) and in the U (byte 146). If the picture stops moving for
#    0.3 s (stalled) it goes back up to 148.
# 3) No shift to the right before the U (the car was already on the outside).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v8_uturnin.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
