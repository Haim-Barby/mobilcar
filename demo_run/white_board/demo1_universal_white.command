#!/bin/bash
# Demo 1 [demo_run/white_board, was demo4_universal_white.command] UNIVERSAL, white board with black marker (our regular board).
# UNIVERSAL = no rule that depends on one track or on the order of its turns; works in both directions.
# = demo 17 without the old track's U logic, full steering lock on both sides (measured), no left-turn speed cap.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
