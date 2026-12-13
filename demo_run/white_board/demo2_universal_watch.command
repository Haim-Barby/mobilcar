#!/bin/bash
# Demo 2 [demo_run/white_board, was demo8_universal_watch.command] WATCH ONLY (the car does not drive): demo 4's detection and commands on screen + recording.
# Push the car by hand / hold the camera over the board to see what it detects. Pink board: use config/universal_pink.json by editing below.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --record --config config/universal.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
