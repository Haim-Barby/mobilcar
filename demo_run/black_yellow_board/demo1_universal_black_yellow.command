#!/bin/bash
# Demo 1 [demo_run/black_yellow_board, was demo7_universal_black_yellow.command] UNIVERSAL, BLACK road, YELLOW or ORANGE dashed centre line, WHITE edge lines.
# UNIVERSAL = no rule that depends on one track or on the order of its turns; works in both directions.
# = white_board demo 1 + inverted picture (white edges -> black, yellow/orange dashes -> blue ink, which the detector reads).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_black_yellow.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
