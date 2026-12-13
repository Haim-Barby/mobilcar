#!/bin/bash
# Demo 6 [demo_run/pink_board, was demo12_paper140_experiment.command] EXPERIMENT = demo 4 + the pink board counts as paper for the curve lane (paper_s_max 140),
# so the slow-down before sharp turns works on the pink board. Steering identical to white_board demo 1. Untested on the car.
# UNIVERSAL = no rule that depends on one track or on the order of its turns; works in both directions.
# = demo 17 without the old track's U logic, full steering lock on both sides (measured), no left-turn speed cap.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_paper140.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
