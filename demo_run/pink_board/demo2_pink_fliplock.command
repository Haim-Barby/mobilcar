#!/bin/bash
# Demo 2 [demo_run/pink_board, was demo15_pink_fliplock.command] PINK FLIP LOCK (2026-12-13) = demo 1 (the exact launcher of the good 12:15 run, no map) + ONE change:
# when the car goes blind in a sharp turn (HOLD) and the flip guard keeps the turn's side, it now steers FULL lock to
# that side instead of freezing the last wheel (82 / 88 / 95). Why: runs 16:01, 16:20 and 17:03 (demo 1 of this folder) fell off the
# board at the right turn by the wall exactly that way; the good runs never held a partial wheel blind.
# Replays of the good runs: identical. Sim bench: same clean laps, one exit fewer on the pink board.
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_fliplock.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
