#!/bin/bash
# Demo 7 [demo_run/pink_board, was demo13_pink_bend_veto.command] PINK + BEND VETO (2026-12-13) = demo 5 exactly (same drive, same map 19) + ONE change in the mirror guard:
# it no longer turns the wheel to full lock toward one side when the centre-line curve on the ground (curve lane)
# saw a sharp bend to the OTHER side in the last 0.6 s. Why: run 16:30, at the left U by the sign, ONE wrong frame
# (the line jumped to the right) made the guard hold full RIGHT while the curve lane saw the U going LEFT -> off the
# board. Replays of 12:15 / 13:23 / 14:29 (good runs) are identical to demo 4 (this folder); only that wrong lock changes. Sim: same.
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run.py --rtsp --drive --record --config config/universal_pink_veto.json --map-drive 19
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
