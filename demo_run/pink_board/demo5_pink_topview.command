#!/bin/bash
# Demo 5 [demo_run/pink_board, was demo11_pink_topview.command] PINK TOP VIEW: drives exactly like demo 5 pink (same command, config/universal_pink.json, map 19),
# then builds a top-down picture of the board from the car's own video (no overhead camera):
# tools/build_board_topview.py splits the run into stretches on the board (an exit or a video freeze > 0.5 s ends
# a stretch: never bridged), finds every lap that returns to its first view after ~360 deg and draws a clean one of
# typical length (2.6-3.6 m); no closed lap -> the longest stretch as driven (partial lap). Times are real seconds.
# Saves board_topview.png (picture + board size in cm) and board_topview.json.
# Takes ~10-20 s after the drive. Under 2 s on the board -> it says so and only the run folder opens.
# START THE CAR ON THE BOARD. Uses the car's UDP video (falls back to RTSP by itself).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop the drive.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run.py --rtsp --drive --record --config config/universal_pink.json --map-drive 19
# From here Ctrl+C (even twice) is ignored: the top view is always built and the run folder always opens
# (run 15:23:17 stopped with Ctrl+C had no board_topview.png).
trap '' INT
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ]; then
  .venv/bin/python tools/build_board_topview.py "$LAST"
  if [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
fi
