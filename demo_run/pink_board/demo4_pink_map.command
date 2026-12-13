#!/bin/bash
# Demo 4 [demo_run/pink_board, was demo5_pink.command] PINK: run this on every PINK board (black or blue marker, any route, both directions).
# Drives exactly like the pink run of 2026-12-13 12:15 (config/universal_pink.json: universal + white balance + mirror guard)
# and ALSO BUILDS THE TRACK MAP while driving (map mode 19): learns from the first CLEAN lap (a lap where the
# car was lifted or left the board is dropped and learning starts again), then shows the car on the map.
# Map 19 measures the turning from the room above the board and finds the start from the whole image
# (map 18 used the plain pink floor and never closed). It runs in its own thread and NEVER changes the
# steering. Saved with the videos: outputs/run_*/lap_map.json + lap_map.png (picture of the map).
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run.py --rtsp --drive --record --config config/universal_pink.json --map-drive 19
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
