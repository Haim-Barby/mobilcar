#!/bin/bash
# Demo 1 BASIC VERSION (2026-12-13 21:32: user confirmed on the pink board = our base version; git tag basic-v1).
# [demo_run/pink_board, was demo1_pink_1215.command / demo14_pink_1215.command] = the EXACT launcher of the good pink run 2026-12-13 12:15 (outputs/run_20261213_121538), restored.
# (It was demo5_universal_pink.command; later renamed demo5_pink.command and given the room map 19.)
# NO map, run_demo17.py (mirror guard), config/universal_pink.json (unchanged since 11:49, before that run).
# (original text:) UNIVERSAL, PINK board with black or blue marker (route B or any other).
# UNIVERSAL = no rule that depends on one track or on the order of its turns; works in both directions.
# = white_board demo 1 + white balance on the board: START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
