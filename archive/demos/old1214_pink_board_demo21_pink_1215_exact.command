#!/bin/bash
# Demo 21 PINK 12:15 EXACT: the demo that drove well at the start of 2026-12-13 (run outputs/run_20261213_121538).
# Runs from a FROZEN COPY of that code (git tag pink-1215, extracted to archive/frozen_pink_1215), so no later change to
# src/, run.py, config/ or vendor/ can touch it. Same command as then:
#   run_demo17.py --rtsp --drive --record --config config/universal_pink.json   (mirror guard, NO map)
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
PROJECT="$(pwd)"
cd archive/frozen_pink_1215 || exit 1
"$PROJECT/.venv/bin/python" run_demo17.py --rtsp --drive --record --config config/universal_pink.json --out "$PROJECT/outputs"
LAST=$(ls -td "$PROJECT"/outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
