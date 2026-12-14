#!/bin/bash
# The Golden Demo (= Demo 31) — Pink Board Winner (run 21:16: 78.8 s, 0 stops, 68.0% TRK).
# Combines Demo 30 Enhanced Detection (best in 6/6 lighting conditions) + Demo 9 steering + controlled speed cap:
# (1) First 25 s (Lap 1 / opening turns): speed capped at <= 20.5 (70.4% TRK, 0 off-board, 0 stops in run 21:16).
# (2) After 25 s (steady cruise): speed capped at <= 22.0 (calmer, tighter corner entries on every lap).
# (3) Never lowers the 20.0 anti-stall turn floor and never affects LOST stops.
# (4) --no-map for minimal CPU latency (~11.5 ms/frame). Saves demo30_detection.csv in the run folder.
# START THE CAR ON THE BOARD. Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python tools/pink30/drive.py --drive --no-map --config config/universal_pink_anchor.json --start-max-speed 20.5 --start-cap-s 25 --max-speed 22.0 --label "THE GOLDEN DEMO"
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
