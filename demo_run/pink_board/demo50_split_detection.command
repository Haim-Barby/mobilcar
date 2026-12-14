#!/bin/bash
# Demo 50 SPLIT DETECTION (2026-12-14, after demo 30's run 17:27): demo 9 steering (config/universal_pink_anchor.json,
# NOT changed, no map-assisted steering) + demo 30's picture for ASG4 only + demo 9's white-balanced picture for the
# curve lane (demo 30 fed its picture to both and the curve lane lost half its turn sightings) + map 19 (display only,
# own thread, --board-cm 70 100). Code: tools/pink50/ (own copy of the demo 30 preprocessor).
# Saves lap_map.json, lap_map.png and demo50_detection.csv in the run folder.
# START THE CAR ON THE BOARD. Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python tools/pink50/drive.py --drive --config config/universal_pink_anchor.json --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
