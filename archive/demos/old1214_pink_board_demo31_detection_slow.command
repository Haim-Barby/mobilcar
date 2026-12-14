#!/bin/bash
# Demo 31 DETECTION SLOW — Demo 30 (6-lap winner, best in all lighting) + controlled upper speed cap.
# Keeps Demo 30's shadow-invariant Pink->White detection and Demo 9 steering 100% unchanged,
# and adds two gentle upper speed caps (never lowers the 20.0 anti-stall turn/hold floor, never affects LOST stops):
# (1) First 25 s (Lap 1 / opening turns): speed capped at <= 20.5 (prevents the 24-28 straightaway surges
#     that caused wide entries in the first two turns of run 21:01).
# (2) After 25 s (steady cruise): speed capped at <= 22.0 for calmer, tighter corner entries on every lap.
# Runs with --no-map for minimal CPU latency (~11 ms/frame). Saves demo30_detection.csv in the run folder.
# START THE CAR ON THE BOARD. Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python tools/pink30/drive.py --drive --no-map --config config/universal_pink_anchor.json --start-max-speed 20.5 --start-cap-s 25 --max-speed 22.0
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
