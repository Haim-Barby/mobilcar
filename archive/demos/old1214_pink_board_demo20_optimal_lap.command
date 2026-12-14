#!/bin/bash
# Demo 20 OPTIMAL LAP — Pink Board (Lap 1 maps with Demo 8, Lap 2+ Pure Map-Follow optimal path).
# Lap 1: drives with config/universal_pink_blip.json (Demo 8 stable camera) while RoomMap maps the full track.
# Lap 2+: computes the minimum-curvature optimal racing line + pre-planned speed/steering table and takes full
# control of steering and speed (early braking before hairpins, faster straights, smooth blind turns), falling
# back to the camera ONLY if the car leaves the board or loses localization.
# Saves lap_map.png, lap_map.json, optimal_map.png, optimal_plan.json, and demo20_optimal.csv in the run folder.
# START THE CAR ON THE BOARD. Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python tools/pink20/drive.py --drive --config config/universal_pink_blip.json --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
