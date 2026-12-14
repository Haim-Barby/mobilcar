#!/bin/bash
# Demo 30 DETECTION — Pink Board Enhanced Detection (Pink->White Paper + Demo 9 Anchor + Map 19).
# Works exclusively on detection quality without changing any other demo or core steering code:
# (1) Shadow-invariant pink-board segmentation & local illumination normalization (immune to dim 17:00
#     hallway lighting, uneven LED shadows, and camera AWB shifts).
# (2) Black-floor calibrated neutral contrast (zero green-gain distortion on black/blue marker ink).
# (3) Strict off-board clutter suppression (erases grey floor tile cracks, standing whiteboards, and shoes).
# Drives with config/universal_pink_anchor.json (Demo 9) + display-only Map 19 (--board-cm 70 100).
# Saves lap_map.png, lap_map.json, and demo30_detection.csv in the run folder.
# START THE CAR ON THE BOARD. Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python tools/pink30/drive.py --drive --config config/universal_pink_anchor.json --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
