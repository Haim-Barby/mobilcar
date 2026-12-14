#!/bin/bash
# Demo 200 ROBUST (2026-12-14, research over 50 runs of 12-13 / 12-14) = demo 51 (demo 50 split detection + demo 9
# steering + cs_pre_ef_jump, config/universal_pink_prejump.json, unchanged) + guards in tools/pink200/guards.py:
#  FREEZE STOP  after a video freeze: Speed 0 for 0.5 s of fresh frames (run 20:21 drove on corrupted frames)
#  SPIN STOP    visual gyro (the room in the top of the picture): a lock that turned >= 210 deg -> Speed 0,
#               look 0.3-1.0 s, drive on when the line is tracked (102 of 516 locks turned > 200 deg)
#  (EDGE STOP is built but OFF: when the floor fills the picture the car's front is already off the board)
# The top banner shows the gyro angle and every stop. Saves demo200_guards.csv, demo50_detection.csv, lap map.
# START THE CAR ON THE BOARD. Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python tools/pink200/drive.py --drive --config config/universal_pink_prejump.json --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
