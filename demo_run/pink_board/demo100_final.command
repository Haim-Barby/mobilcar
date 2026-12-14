#!/bin/bash
# Demo 100 FINAL — Pink Board Complete Stack (Split Detection + EdgeShield + Unstick + Map 19).
# Built from forensic analysis of Demo 30 (17:27), Demo 50 (19:44), and Demo 100 v1 (20:03); zero edits to core code:
# (1) Split Detection: shadow-invariant Pink->White-Paper for ASG4 (high Tier 0, zero floor/whiteboard false locks)
#     + Demo 9 Adaptive WB for CurveLane (~34-42% center dash chains, ~93% visibility).
# (2) EdgeShield (/edge): during blind HOLD, flips back onto the pink board if steering toward an empty floor edge.
# (3) LostDeadlockBreaker (/unstick): creeps gently back onto the lane (following live CurveLane / board cues)
#     if tier3/stop freezes while safely ON board; always stays hard-stopped (Speed = 0) when off-board.
# (CurveHoldRescue disabled after run 20:03 showed parallel-lane e_far flipping real turns; Demo 9 CurveSide handles it.)
# Drives with config/universal_pink_anchor.json (Demo 9) + display-only Map 19 (--board-cm 70 100).
# Saves lap_map.png, lap_map.json, and demo100_telemetry.csv in the run folder.
# START THE CAR ON THE BOARD. Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python tools/pink100/drive.py --drive --no-map --config config/universal_pink_anchor.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
