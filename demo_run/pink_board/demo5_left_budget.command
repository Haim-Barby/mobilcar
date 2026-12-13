#!/bin/bash
# Demo 5 LEFT BUDGET (2026-12-13, after run 21:59) = demo 2 curve side + ONE change, nothing else.
# (demo3_motion_map and demo4_curve_guard are other work, so this one is demo 5.)
# Kept from demo 1 (basic version): all the driving. Kept from demo 2: curve side (it saved the hump by the sign at
# 21:59 46.4 s: the curve lane saw the right turn, the HOLD went right instead of left).
# The problem (21:59 69.8 s, and 21:32, 17:17, 17:18, 16:20): coming out of the LEFT U, the car went blind at full
# LEFT while the next turn is the sharp RIGHT hump by the sign -> it drove into the middle of the board / spun.
# Every one of those HOLDs came after the car had already steered ~1.8-1.9 s (full-lock seconds) net left in the
# last 2.5 s: the U was already done. The change: such a HOLD (net left >= 1.75) locks RIGHT until the line is
# tracked again (at most 2 s). Left HOLDs inside the U itself stay below 1.75 (31 runs of today).
# Code: src/mobilcar/demo17.py TurnBudget; config/universal_pink_leftbudget.json = universal_pink_curveside.json + tb_*.
# The overlay source text shows "/budget" while it acts.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_leftbudget.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
