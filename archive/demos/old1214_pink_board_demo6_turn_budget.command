#!/bin/bash
# Demo 6 TURN BUDGET (2026-12-13, after run 22:23) = demo 5 (left budget) + ONE change, nothing else.
# Run 22:23 (demo 5): its rule never fired. (1) After the left U the car stayed blind at full LEFT 1.9 s and left the
# board at the hump by the sign: the U had been split into two HOLDs by one frame steering right, so demo 5 measured
# only 1.52 (needs 1.75). (2) The same on the RIGHT: 4.5 s at full right after the top-right U = a 360 spin; 3 s at
# full right after the hump by the sign = into the middle of the board.
# The change: the steer of the WHOLE turn is summed (a short steer the other way does not reset it), on both sides,
# on every blind (HOLD) frame. A turn over 3.0 full-lock seconds left / 3.4 right while blind -> lock to the other side
# until the line is seen again (at most 2 s). Normal turns on the pink board: left U 1.8-2.8, right turns 1.5-2.9.
# Demo 5's rule stays as well. Code: src/mobilcar/demo17.py TurnBudget (tb_acc); config/universal_pink_turnbudget.json.
# The overlay source text shows "/budget" while it acts.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# START THE CAR ON THE BOARD (the first frames measure the pink and make it white).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_turnbudget.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
