#!/bin/bash
# Demo 7 STEADY (2026-12-14, after a deep research over all 38 runs of 2026-12-13) = demo 2 (basic version + curve side)
# + two GENERAL changes (no rule about this track's turns, their order or their size):
# (1) Contra gate. Physical continuity: the line cannot jump from one side of the car to the other in one frame.
#     Runs 22:48 (3 of 4 falls), 21:59 (7-10 s) and 22:51: after a blind turn (HOLD) to one side, ASG4 accepted 1-3 frames
#     of a line far on the OTHER side (the outer border / another part of the track); the car steered there and the
#     flip + mirror guards LOCKED that wrong side for up to 2 s -> off the board. Now, after 0.2-2.5 s at a lock and
#     a lost line, such a line is believed only after 3 frames of it within 0.4 s; until then the turn goes on.
#     (After > 2.5 s at a lock the car has turned too far, so the other side is believed at once.) Overlay: "/gate".
# (2) Adaptive board white balance. In the hallway the colour of the board changes along the track; the gains measured
#     at the start made it green and the curve lane (which curve side needs) was blind 80-90 % of runs 22:50 / 22:51.
#     Now the gains follow the board during the run (replay: blind 9-21 %).
# Not in it: the turn budget of demos 5/6 (its thresholds were measured on this track's turns).
# Code: src/mobilcar/demo17.py ContraGate, AdaptiveBalance; config/universal_pink_steady.json.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# START THE CAR ON THE BOARD (the first frames measure the board colour).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_steady.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
