#!/bin/bash
# Demo 8 BLIP (2026-12-14, after run 12:34 of demo 7) = demo 7 steady + ONE driving change + the room map (map 19).
# (1) Blip-tolerant curve side. Run 12:34: lap 1 fell off at the hump by the sign, laps 2 and 3 passed the same spot.
#     In both laps ASG4 lost the line there (HOLD) holding a stale LEFT, while the curve lane saw the turn RIGHT.
#     Lap 2: the curve side locked RIGHT until the line came back -> fine. Lap 1: it locked RIGHT for one frame, then
#     ONE tracked ASG4 frame ended the HOLD; the new HOLD failed the "already at a lock" check by 0.8 (35.8 > 35)
#     -> no curve side -> full LEFT 1.9 s -> off the board. Now a HOLD ends only after 2 tracked frames in a row;
#     ONE tracked frame is a blip and the curve side keeps its decision and its lock. Overlay: "/cside/blip".
#     (Not 3: in run 22:48 a wrong curve-side lock was ended by 2 real tracked frames.)
# (2) Map 19: the room map of the board (display only, in its own thread, does not steer), board about 70 x 100 cm.
# Code: src/mobilcar/demo17.py CurveSide (cs_blip_n); config/universal_pink_blip.json.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# START THE CAR ON THE BOARD (the first frames measure the board colour).
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink_blip.json --map-drive 19 --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
