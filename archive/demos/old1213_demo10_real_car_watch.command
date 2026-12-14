#!/bin/bash
# Demo 10: WATCH ONLY (NO commands are sent to the car) - the exact demo 6 pipeline (v5.0 config:
# UDP video + ASG4 detection + the commands it WOULD send), recorded. Check the video and detection before driving.
# The car's video is requested with the video-start packet only; no control packets.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to close.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --record --config config/real_car_v5_leftcap.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
