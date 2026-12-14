#!/bin/bash
# Demo 11 (v6.1): demo 6 + full RIGHT lock 0xBC (was 0xE0) + a little more throttle + spin guard.
# 0xBC: the S's right U still gets enough lock (v6.0's 0xB7 took it wide and spun), but turns a bit
# less past the S exit than 0xE0. Throttle: left turns send byte 148 (no crawl at the S entry).
# Spin guard: a full lock to one side held more than 4.5 s (real turns <= 3.5 s) is eased to Wheel 50 +- 15.
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v6_rightcap.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
