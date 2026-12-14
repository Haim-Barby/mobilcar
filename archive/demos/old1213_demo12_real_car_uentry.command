#!/bin/bash
# Demo 12 (v7.0): demo 11 + three fixes from run 20:58 (demo 11 itself is unchanged).
# 1) Left U after the S: after the S's right lobe the car slows to byte 147 (was 148-149) and aims
#    0.15 lane widths right of the line until the U starts, so it turns in from the centre, not the inside.
# 2) HOLD flip guard: if the line is lost and HOLD suddenly steers the other way than the turn just
#    tracked (lap 3, middle of the S), the car keeps the tracked steering instead.
# 3) Spin guard: a long one-sided lock is eased even if single frames dip out of it (lap 3 spin, 8 s).
# Uses the car's UDP video (low delay); if no UDP video arrives in 5 s it falls back to RTSP by itself.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
.venv/bin/python run.py --rtsp --drive --record --config config/real_car_v7_uentry.json
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
