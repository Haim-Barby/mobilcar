#!/bin/bash
# Demo 3 [demo_run/simulator, was demo3_sim_universal.command]: simulator (ASG4 camera + the real car's model, tools/sim_lap.py) driving the UNIVERSAL config (demo 4).
# Tracks: pink_b (pink board, route B), pink_a, x_home (old home board), x_home_rev (the other way),
# m_oval, m_tight, m_uturn, m_hairpin, m_chicane. Delay 0.24 s (measured UDP loop), video saved, folder opens.
#   ./demo3_sim_universal.command [TRACK] [SEED] [SECONDS]      defaults: pink_b 0 60
# All tracks at once (table, no video): .venv/bin/python tools/bench_tracks.py outputs/bench config/universal.json
cd "$(dirname "$0")/../.." || exit 1   # the project folder
TRACK="${1:-pink_b}"; SEED="${2:-0}"; SECS="${3:-60}"
OUT="outputs/sim_${TRACK}_$(date +%Y%m%d_%H%M%S)"
# sim_lap exits 1 when a lap is not clean: report it, still open the results
.venv/bin/python tools/sim_lap.py --config config/universal.json --track "$TRACK" --latency 0.24 \
  --seeds "$SEED" --seconds "$SECS" --video --out "$OUT" --label universal || echo "(not every lap was clean - see $OUT)"
if [ "$(uname -s)" = "Darwin" ]; then open "$OUT"; fi
