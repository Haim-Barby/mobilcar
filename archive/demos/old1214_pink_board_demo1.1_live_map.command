#!/bin/bash
# Demo 1.1 — Demo 1 driving with a live, display-only track map.
# Start on the pink board. The inset shows the track after the first verified lap.
# Press q or Ctrl+C to stop. The run folder contains lap_map.png and lap_map.json.
cd "$(dirname "$0")/../.." || exit 1   # the project folder
.venv/bin/python run_demo17.py --rtsp --drive --record --config config/universal_pink.json --map-drive 19 --board-cm 70 100
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ] && [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
