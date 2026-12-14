#!/bin/bash
# Demo 1 control with display-only Map 19. Start on the board. Press q or Ctrl+C to stop.
# Change --board-cm for a different board or omit it if the size is unknown.
cd "$(dirname "$0")/../.." || exit 1
exec .venv/bin/python run.py --rtsp --drive --record --config config/universal_pink.json --map-drive 19 --board-cm 70 100
