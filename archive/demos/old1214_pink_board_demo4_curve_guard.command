#!/bin/bash
# Demo 4 Curve Guard. Start on the pink board. Press q or Ctrl+C to stop and save.
# Uses config/universal_pink_curveside.json with demo 4's own adaptive pink balance.
cd "$(dirname "$0")/../.." || exit 1
exec .venv/bin/python tools/demo4_curve_guard/drive.py --drive
