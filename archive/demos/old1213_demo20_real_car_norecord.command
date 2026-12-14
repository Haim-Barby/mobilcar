#!/bin/bash
# Demo 20: learn the first lap, then use the learned line to assist steering at the base speed.
# Base = demo 17 (config/real_car_v12_mirror.json + mirror guard; was demo 12 / v7 until 2026-12-12).
# Live mode keeps video recording off and removes the temporary run folder on exit.
# Pass --sim to test on the home board simulator.
# Connect Mac WiFi to the car first. Press q or Ctrl+C to stop immediately.
cd "$(dirname "$0")/../.." || exit 1
CONFIG=config/real_car_v12_mirror.json
if [ "${1:-}" = "--sim" ]; then
    shift
    exec .venv/bin/python tools/sim_lap.py --config "$CONFIG" --map-drive 20 --label demo20 \
        --latency 0.2 --seeds 0 --seconds 100 --out outputs/lap_mapping/demo20 "$@"
fi
TMP_OUT=$(mktemp -d -t mobilcar_demo20) || exit 1
trap 'rm -rf "$TMP_OUT"' EXIT
.venv/bin/python run.py --rtsp --drive --config "$CONFIG" --map-drive 20 --out "$TMP_OUT"
