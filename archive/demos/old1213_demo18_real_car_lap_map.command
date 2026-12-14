#!/bin/bash
# Demo 18: Demo 17 drives every lap. Learn on lap A and display the car on the saved map afterward.
# Double-click to run the simulator. Use --live to connect to the real car.
cd "$(dirname "$0")/../.." || exit 1
CONFIG=config/real_car_v12_mirror.json
if [ "${1:-}" = "--live" ]; then
    shift
    exec .venv/bin/python run.py --rtsp --drive --record --config "$CONFIG" --map-drive 18 "$@"
fi
if [ "${1:-}" = "--sim" ]; then shift; fi
exec .venv/bin/python tools/sim_lap.py --config "$CONFIG" --map-drive 18 --label demo18 \
    --latency 0.24 --seeds 0 --seconds 65 --video --out outputs/lap_mapping/demo18 "$@"
