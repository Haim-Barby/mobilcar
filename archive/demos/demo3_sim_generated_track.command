#!/bin/bash
# Demo 3: 2-lane asphalt road with cones (60 s, recorded)
cd "$(dirname "$0")/../.." || exit 1   # archived: the repo root is one folder up
pkill -f donkey_sim 2>/dev/null || true
sleep 0.5
exec demo_run/simulator/run_sim.command generated_track 60 config/sim_mini_monaco.json
