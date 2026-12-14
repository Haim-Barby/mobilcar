#!/bin/bash
# Demo 2 [demo_run/simulator, was demo2_sim_mini_monaco.command]: Fixed Mini Monaco simulator track (60 s, recorded - identical every run)
cd "$(dirname "$0")/../.." || exit 1   # the project folder
pkill -f donkey_sim 2>/dev/null || true
sleep 0.5
exec demo_run/simulator/run_sim.command mini_monaco 60 config/sim_mini_monaco.json
