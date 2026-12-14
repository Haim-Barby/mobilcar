#!/bin/bash
# Demo 1 [demo_run/simulator, was demo1_sim_warren.command]: Fixed Warren simulator track (60 s, recorded)
cd "$(dirname "$0")/../.." || exit 1   # the project folder
pkill -f donkey_sim 2>/dev/null || true
sleep 0.5
exec demo_run/simulator/run_sim.command warren 60
