#!/bin/bash
# One click: start the Donkey Car Simulator AND our pipeline driving it.
#
#   Mac:   double-click this file in Finder (or run demo_run/simulator/run_sim.command)
#   Shell: demo_run/simulator/run_sim.command [SCENE] [SECONDS]
#          demo_run/simulator/run_sim.command                      # generated_track, until you press q
#          demo_run/simulator/run_sim.command warren 60            # another scene, one minute
#
# What it does:
#   1. goes to the project folder (where this file is)
#   2. makes the Python environment (.venv) the first time and installs requirements
#   3. starts the simulator from sim/ (low graphics quality, as in the tests)
#   4. runs:  python run.py --sim SCENE --record   (window open, q = stop)
#   5. closes the simulator and opens the run folder (overlay.mp4, CSVs, summary)
#
# The simulator must be in sim/ (see docs/SIMULATOR.md):
#   Mac:   sim/DonkeySimMac/donkey_sim.app
#   Linux: sim/DonkeySimLinux/donkey_sim.x86_64

cd "$(dirname "$0")/../.." || exit 1   # the project folder
SCENE="${1:-generated_track}"
SECONDS_ARG=()
if [ -n "${2:-}" ]; then SECONDS_ARG=(--seconds "$2"); fi
CONFIG_ARG=()
if [ -n "${3:-}" ]; then CONFIG_ARG=(--config "$3"); fi
PORT=9091

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nERROR: %s\n' "$*"; read -r -p "Press Enter to close..." _; exit 1; }

# ---------------------------------------------------------------- 1. Python
if [ ! -x .venv/bin/python ]; then
  say "First run: creating .venv and installing requirements (one minute)"
  python3 -m venv .venv || fail "python3 not found. Install Python 3.9+ (python.org or 'brew install python')."
  .venv/bin/pip install -q -r requirements.txt pytest || fail "pip install failed (see above)."
fi
PY=.venv/bin/python

# ---------------------------------------------------------------- 2. simulator
case "$(uname -s)" in
  Darwin)
    APP=$(find -L sim -maxdepth 3 -name "donkey_sim.app" -type d 2>/dev/null | head -n 1)
    [ -n "$APP" ] || fail "Simulator not found. Put DonkeySimMac in sim/ (sim/DonkeySimMac/donkey_sim.app)."
    EXE=$(find -L "$APP/Contents/MacOS" -maxdepth 1 -type f -perm -u+x 2>/dev/null | head -n 1)
    [ -n "$EXE" ] || { chmod +x "$APP"/Contents/MacOS/* 2>/dev/null; EXE=$(find -L "$APP/Contents/MacOS" -maxdepth 1 -type f | head -n 1); }
    xattr -dr com.apple.quarantine "$APP" 2>/dev/null
    ;;
  *)
    EXE=$(find -L sim -maxdepth 3 -name "donkey_sim.x86_64" -type f 2>/dev/null | head -n 1)
    [ -n "$EXE" ] || fail "Simulator not found. Put DonkeySimLinux in sim/."
    chmod +x "$EXE"
    ;;
esac

if lsof -i ":$PORT" >/dev/null 2>&1 || (command -v ss >/dev/null && ss -ltn | grep -q ":$PORT "); then
  say "A simulator is already running on port $PORT - using it"
  SIM_PID=""
else
  say "Starting the simulator: $EXE"
  "$EXE" --port "$PORT" -screen-quality Fastest -logFile /dev/null >/dev/null 2>&1 &
  SIM_PID=$!
fi
cleanup() {
  if [ -n "${SIM_PID:-}" ]; then
    say "Closing the simulator"
    kill "$SIM_PID" 2>/dev/null
    for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$SIM_PID" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$SIM_PID" 2>/dev/null     # still open after 5 s: force it
  fi
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------- 3. drive
say "Driving scene '$SCENE' (window: q = stop). Videos are recorded."
"$PY" run.py --sim "$SCENE" --record ${SECONDS_ARG[@]+"${SECONDS_ARG[@]}"} ${CONFIG_ARG[@]+"${CONFIG_ARG[@]}"} || fail "run.py stopped with an error (see above)."

# ---------------------------------------------------------------- 4. results
LAST=$(ls -td outputs/run_* 2>/dev/null | head -n 1)
if [ -n "$LAST" ]; then
  say "Results: $LAST"
  [ -f "$LAST/sim_summary.json" ] && cat "$LAST/sim_summary.json"
  if [ "$(uname -s)" = "Darwin" ]; then open "$LAST"; fi
fi
