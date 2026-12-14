# Tools

Developer tools, run from the project folder (`.venv/bin/python tools/<name>.py --help`). Car calibration tools are in [car_calibration/](../car_calibration/).

| Group | Tools | What for |
|---|---|---|
| **Drivers of the pink-board demos** | `pink30/` (**The Golden Demo**), `pink20/`, `pink50/`, `pink100/`, `pink200/`, `demo4_curve_guard/` | Each folder is one demo's driver; `pink30` is the final version, the others are experiments (launchers in `archive/demos/`) |
| **Simulator and benchmark** | `sim_lap.py`, `bench_tracks.py`, `sim_matrix.py`, `sim_demo10.py`, `compare_asg4.py`, `trace_pink_board.py` | Run the board simulator ([simulator/](../simulator/)), the 8-track benchmark, robustness tests; turn a board photo into a track |
| **Replay of recorded runs** | `replay_run.py`, `eval_full.py`, `cache_detections.py`, `replay_ctrl.py`, `replay_room_map.py`, `bench_live.py` | Feed a recorded run through new code (open loop), see [docs/TESTING.md](../docs/TESTING.md) |
| **Detection checks** | `surface_trials.py` (+ `surface_floors/`), `det_probe.py`, `bird_ground_fit.py` | Detection on other board colours and floors; camera geometry |
| **Maps and pictures** | `build_board_topview.py`, `lap_map_video.py` | Top view of the board, map video |
| **Run files** | `recover_run.py`, `analyze.py`, `compare.py` | Rebuild a run whose saving was cut; quick looks at runs |
