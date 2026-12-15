# Demos (double-click)

Every launcher first goes to the project folder, so it can be started from anywhere. Before a car demo: connect the laptop to the car's WiFi and put the car on the board. Stop with `q` in the video window or `Ctrl+C`. Each run is saved in `outputs/run_<date>_<time>/` (original video, overlay video, CSV).

| Folder | Launcher | What it does |
|---|---|---|
| `pink_board/` | **[The_Golden_Demo.command](pink_board/The_Golden_Demo.command)** | **The final version.** Best run: 4 laps in 60 s (overhead video) |
| | [demo1_basic_version.command](pink_board/demo1_basic_version.command) | The base version (2026-12-13) |
| | [demo9_anchor.command](pink_board/demo9_anchor.command) | The steering of The Golden Demo, without the pink-board view and the speed caps |
| | [demo30_detection.command](pink_board/demo30_detection.command) | The Golden Demo without the speed caps |
| `white_board/` | [demo1_universal_white.command](white_board/demo1_universal_white.command) | White board, black lines |
| | [demo2_universal_watch.command](white_board/demo2_universal_watch.command) | Watch only: the car does not move |
| | `demo3_unique_u_demo13`, `demo4_unique_u_demo17` | Versions made for the U-turn of the first home board |
| `black_white_board/`, `black_yellow_board/` | `demo1_universal_*` | Black road boards (tested in the simulator only) |
| `simulator/` | [demo3_sim_universal.command](simulator/demo3_sim_universal.command) | Our board simulator, pink board, 60 s, with video ([docs/SIMULATOR.md](../docs/SIMULATOR.md) section 0) |
| | `demo1_sim_warren`, `demo2_sim_mini_monaco`, `run_sim.command` | Donkey Car Simulator (download it first, see [docs/SIMULATOR.md](../docs/SIMULATOR.md)) |

Car calibration has its own folder: [car_calibration/](../car_calibration/). Older demos: [archive/demos/](../archive/demos/).
