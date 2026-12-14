# Extra: building the track map in real time

This is an extra on top of the assignment. While the car drives, it also builds a map of the track from its own camera, with no map given in advance. After one lap the map closes on itself and is saved. The map does not steer the car in the final version (The Golden Demo). It is a display and a basis for future work.

## Video: the simulator
[![Live track mapping in the simulator](live_mapping.gif)](live_mapping_simulator.mp4)

[live_mapping_simulator.mp4](live_mapping_simulator.mp4) (86 s). The car drives our board simulator ([simulator/](../../simulator/)) on the home board track.

| Time | What you see |
|---|---|
| 0-27 s | **Learning.** Left: the car's camera with the lane centre (yellow), the edges, and Wheel / Speed. Right: the track is drawn from the camera, sample by sample, while the car drives. |
| 27.6 s | **The map closes.** The car recognises its start point (the "return frame" matches the "saved start" image) and the map is saved. |
| 30-86 s | **Driving on the saved map.** The white arrow shows where the car is on the map, laps 2 to 4, with 0 resets. |

The learned map: [learned_map_simulator.png](learned_map_simulator.png).

## On the real car
The same mapping ran on the real car on the pink board. The map of run 2026-12-14 15:41 (demo 8, 125 s) closed as "verified (clean)": [learned_map_real_car_1541.png](learned_map_real_car_1541.png). Blue = the car's path, green = the lane the camera saw, orange = short gaps filled in from the car's motion.

## How it works
1. **Motion.** Every frame, the car's movement is estimated from the camera: the heading from how the room turns in the picture, and the distance from how the floor flows under the camera.
2. **Lane on the ground.** The lane centre seen in the frame is put on the ground in metres, in front of the car's estimated position.
3. **Closing the lap.** At the start the program saves a picture. When a later picture matches it and the heading agrees, the lap is closed: the small drift is spread back over the whole lap, and gaps longer than a set limit reject the map.
4. **Board size (optional).** With `--board-cm 70 100` the map is scaled to the real board size.

## Code
| File | What it does |
|---|---|
| `src/mobilcar/room_map.py` | the map on the real car: motion from the room and the floor, lap closing, board size |
| `src/mobilcar/lap_map.py` | the map itself: lane samples, closing the loop, checks |
| `tools/replay_room_map.py` | runs the map again on a recorded run: `.venv/bin/python tools/replay_room_map.py outputs/run_20261214_154153 --board-cm 70 100` |
| `tools/sim_lap.py --learn-map` | the map in the simulator |
| `tools/pink20/` | experiment: lap 1 maps the track, lap 2 and on follow a planned racing line from the map (not used in the final version) |
| `tools/demo4_curve_guard/` | experiment: colour calibration during the run and a curve guard (not used in the final version) |
| `tests/test_room_motion.py`, `tests/test_pink20_optimal.py` | tests |

## Run it
- **Simulator:** `.venv/bin/python tools/sim_lap.py --track x_home --learn-map --map-drive 18 --video --seconds 90 --out outputs/sim_map`
- **Real car (pink board):** `.venv/bin/python run.py --rtsp --drive --record --config config/universal_pink.json --map-drive 19 --board-cm 70 100`. The map is saved as `lap_map.json` and `lap_map.png` in the run folder.
