# Car calibration

Everything for measuring a car is in this folder: the launchers, the tools, and the results.

## Why calibrate
Every mini car is a little different, and so is every laptop and WiFi. The controller needs real numbers, not guesses:

| What | Why it matters | Our car ("main", 2026-12-09) |
|---|---|---|
| Delay from camera to wheels | The car must steer for where it will be when the command acts | 0.52 s with RTSP video (about 0.2 s with UDP video) |
| Straight-ahead value | A wrong centre makes the car drift to one side | byte 0x80 (the middle of the flat zone below) |
| Steering dead zone | Commands near the centre all steer the same | bytes 0x78-0x88 |
| Turning circle at full lock, left and right | Decides whether the tightest turns are possible at all | 23 cm left / 20 cm right (diameter) |

Our first car turned left much wider than right. We only found it by measuring (`wheel_left_right_test.command`) and changed the car. Calibrate every new car before you drive it.

## How
1. Connect the laptop to the car's WiFi.
2. Double-click **[calibrate_my_car.command](calibrate_my_car.command)** and type a name for the car. It runs every stage in order and asks you what to do (put the car on the floor, measure a circle with tape, and so on). `Ctrl+C` at any moment = wheels straight + stop.
3. The results are saved in `results/<car name>/` (one JSON file per stage, plus the raw samples).

## The files
| File | What it does |
|---|---|
| [calibrate_my_car.command](calibrate_my_car.command) | Double-click: the full calibration, all stages |
| [calibrate_car.py](calibrate_car.py) | The calibration itself. Stages: `camera` (video delay), `center` (straight-ahead value), `delay` (command → wheels), `circle` (turning circles), `report` (writes the config values), `compare` (two cars) |
| [wheel_left_right_test.command](wheel_left_right_test.command) | Double-click: full-right circle, then full-left circle, to compare the two sides |
| [wheel_lr_test.py](wheel_lr_test.py) | The left / right test behind it |
| [turn_circle_test.py](turn_circle_test.py) | Drives circles at full lock to measure the turning radius |
| [steer_range_test.py](steer_range_test.py) | Checks whether the wheels turn further than the normal full lock |
| [calibrate_motion.py](calibrate_motion.py) | Measures delay, speed and steering from a recorded run, without the car |
| `results/main/` | Our car |
| `results/friend/` | A second car (camera stage only) |

Examples from the project folder:
```bash
.venv/bin/python car_calibration/calibrate_car.py delay --car main
.venv/bin/python car_calibration/calibrate_car.py compare main friend
.venv/bin/python car_calibration/calibrate_motion.py outputs/run_YYYYMMDD_HHMMSS --config config/universal_pink_anchor.json
```
