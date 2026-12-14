# Configs

All numbers of the detection, the controller and the car are in JSON files. Each launcher in [demo_run/](../demo_run/) names its config. Each file starts with a `_comment` that explains what changed from the version before it.

| Config | Used by |
|---|---|
| **`universal_pink_anchor.json`** | **The Golden Demo**, demo 9, demo 30 (pink board) |
| `universal_pink.json` | demo 1 basic version (pink board) |
| `universal.json` | white board demos, the board simulator demo |
| `universal_black_white.json`, `universal_black_yellow.json` | black road boards |
| `sim_mini_monaco.json` | Donkey Car Simulator, Mini Monaco |
| `default.json` | `run.py` on a recorded video (Quick start in the README) |
| `universal_pink_*.json` (other) | the steps between the basic version and The Golden Demo (curve side, steady, blip, ...); launchers in `archive/demos/` |
| `real_car_*.json` | earlier white-board versions (2026-12-07 to 12-11) |
| `archive/` | the oldest versions; the tests still load some of them |
| `topview/` | camera numbers for the board top view |

The configs stay in this folder even when their demo is archived: the tests and the archived launchers load them by name.
