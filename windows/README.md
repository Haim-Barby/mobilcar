# Running on Windows vs on a Mac

This project was built and tested on a Mac. May Caspi ran it on Windows with the real car in December 2026.
This page lists what was different on Windows and what made it slower or faster.
It changes no code and no result of the assignment.

This folder holds only Windows files; nothing in it is used on the Mac:

| File | What it is |
|---|---|
| [setup.bat](setup.bat) | one-time setup: creates `.venv` and installs `requirements.txt` (double-click) |
| [The_Golden_Demo.bat](The_Golden_Demo.bat) | The Golden Demo, the same command as [The_Golden_Demo.command](../demo_run/pink_board/The_Golden_Demo.command) on the Mac (double-click; the run's folder opens at the end) |

Machine: Windows 11 Pro, AMD Ryzen laptop, Python 3.13.5, the same `requirements.txt`.

## 1. Install and start

| | Mac | Windows (PowerShell) |
|---|---|---|
| Create the environment | `python3 -m venv .venv` | `py -m venv .venv` |
| Python of the project | `.venv/bin/python` | `.venv\Scripts\python` |
| Launchers | `*.command`, double-click | `windows\*.bat`, double-click |
| The Golden Demo | [The_Golden_Demo.command](../demo_run/pink_board/The_Golden_Demo.command) | `.venv\Scripts\python tools\pink30\drive.py --drive --no-map --config config\universal_pink_anchor.json --start-max-speed 20.5 --start-cap-s 25 --max-speed 22.0` |

## 2. Speed: time per camera frame

The time to turn one camera frame into a steering command (`step_ms`, median, from `timing_summary.json` of each run):

| Computer | ms per frame | Frames steered per second |
|---|---|---|
| Mac, The Golden Demo (2026-12-14 21:16, [RESULTS.md](../docs/RESULTS.md)) | 13.5 | 24.9 |
| Windows laptop, 10 real-car runs (2026-12-21 to 2026-12-22) | 18 to 29 | 24 to 25 |
| Windows laptop, busy or on battery (2 runs, 2026-12-22) | 51 to 53 | 17 to 24 |

The Windows runs were made with May's fork, which already has the faster curve lane of the next section.
The camera sends about 25 frames a second, so the Windows laptop still steered on almost every frame,
but each command came 5 to 15 ms later than on the Mac (and up to about 40 ms later when the laptop was busy).
The car's own delay, from a command to the camera turning, was measured at about 0.2 s, so this extra time is
small, but it adds up in the tightest corner. Before a run on Windows: plug in the charger and close other programs.

### What was slow on Windows

One operation in the curve lane ([src/mobilcar/curve_lane.py](../src/mobilcar/curve_lane.py)), the per-pixel
maximum and minimum over the blue, green and red channels, is much slower with NumPy on Windows:

| On a 640 x 200 colour strip (measured on the Windows laptop, 2026-12-23) | ms |
|---|---|
| `strip.max(axis=2)` and `strip.min(axis=2)` (NumPy, as in the code) | 4.1 |
| `cv2.split` then `cv2.max` / `cv2.min` (OpenCV) | 0.25 |

Both give exactly the same values. In May's fork the curve lane uses the OpenCV version
(commit "Windows: the curve lane's per-pixel max / min with OpenCV"); this repository keeps the NumPy one.

## 3. Other differences on Windows

| What | On Windows | What helped |
|---|---|---|
| Wi-Fi | Windows leaves the car's Wi-Fi (no internet) and joins a saved network with internet (e.g. the university Wi-Fi); the car stops getting commands | set the other saved networks to "connect manually" during a run (`netsh wlan set profileparameter name=<name> connectionmode=manual`), and back to automatic after |
| Live camera window | OpenCV's window may open behind the editor or the terminal | bring it to the front (`cv2.WND_PROP_TOPMOST`) |
| Stop key `q` | with a Hebrew keyboard layout the `q` key types `/`, so `q` does nothing | Esc works in any layout; the Hebrew key code can be checked too |
| Stopping a program started from another script | Windows has no SIGINT for a child process | start it in a new process group (`CREATE_NEW_PROCESS_GROUP`) and send `CTRL_BREAK_EVENT` (= Ctrl+C for that program only) |
| Text files | Python reads files in the Windows code page (here cp1255, Hebrew), not UTF-8 | give `encoding="utf-8"` when reading |

## 4. The tests on Windows

`.venv\Scripts\python -m pytest` on this repository (2026-12-23): **522 passed, 2 skipped, 4 failed**.
All 4 failures are Windows-only and none is about driving:

| Test | Why it fails on Windows |
|---|---|
| `tests/test_asg_engine.py::test_archived_launchers_run_from_the_repo_root` (3 archived launchers: `demo5_real_car_regular`, `demo6_real_car_fast`, `old1213_demo4_real_car_slow`) | the test reads the launcher files without `encoding="utf-8"`; Windows uses cp1255 and a character in them cannot be decoded (`UnicodeDecodeError`) |
| `tests/test_lap_controller.py::test_plan_is_fast_enough_for_25_fps` | the performance test (see [AGENTS.md](../AGENTS.md)): one plan took about 70 ms on this laptop, the limit is 30 ms |
