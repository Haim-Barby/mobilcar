# Development history (the old README)

This is the full README as it was on 2026-12-14, before it was shortened. It keeps the version-by-version notes, old launcher names and benchmarks. Demo numbers here are historical; the current launchers are listed in the main [README](../README.md).


## Problem
An FPV mini RC car streams live video over RTSP (WiFi). The system must drive
the car autonomously, with no human in the loop, and complete as many laps as
possible in 1 minute without leaving the lane. Minimum to pass: one full lap
in under 1 minute.

## Approach (scope)
- **Input:** live RTSP stream from the car; recorded videos for training and testing
  (same pipeline for both), and the Donkey Car Simulator (same pipeline again,
  see [docs/SIMULATOR.md](docs/SIMULATOR.md)).
- **Region of interest:** each frame is cropped to a trapezoid covering the road
  ahead, which removes the room, furniture and sky.
- **Primary cue:** the white dashed center line on the dark road.
- **Fallback:** when the dashed line is not visible, the lane center is estimated
  from the two solid edge lines, or from the nearest solid line in a turn.
- **Output:** Wheel 0–100% (50% = straight) and Speed 0–100% (no reverse),
  sent over UDP, plus an overlay with the lane center (yellow) and both values.
- **Line lost:** slow down and search in the last known direction; stop if the
  line is not found within a time limit (TBD).
- **Generality:** any track with a dark road and a white center line; no prior map.

## Out of scope
Reverse driving, obstacle avoidance, other cars on the track.

## Status
v0.7 — real car, turns: the delay from camera to wheels was measured at
~0.5 s. Steering now aims from where the car will be when the command acts
(`latency_s`), so it turns in earlier and unwinds before the turn exit. When the
line is lost, it follows the last seen path by dead reckoning and leaves the turn
straight, instead of full lock (`lost_follow_path`). On a simulated twin of the real
car (measured delay and steering): 0% off the track with all four real-car configs
(v0.6: up to 3%), and the mean distance from the line about halved. Live runs are now saved even after a second Ctrl+C or a closed
Terminal window; `tools/recover_run.py` rebuilds older interrupted runs.
Calibrated on the real car from its recordings (`tools/calibrate_motion.py`):
delay ~0.55 s, and the wheels turn only ~18° right / ~13.5° left at full lock
(the controller assumed 30°). The configs use these values. The tightest curves of
the track are tighter than that lock can turn; `tools/steer_range_test.py`
checks whether the servo turns further.
Slaloms / hairpins: far in a tight turn the center dashes are too small and faint to
detect, so the path stopped at the turn's entry. The solid borders are still visible
there, but they break into short pieces; these pieces are now chained into the border,
and the center path is continued half a lane inside it (`extend_along_borders`, on in
the real-car configs). On the 2026-12-07 run the path in the failed turns is ~13%
longer and goes into the hairpin (bird's-eye check). Detection time 6.4 -> 6.9 ms.
Zigzag at regular / fast speed (runs 2026-12-07 23:47 and 23:49): the computer was
not slow (11 ms a frame, 25 commands a second). The car drove ~1.8x faster than the
motion model assumed, so the delay compensation predicted too little and the wheel
banged 0% <-> 100% (40 swings a minute). Now the real speed is measured from the camera
(`measure_speed`) and the car aims ~1.2 s of driving ahead (`lookahead_time_s`), farther
when it is faster. Left lock re-measured at ~9-12 deg (`steer_left_scale` 0.35).
Videos are encoded while driving, so saving at the end is instant.
v0.7b: the car's real steering was measured from the recordings: it drives straight at
Wheel ~30 % (not 50 %), and full left turns ~2.5x less than full right (the servo's left
travel is cut at byte 0x40). The controller now uses that steering curve
(`car.steering_center_byte`), holds full lock through turns at the car's limit
(`sharp_commit_frac`), and learns a small trim. In the twin: the car keeps ~2 px from the
line instead of 12-17, and Normal no longer brakes on straights. A ~180 deg left hairpin
still needs more left travel: run `tools/steer_range_test.py`.
Details: [docs/ALGORITHM.md](docs/ALGORITHM.md) (v0.7).

v0.2 — lane-following algorithm with look-ahead: the view reaches close to the
horizon, the lane is drawn along the whole visible road, the speed rises on
long straights and drops **before** curves, and in a curve the car moves toward
the inner solid line. Steering is Pure Pursuit + a small PD term. Tested offline
on the course FPV videos; not yet tested on the physical car. The web app (REQ-19..21) is not built yet.
Details: [docs/ALGORITHM.md](docs/ALGORITHM.md).

v0.5 — simulator link (ToDo 4): `python run.py --sim` drives the Donkey Car
Simulator with the same pipeline as the car (`sim_link.py`). The link works;
the simulator tracks still do not look exactly like the mat (grey road,
yellow center line); the detector follows them by contrast — see
[docs/SIMULATOR.md](docs/SIMULATOR.md) §4 and §7.

v0.5 — the center line is found by contrast in any color (white on the mat,
yellow in the simulator), and a solid center line between two lines is
accepted. Course videos: 88.8% / 91.6% center (v0.4: 86.3% / 91.3%). The
simulator camera is matched to the car's and its yellow paint becomes white.
On the Mac, at `real_time_factor` 1.0, `warren` completed laps under 60 s,
and `generated_track` recorded two laps (30.99 s and 26.89 s). Details and
the |cte| notes are in [docs/SIMULATOR.md](docs/SIMULATOR.md).

v0.4 — fixed crop: every frame is cut at one fixed row, 12 px above the top of
the ROI trapezoid (640x360 → 640x164). The detector never used anything above
that row, so driving is unchanged, the crop costs ~0 ms (the v0.3 per-frame
road crop cost ~9 ms), and every frame and video has the same size.
`original.mp4` and `overlay.mp4` are both this crop. Also in v0.4: the car
gets Speed 0 when the control loop stops giving fresh commands (not only when
frames stop), after a line-lost stop it drives again only after 5 good frames
in a row, and videos are saved only with `--record`.

## Compare controllers on ASG4_OOP's physical-board simulator

Use this benchmark for tight turns and lane exits. It runs on the external
simulator with the `x_home` track and `real_board` car, using an ASG4 PD baseline
and the Mobilcar v0.10 pipeline. It needs no Donkey Car process.

```bash
git clone https://github.com/aviya1221/ASG4_OOP.git sim/ASG4_OOP
git -C sim/ASG4_OOP checkout --detach 5ebb9116aec2c1940b4f90cc291ea9e51eb2ce2e
.venv/bin/python -m pip install 'PyYAML>=6,<7'
.venv/bin/python tools/compare_asg4.py
```

Both runs use the same speed ceiling, vehicle dynamics and seeded stream
conditions. First they start just before the S, then at the start line for a
60-second run. If Mobilcar fails to clear the S cleanly, an extra run feeds its
controller the centerline from the map. The benchmark records the first wheel
crossing separately from the external simulator's reset count. A first lap is
clean only if all wheels stayed inside, including through the finish frame.
Results are in `outputs/asg4_comparison/summary.json` and per-run CSVs.
Use `--config` to compare another Mobilcar profile.

### Experimental lap mapping in the simulator

`tools/sim_lap.py --learn-map` records an ordered centreline from camera images and
the motion predicted from issued commands. The map closes after repeated visual
matches against the start and a check for gaps. The output folder contains
`*_learned.json` and, when a map closes, `*_learned.png`. The CSV records the
turn direction and distance predicted by the map. These predictions are evaluated
in the simulator while the existing controller drives the car.

```bash
SIM_CAR_SET=max_steer_left_deg=17.6 .venv/bin/python tools/sim_lap.py \
  --config config/real_car_v5_leftcap.json --latency 0.2 --seeds 0 \
  --seconds 53 --learn-map --strict --out outputs/lap_mapping
```

## Demos: `demo_run/` (2026-12-13)

**Base version: `demo_run/pink_board/demo1_basic_version.command`** (`run_demo17.py` + `config/universal_pink.json`,
no map) = the exact launcher of the good 12:15 run, confirmed again by the user on the pink board at 21:32
(git tag `basic-v1`). Double-click it (it first `cd`s to the project folder). The rest of this README still uses
older root names (history).

| Folder | Demo | Config | What it is |
|---|---|---|---|
| `pink_board/` | `demo1_basic_version` | `universal_pink.json` | **base version** |
| | `demo1.1_live_map` | `universal_pink.json` | Demo 1 with Map 19 in the live inset. The first verified lap shows the complete track. The run folder opens on stop. |
| | `demo2_curve_side` | `universal_pink_curveside.json` | base + curve side: a blind HOLD locked to one side while the curve lane saw a sharp turn the OTHER way -> lock to the curve lane's side (fixes the 21:32 spins); untested on car |
| | `demo5_left_budget` | `universal_pink_leftbudget.json` | demo 2 + turn budget: a full-LEFT HOLD after the left U is already done (>= 1.75 full-lock s net left in 2.5 s) locks RIGHT into the hump by the sign (21:59 69.8 s, 21:32, 17:17, 17:18, 16:20); pink board, usual direction; untested on car |
| | `demo6_turn_budget` | `universal_pink_turnbudget.json` | demo 5 + whole-turn budget, both sides, every blind frame: over 3.0 full-lock s left / 3.4 right -> lock to the other side (22:23: off board after the left U, right spins); untested on car |
| | `demo7_steady` | `universal_pink_steady.json` | demo 2 + contra gate (after 0.2-2.5 s at a lock and a lost line, a line far on the OTHER side is believed only after 3 frames of it in 0.4 s: runs 22:48 / 21:59 / 22:51) + adaptive board white balance (curve lane blind 80-90 % -> 6-21 % in the hallway). Research: `outputs/research_1214/README.md`. Sim 2026-12-14 with the NEW car's locks (`SIM_CAR_SET=max_steer_left_deg=20.7,max_steer_right_deg=24.5`; the default yaml is the old car): demo 7 92/96 clean first laps, 11 exits vs demo 1 / 2 90/96, 13; pink_b 28/28. Untested on car |
| | `demo3_motion_map` | `universal_pink.json` | Demo 1 steering with display-only Map 19, recorded motion and optional board size |
| `simulator/` | `demo1_sim_warren`, `demo2_sim_mini_monaco`, `demo3_sim_universal` | | Donkey sim x2, our sim (`tools/sim_lap.py`) |
| `white_board/` | `demo1_universal_white`, `demo2_universal_watch` (no driving), `demo3_unique_u_demo13`, `demo4_unique_u_demo17` | `universal.json`, `real_car_v8_uturnin.json`, `real_car_v12_mirror.json` | white board, black lines (back from the archive 2026-12-13 22:54) |
| `black_white_board/` | `demo1_universal_black_white` | `universal_black_white.json` | black road, white lines; sim only, never on the car |
| `black_yellow_board/` | `demo1_universal_black_yellow` | `universal_black_yellow.json` | black road, yellow dashes; sim only, never on the car |

The other pink demos (2-7 of the afternoon) were moved to `archive_demos/old1213pm_*`; the white and black board demos were
moved back to `demo_run/<board>/` at 22:54;
`archive_demos/WHY_ARCHIVED_1213.md` says why each one is not the base, and describes the base version's one
open problem (spin at the end of the left bend, before the right U by the sign).

### Motion map

Demo 3 drives the car. Start on the board so the camera can sample its colour.
The blue line follows the estimated rear axle. Green shows the fitted lane where the camera
saw paint and orange marks gaps inferred from motion. The speed model learns from recent
ground travel in 0.4 s windows. A video gap over 0.5 s breaks the current learning segment.
The map never sends steering or throttle commands.

The launcher passes `--board-cm 70 100`. Change the numbers for another board or omit the
option for unknown sizes. This is a bounded, uniform scale correction on exported distances
and coordinates after closure. It uses the visible board area and may be biased if part of
the board stays hidden. The live tracker stays in camera coordinates.

For offline verification run the following from the project root.

```sh
.venv/bin/python tools/replay_room_map.py outputs/run_20261213_152317 --board-cm 70 100
.venv/bin/python tools/replay_room_map.py outputs/run_20261213_152317 --board-cm 70 100 --drop-burst 3
```

The replay uses recorded timestamps and commands, stopping at the first verified lap or
end of video. Results go to `outputs/room_replay/`. The second command skips three frames
per 50. In the JSON, `vehicle_path_m` and `centerline_m` share the same sampled progress
on a closed lap. `inferred_samples` separates gaps from direct support. Without a closure
only the provisional rear axle trace is available.

## Launchers (reorganized 2026-12-09)

Ten double-click launchers in the repo root, in test order. The old ones are in `archive_demos/`
(still runnable from there; their configs are unchanged, in `config/archive/`).

| Launcher | Config | What it is |
|---|---|---|
| `demo1_sim_warren.command` | (Donkey sim) | Donkey simulator, Warren track, 60 s |
| `demo2_sim_mini_monaco.command` | `config/sim_mini_monaco.json` | Donkey simulator, Mini Monaco, 60 s |
| `demo3_sim_xhome.command` | `config/real_car_v5_leftcap.json` | Our second simulator (`tools/sim_lap.py`): the home board `x_home` with the real car's model, 0.2 s delay, video; args `[LEFT_LOCK_DEG] [SEED] [SECONDS]` |
| `demo4_real_car_slow.command` | `config/real_car_slow.json` | Legacy fallback (old engine, RTSP) |
| `demo5_real_car_v3_base.command` | `config/real_car_v3_lap.json` | v3.0 ASG4 baseline (was demo 9) |
| `demo6_real_car_leftcap16.command` | `config/real_car_v5_leftcap.json` | **Main candidate** v5.0 (was demo 14): demo 5 + `lock_v_floor` 20 + speed ≤ 16 % into left turns |
| `demo7_real_car_leftcap18.command` | `config/real_car_v5_leftcap18.json` | = demo 6 with the cap at 18 % (if 16 % stalls at full lock) |
| `demo8_real_car_fast_straights.command` | `config/real_car_v5_leftcap_fast.json` | = demo 6 + 40 % on straights, 0.1 s brake (40 → 16 into left turns) |
| `demo9_real_car_curve_ramp.command` | `config/real_car_v42_ramp.json` | v4.2 curve lane + turn clamp (was demo 13), for A/B |
| `demo10_real_car_watch.command` | `config/real_car_v5_leftcap.json` | Watch only, NO commands: the demo 6 pipeline (UDP + ASG4 detection) recorded |

Note: the `_comment` texts inside the configs and older notes below use the old demo numbers
(demo 9 = now demo 5, demo 13 = now demo 9, demo 14 = now demo 6).

**Configs.** `config/` holds only what is in use (9 files): `default.json` (`run.py` / `run_sim.command`
without `--config`), `sim_mini_monaco.json` (demo 2), `real_car_slow.json` (demo 4),
`real_car_slow_v11.json` (base of `calibrate_my_car.command`), `real_car_v3_lap.json` (demo 5),
`real_car_v5_leftcap.json` (demos 3, 6, 10), `real_car_v5_leftcap18.json` (demo 7),
`real_car_v5_leftcap_fast.json` (demo 8), `real_car_v42_ramp.json` (demo 9). Everything else (21 files:
v0.8-v0.14 slow versions, v1.0 lap controller, v2.0 ff, medium / whiteboard, v3 regular / fast,
v4.0 curve, demo10 metric, sim tight turns) is unchanged in `config/archive/`; the archived launchers,
tests and tools (`tools/sim_lap.py` default `--config`) point there.

**v5.0 left-turn speed cap** (`asg.left_cap_speed`, `asg.left_cap_ef`; off by default): while the
PD's far point is into a LEFT turn (`e_far <= left_cap_ef`, -0.4 lane widths) and the car moves,
speed ≤ `left_cap_speed`. It is applied last (after turn clamp / straight speed / start ramp) and is
what the delay model replays. Why: the left lock is the car's weaker side (~16.3° vs 19.5° right).
Sim (`x_home`, 0.2 s, 12 seeds × 60 s), demo 6: left lock 16.3° 20 exits (all at the corner after
the S: geometry, no software fix found), 17.6° 0 exits / 12 clean laps, 19.5° 2 exits. The sim car
is kinematic (no slip), so it cannot show the benefit of a slower turn; the real car may.

## Donkey Car demo (Mac)
Put the simulator in `sim/` (`sim/DonkeySimMac/donkey_sim.app`, see
[docs/SIMULATOR.md](docs/SIMULATOR.md)), then **double-click `run_sim.command`**
in Finder, or in Terminal:

```bash
./run_sim.command                  # generated_track, until you press q in the window
./run_sim.command warren 60        # another scene, 60 seconds
```

It creates `.venv` the first time, starts the simulator, drives it with
`run.py --sim --record` (window open, `q` = stop), closes the simulator and
opens the run folder: `overlay.mp4`, `original.mp4`, `commands.csv`,
`sim_telemetry.csv`, `sim_summary.json` (laps, lap times, real-time factor).

## Real car: lap controller v1.0 (no launcher)

Demos 9-14 were removed on 2026-12-08: demo 4 drove the real car best. To try the lap
controller, run `run.py --rtsp --drive --record --config config/archive/real_car_lap.json`.
That config turns on the lap controller (`lap.enabled`, `src/mobilcar/lap_controller.py`), which
replaces the old steering logic on the real car: it works in metres through the measured fisheye
mapping, predicts where the car will be after the 0.53 s delay, and picks the wheel angle by
rolling the car's own motion forward over the seen line (the board's bends are tighter than the
car can turn, so it must use the lane). See docs/ALGORITHM.md, "v1.0".

Check it in the simulator first (ASG4_OOP twin of the car on the home board):

    .venv/bin/python tools/sim_lap.py --seeds 0 1 2            # one lap each, CSV + track picture
    .venv/bin/python tools/sim_matrix.py --seeds 24             # 60 s runs, plus delay / speed variations
    .venv/bin/python tools/sim_lap.py --oracle                  # true line instead of the detector

Simulator, 2026-12-08: 24/24 seeds drive the first lap clean, 21/24 two laps in a row. With the
car's speed 20 % off or the delay 0.08 s off from the values the controller assumes, most runs
fail: re-measure the car (calibrate_my_car.command) if it behaves differently.

## v3.0 — demos 9, 10, 11 (2026-12-09; now demo 5 and `archive_demos/`)

Three launchers drove the full lap at three speeds with the same engine (demo 9 is now
`demo5_real_car_v3_base.command`; demos 10 and 11 are in `archive_demos/`):

| Launcher | Config | Bends | Where the road ahead reads straight |
|---|---|---|---|
| `demo5_real_car_v3_base.command` (was demo 9) | `config/real_car_v3_lap.json` | 20–30 % (bytes 147–149) | same |
| `archive_demos/demo10_real_car_regular.command` | `config/archive/real_car_v3_regular.json` | 20–30 % | 40 % (byte 152), brake 0.1 s on bend entry |
| `archive_demos/demo11_real_car_fast.command` | `config/archive/real_car_v3_fast.json` | 20–30 % | 55 % (byte 155), brake 0.15 s on bend entry |

Speeds are ASG4 units (`car.command_map: "asg4"`: Speed > 0 = 0x80 + 14 + Speed % × 24; Wheel 50 = 0x80).

What changed, and why:

1. **Video delay ~0.5 s → ~0.2 s** (`stream.source: "udp"`, `src/mobilcar/udp_video.py`). The car also
   sends its video as UDP fragments to port 1234; ASG4_OOP decodes that in a worker process (PyAV,
   one thread, newest frame only, frames > 150 ms late dropped) and measured glass → loop 168 ms.
   Our RTSP + OpenCV path measured ~510 ms (`calibration/mine`). Every steering problem since run 12:01
   was a late reaction to that delay. If no UDP frame arrives in 5 s, the run switches to RTSP by
   itself (and the delay model to 0.35 s, the best value in the sim at 0.55 s real delay).
2. **Perception + control from ASG4_OOP** (`vendor/asg4`, unchanged, commit in `VENDORED.md`;
   adapter `src/mobilcar/asg_engine.py`): their detector (no trapezoid / bird's-eye: scan bands in
   the image, dash chains, solid-line guard, paper polarity), alpha-beta filter, edge tracker
   (holds the turn through dropouts), image-space PD with the command-history delay compensation.
   On our demo9 recording it finds the dashed centre directly in 93 % of on-board frames.
   On the same car model it drove this board's layout (ASG4 S14o, first lap clean).
3. **Keep the lane centre before a bend** (`asg.pd`: `k_inside 6`, `inside_cap 0`,
   `inside_max_share 0`). Leaving the S, the car used to ride the inner (left) line of the next
   corner; that corner turns 174° in 0.45 m (centre radius ≈ the full-lock radius), so from the inner
   line even full lock leaves the lane (demo9 run 00:33: full left 9 s, still out). The inward pull now
   brings the car back to the centre before it turns in. Sim (ASG4's simulator, x_home = this board,
   0.2 s delay, 8 seeds × 2 laps): 3–4 exits in 16 laps vs 13–18 for the stock ASG4 settings; with an
   18° left lock (our turn-circle test) 0 exits in 12 laps.
4. **Straight speed** (demos 10, 11, `asg.straight_*`): the speed goes up only while the dashed centre
   ahead is near the car's axis (|e_far| and |e_near| < 0.35 lane widths) for 0.25 s; the first frame
   that is not straight drops back to the bend speed, with a short brake.

Nothing here is tied to this track. The older launchers (`demo5..8`, `old_demo9_real_car_ff.command` (v2.0),
`old_demo10_real_car_metric.command`) are in `archive_demos/`; `demo4` stays in the root.

Check after a run: the console prints `Video: the car's UDP stream ...` (or the RTSP fallback line)
and `Engine: ASG4 ...`; `timing.csv` has the per-frame times; the overlay shows the detected centre
(yellow), the edges (magenta), the near / far points, `tier` (0 = centre line seen) and `e` / `far`.

## Real-car speed profiles

The three launchers (demo 4 in the root, demos 5 and 6 now in `archive_demos/`) use the same
lane-following and turn-recovery logic:

| Launcher | Config | Straight ceiling | Tight-turn cap | Large lane-correction cap |
|---|---|---:|---:|---:|
| `demo4_real_car_slow.command` | `config/real_car_slow.json` | 62% | 36% | 36% |
| `archive_demos/demo5_real_car_regular.command` | `config/archive/real_car_medium.json` | 82% | 52% | 38% |
| `archive_demos/demo6_real_car_fast.command` | `config/archive/real_car_whiteboard.json` | 98% | 64% | 40% |

`archive_demos/old_demo9_real_car_ff.command` (`config/archive/real_car_ff.json`, v2.0, 2026-12-09) uses another
steering law on the demo4 settings: pursuit of the line in ground metres (12 cm and 24 cm aims),
never steering to the outside of a turn in view unless the car is near the lane's edge. Speed
goes above 50 % only when the line ahead is seen straight, and the throttle pulses while a sharp
turn is within reach. No corner hold or S-switch. Not yet run on the real car.

These are command percentages, not measured vehicle speeds. The respective
motor-byte ceilings are 166, 174 and 182 (128 means stop), so the modes differ
in actual motor commands as well as displayed percentages. Visibility, obstacles,
steering and lane displacement can lower the requested speed further.

Acceleration requires five consecutive frames of centered, settled tracking;
stable bends can accelerate within their corner cap. At higher speeds, the
controller looks farther along straights, while keeping a shorter target for
the first bend in a slalom. Losing the camera's lane cue retains the last measured
turn and its requested steering for up to six seconds at reduced speed. Three
consistent, nearby lane observations release recovery; a neighbouring lane or a
cached frame alone cannot release it. An expired recovery stops the car.

Real-car turns follow the measured center, without an outside approach or apex
offset. The yellow line is the detected center; cyan shows the steering target.
In 180/200/270-degree curves, pursuit
uses the entry leg rather than jumping to a nearby return leg. Repeated center-line
or paired-border measurements continuing the same turn can resume tracking when
the road appears across the image; a lone distant edge cannot.

On a confirmed straight exit, old turn memory is released even when a moderate
lateral correction is needed. A distant next bend cannot suppress centering on
that exit. Hard steering used only to correct a straight-road offset is not saved
as a new turn: if the line then disappears, speed falls and steering unwinds.
On a nearly aligned straight, lateral rejoining is limited to a moderate steering
angle instead of full lock; sharp measured bends retain full steering authority.
Live control sends the command before drawing the display/recording overlay.
This reduces command delay; it does not raise the camera's native frame rate.

Demo 4 also slows down when it leaves the S (v0.15, `s_exit_slow`): when a long hold
at the right lock ends (the dip at the bottom of the board), the throttle pulses between
the speed and 0 (`s_exit_duty` of each `s_exit_period_s`) until the left U after it is
over, for at most `s_exit_max_s`. Speed 50 % is already the lowest speed at which the
car moves, so pulsing is the only way to go slower there.

Closed-loop whiteboard simulation and recorded-camera replay help check these
changes, but do not establish a physical lap time. Replays reuse fixed images and
cannot show how a real car would move under the new commands.

## Quick start
You need Python 3.9+.

```bash
git clone https://github.com/Haim-Barby/mobilcar
cd mobilcar
pip install -r requirements.txt
python run.py --video path/to/fpv_video.mp4
```

The result is in `outputs/run_<date>_<time>/`:
- `commands.csv` — one row per frame: `time,frame,wheel,speed,processed` (always)

With `--record` (v0.4: videos are not saved by default, only when you want
them, e.g. the final demo) also:
- `overlay.mp4` — the video with the lane center (yellow), edge lines (magenta),
  lane area (green), target path in curves (cyan), the lookahead point (red),
  the far point (blue), the ROI (cyan), `Ahead: STRAIGHT / CURVE L / CURVE R`
  and the `Wheel` / `Speed` values
- `original.mp4` — camera frames before drawing the overlay. Simulator runs keep the full 16:9 view. Real-car runs use the configured road crop.
  Both videos have one frame per camera frame (live too) and play at the
  measured stream speed.

Training videos: the course Drive folder
(https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k).
Videos are not stored in git.

## Usage

| Command | What it does |
|---|---|
| `python run.py --video race.mp4` | Offline run on a recorded video. **Never sends anything to the car.** |
| `python run.py --video race.mp4 --show` | Same, and shows the overlay while it runs (`q` = quit). |
| `python run.py --video race.mp4 --record` | Same, and also saves `original.mp4` + `overlay.mp4`. |
| `python run.py --video race.mp4 --every 2` | Processes every 2nd frame (simulates a slower laptop). |
| `python run.py --image frame.png` | One still image → `outputs/frame_overlay.png`. |
| `python run.py --rtsp` | Live from the car (`rtsp://172.16.11.1/live/ch00_1`), **watch only** — no commands are sent. |
| `python run.py --rtsp --drive` | Live, and **drives the car** over UDP. `q` / Ctrl+C stops the car. |
| `python run.py --rtsp --drive --record` | Live, drives the car, and saves both videos (the demo run). |
| `python run.py --sim` | Drives the **Donkey Car Simulator** (start `donkey_sim` first) with the same pipeline as the car. |
| `python run.py --sim warren --seconds 60` | Another simulator scene, for one minute. |
| `python run.py --rtsp rtsp://OTHER/URL` | Live from another stream URL. |
| `python run.py --video race.mp4 --config my.json` | Use other parameters. |

Every run saves `commands.csv`; add `--record` to also save `original.mp4` and `overlay.mp4`.

**Before `--drive`:** connect the laptop to the car's WiFi, put the car on a
stand (wheels in the air), check that the wheels turn the right way, then start
with a low `car.throttle_max_byte` in the config.

## Configuration
All numbers are in [`config/default.json`](config/default.json): ROI trapezoid and
horizon, detection thresholds, near / far lookahead, curve thresholds
(`curve_straight_deg`, `curve_sharp_deg`), speeds (`speed_straight_max`,
`speed_curve_min`, `brake_distance_frac`, `accel_per_s`), inner-line hugging
(`inner_hug_offset`), line-lost timeout, car IP / port.
Copy it, change values, and pass it with `--config`. The meaning of every
parameter is in [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Tests
```bash
pip install pytest
python -m pytest
```
The tests use synthetic road frames (dark road, white dashed center line,
solid edge lines) with a known lane center.

## Project structure
```
run.py                     command line entry point
config/default.json        all parameters
src/mobilcar/
  config.py                loads the JSON config
  roi.py                   fixed crop, trapezoid ROI, horizon, bird's-eye warp (REQ-03)
  lane_detector.py         center line / edge lines detection (REQ-04..06)
  controller.py            far zone speed plan, inner-line hug, Pure Pursuit + PD,
                           line-lost logic (REQ-07, 08, 10, 11, 22, 26)
  overlay.py               full lane / center line, Ahead, Wheel / Speed (REQ-12, 13)
  recorder.py              overlay video, original video, CSV (REQ-14..16)
  car_link.py              UDP packets to the car + 300 ms watchdog (REQ-09, 23)
  pipeline.py              video / image / live / simulator runs, reconnect (REQ-01, 02, 24)
  sim_link.py              Donkey Car Simulator over TCP: frames in, Wheel / Speed out (REQ-17)
tests/                     pytest unit tests on synthetic frames
docs/SRS.md                requirements
docs/ALGORITHM.md          how the algorithm works, parameters, REQ trace
docs/SIMULATIONS.md        review of existing simulators (ToDo 3)
docs/SIMULATOR.md          the simulator we use and how to run it (ToDo 4)
```


## What we used

| What | What it is for |
|---|---|
| Python 3.9+ | The control program (`run.py`, `src/mobilcar`). |
| OpenCV (`opencv-python`) | Read the RTSP stream and recorded videos, resize to 640×360, bird's-eye warp, lane detection, draw the overlay. |
| NumPy | Image arrays, line fits and the controller. |
| pytest | Unit tests on synthetic road frames and a fake simulator server. |
| Donkey Car Simulator (Unity `sdsandbox`, v22.11.06) | The FPV simulation for ToDo 4 and 5. Same Wheel / Speed pipeline as the car. The app is not in git; download it from the [gym-donkeycar releases](https://github.com/tawnkramer/gym-donkeycar/releases) into `sim/`. |
| JSON over TCP (`src/mobilcar/sim_link.py`) | Talks to that simulator directly. The PyPI `gym-donkeycar` package from 2019 does not run on current Python. |
| Recorded course FPV videos | Offline overlay and detection checks (ToDo 6, assignment item 2a). Not stored in git. |
| UDP `172.16.11.1:23458`, about 20 Hz | Wheel / Speed commands to the real car. **Not yet tested on the physical car.** |
