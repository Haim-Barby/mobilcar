# Demos archived 2026-12-13 evening (`old1213pm_*`)

After run 21:32 (`outputs/run_20261213_213222`) the user chose **demo_run/pink_board/demo1_basic_version.command**
(= the exact launcher of the good 12:15 run; git tag `pink-1215` for the code, `basic-v1` for this state) as the
base version. Every other car demo was moved here. They still run from here (configs unchanged in `config/`).
`demo_run/simulator/` stays (simulator tools, not car versions).

| Archived launcher | Config | What it was | Why it is not the base |
|---|---|---|---|
| `old1213pm_pink_board_demo2_pink_fliplock` | `universal_pink_fliplock.json` | basic + full lock on the tracked side when blind (`asg.hold_flip_lock`) | Runs 17:17/17:18: "better than demo14", but 5 of 8 passes failed at the sharp RIGHT U by the sign: blind HOLD steered LEFT from ASG4's stale far point (same failure as the basic version, not fixed by the flip lock). |
| `old1213pm_pink_board_demo3_pink_holdside` | `universal_pink_holdside.json` | demo2 + hold side (curve-lane bend votes, 0.2 s wait) | Only ever run at 21:14-21:15 in the hallway (other place, curve lane blind 50-59 %), so never judged in the office room. Replay of 21:32: at the 20.0 s failure it steers right for only 0.3 s, then goes back to full left (vote window ran out), so it would not have saved that lap. |
| `old1213pm_pink_board_demo4_pink_map` | `universal_pink.json` + `--map-drive 19` | basic drive + room map 19 (display only) | Same steering as the basic version; the map never closed on the pink board (runs 12:26, 15:49). |
| `old1213pm_pink_board_demo5_pink_topview` | `universal_pink.json` + map 19 | demo4 + board top view after the run | Same steering; the picture is an offline tool, not a drive version. |
| `old1213pm_pink_board_demo6_pink_paper140` | `universal_paper140.json` | pink counts as paper for the curve lane, no white balance | Run 16:30: user "worse". |
| `old1213pm_pink_board_demo7_pink_bend_veto` | `universal_pink_veto.json` | demo4 + mirror-guard bend veto | Runs 16:56/16:57: "did not help". |
| `old1213pm_white_board_demo1_universal_white` | `universal.json` | universal, white board | For the white board; sim only, not tested on the car. |
| `old1213pm_white_board_demo2_universal_watch` | `universal.json` | watch only (no driving) | Tool, not a drive version. |
| `old1213pm_white_board_demo3_unique_u_demo13` | `real_car_v8_uturnin.json` | old home-track U logic (v8.0) | Old white home board only; run 23:03: U cut inside 4/4. |
| `old1213pm_white_board_demo4_unique_u_demo17` | `real_car_v12_mirror.json` | v8 + mirror guard (v12.0) | Old white home board only; never tested on the car. |
| `old1213pm_black_white_board_demo1_universal_black_white` | `universal_black_white.json` | black road, white lines | Other board; sim only, never tested on the car. |
| `old1213pm_black_yellow_board_demo1_universal_black_yellow` | `universal_black_yellow.json` | black road, yellow dashes | Other board; sim only, never tested on the car. |

## The one open problem of the basic version (run 21:32)

Two spins, at 16.5-22 s and 35-39.5 s (room heading: the car turned +440 deg and +385 deg left, a good lap turns
~+180 deg there), so it ended up facing back. Both are at the end of the left bend, just before the sharp RIGHT U
by the sign (the same place as the 17:17 failures):
- the line goes blind as the car leaves the left bend (wheel ~15-35);
- ASG4's far point reads the line to the LEFT (e_far -0.7 -> -1.0), then HOLD keeps that stale far point
  (-2.9..-3.3) -> full LEFT for ~2 s -> full circle;
- the curve lane (dashes on the ground) saw the RIGHT turn the whole time: turn cue R88, e_far +0.1..+1.6 during
  the HOLD. HOLD does not use it.
- In the good laps ASG4 happened to catch one frame of the right U (e_far +2..+5) and the mirror guard went full right.

**2026-12-13 22:54:** the white board, black/white and black/yellow demos (the six `old1213pm_white_board_*`,
`old1213pm_black_white_board_*`, `old1213pm_black_yellow_board_*` rows above) were moved back to
`demo_run/white_board/`, `demo_run/black_white_board/`, `demo_run/black_yellow_board/` (user's request), names
without the `old1213pm_<board>_` prefix. Their rows above are kept for the history.
