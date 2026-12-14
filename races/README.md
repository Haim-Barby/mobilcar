# Recorded races (To Do 9)

Every race was driven by the computer alone, with the real car, on the pink board or the white board. Each folder holds:
- `commands.csv`: one row per video frame (25 fps): `time,frame,wheel,speed,processed`. Wheel 0-100 (50 = straight), Speed 0-100 (forward only).
  - `frame` matches the video frames one to one (25 fps), so rows line up with the video by `frame`. `time` is measured by the clock (seconds from the start of the run), not counted from frames. In 5 runs it advances at about 24.5 frames per second, so by the end it is ahead of the video time (`frame` / 25): 2026-12-13 17:17 (24.59 fps, 1.3 s), 21:59 (24.40 fps, 2.3 s), 2026-12-14 13:25 (24.47 fps, 1.3 s), 15:41 (24.45 fps, 2.7 s), 20:03 (24.49 fps, 2.8 s). In the other runs the two agree (25.0 fps).
- `original.mp4` and `overlay.mp4`: the camera video and the overlay video. They are not in git (GitHub limits file size), so they are in one [Google Drive folder](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link): one sub-folder per run with `original.mp4`, `overlay.mp4` and `commands.csv` (the 10 runs marked Drive below: 7 on the pink board, 3 on the white board).
- `demo30_detection.csv` (only in `20261214_211621/`, The Golden Demo): the detection log of demo 30 / The Golden Demo, one row per processed frame: `time,state,tier,conf,source,curve_source,board_frac,ref_r,enh_ms,wheel,speed`. `state` is TRACKING or HOLD in this file (1335 and 629 rows); the share of TRACKING rows is the lane-tracked metric M5 (68.0 %).
- `lap_map.png` (some runs): the map of the track the car built while driving (for display only).

| Run | Board | Demo | Length | Notes | Videos |
|---|---|---|---|---|---|
| **[2026-12-14 21:16](20261214_211621/)** | pink | **The Golden Demo** | 78.8 s | **Best run: 4 laps in 60 s, 0 stops** | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 01 |
| [2026-12-13 21:59](20261213_215941/) | pink | curve side (demo 2) | 94 s | About 5 clean laps; the curve-side rule saved one turn | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 02 |
| [2026-12-14 15:41](20261214_154153/) | pink | blip (demo 8) | 125 s | Longest run | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 03 |
| [2026-12-13 13:23](20261213_132357/) | pink | demo 1 + lap map | 55 s | 3 laps, 0 exits | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 04 |
| [2026-12-13 14:29](20261213_142956/) | pink | demo 1 + lap map | 59 s | Good run | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 05 |
| [2026-12-13 12:15](20261213_121538/) | pink | base version (demo 1) | 77 s | The first really good run; became the base version | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 06 |
| [2026-12-14 13:25](20261214_132529/) | pink | anchor (demo 9) | 63 s | Fewest wheel locks of all runs | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 07 |
| [2026-12-09 19:55](20261209_195541/) | white | v3 base (old demo 5) | 85 s | The S was driven well; falls in the left U | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 08 |
| [2026-12-09 23:03](20261209_230319/) | white | U turn-in (old demo 13) | 56 s | The only white-board run that passed the U 4 of 4 times | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 09 |
| [2026-12-09 20:17](20261209_201707/) | white | left cap (old demo 6) | 86 s | The S was driven well; wide exit from the U | [Drive](https://drive.google.com/drive/folders/1ZpZ-VunZclJ6WtFm8SUjAm5C816Qvd6_?usp=share_link) 10 |
| [2026-12-13 17:17](20261213_171709/) | pink | flip lock (archived) | 77 s | "Much better"; falls only at the right U by the sign | CSV only |
| [2026-12-13 21:32](20261213_213222/) | pink | base version (demo 1) | 64 s | Confirmed as the base version (in another room) | CSV only |
| [2026-12-14 12:34](20261214_123404/) | pink | steady (demo 7) | 53 s | Laps 2 and 3 clean | CSV only |
| [2026-12-14 20:03](20261214_200335/) | pink | demo 100 | 140 s | Long run | CSV only |
