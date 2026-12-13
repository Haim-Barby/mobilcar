# mobilcar — New detection trials (tried and dropped)

This file keeps new detection ideas that were tried and did not make it into the car, so the same idea is not tried again
without knowing what happened the first time.

---

## E1 — Ground-view detection ("treat the picture as 3D, not 2D"), 2026-12-11

**Status: dropped.** The code (`experiments/ground_view/`) was deleted. The car never drove with it.
It was tested offline only, on the recording of run 23:48 (`outputs/run_20261209_234859`, demo15).

### 1. What we saw

In the overlay video the yellow centre line "keeps going": it runs past the last dash, over the board
edge and up into the wall. Inside the left U after the S the detector often lost the line (HOLD).

Looking at the code, there are three geometric reasons:

1. **The centre line is a curve drawn on the flat picture.** ASG4 finds points on 14 horizontal scan
   rows and fits one curve x(y) through them, in image pixels. The overlay draws that curve from the
   horizon to the bottom of the picture, also where no dash was found. The controller reads the far
   point (`e_far`, row 245) from that drawn-on part.
2. **The U cannot be described by that curve.** In the U the line runs sideways across the picture,
   so one row can cross it twice. The curve gives one x per row, so it cannot follow it. This
   matches the earlier finding that the detector was blind in 56 % of the first 2.5 s of the U.
3. **The lens is a fisheye, and the driving code ignores that.** The detector's camera model
   (`vendor/asg4/app/vision/camera_model.py`, also `curve_lane.py`) is a plain lens with a guessed
   120° field of view. The measured lens of this car (about 98°, fisheye coefficients k1..k4, used in
   `tools/bird_ground_fit.py`) is not used for driving. A straight board edge therefore looks bent.

### 2. The assumption

> If we measure the line **on the board itself** (in centimetres, with the real lens) instead of
> **on the picture** (in pixels), the line will be correct, the U will look like a U, and so the
> steering commands will be right.

### 3. What was built (offline only)

- **Lens and board model.** Every pixel goes through the measured fisheye lens to a point on the
  board, in cm. Inputs: camera 3.2 cm high, horizon at row 192.
- **Detection on the board.** Dark ink is found in a top-down picture. Pieces up to 3.2 cm long count
  as dashes, longer ones as solid edge lines. The centre line is a chain of dashes, starting with the
  one nearest the car. Each link is 1.5 to 7 cm long and turns at most 55°. The line is never drawn
  past the last dash that was really seen.
- **Steering from it, to judge the commands.** The car steers at the point on the line 12 cm from
  the rear axle (pure pursuit). The wheel % comes from the measured full-lock circles: 23 cm diameter
  to the left, 20 cm to the right. There is no compensation for the 0.5 s camera delay.

### 4. Results

**What worked:**

| Check | Result |
|---|---|
| Lens model | A straight board edge (8.6 s), bent in the camera picture, came out straight on the board. |
| Shape | The U came out as a round arc. The edge lines were about one lane (5 cm) from the dashes. |
| No overshoot | The line stopped at the last dash seen. It did not run into the wall. |
| Speed | Detection took 3.4 ms per frame (p95 4.1 ms). |
| Smoother steering | Frame-to-frame wheel jumps over 30 %: old 88, new 15. |

**What did not work:**

| Check | Result |
|---|---|
| How far it sees | With the camera this low, the line is usable only about 15 to 20 cm ahead. A point 20 cm ahead on the line was found in only 23 % of the frames. |
| Coverage | Chain of 3+ dashes found in 64 % of the frames. Steering had a line in 69 %, held the last command in 14 %, had no line in 17 %. These shares include frames off the board. |
| **U entry** | At 7.6 s, before the left U, the old controller was already at full left (wheel 0). The new steering pointed **right** (72 %), back onto the line. It turned left about 1 s later than the old one. |
| Longer look-ahead | 15, 18 and 22 cm instead of 12 only softened that (65, 59, 51 %). None of them turned left in time. |

### 5. The error: why the assumption was wrong

Measuring the line correctly did not make the commands correct. The detection was not the limit;
**what the camera can see** was:

- **The U is out of sight.** The camera sits 3.2 cm above the board. Before the turn-in the U is
  beyond the ~20 cm the camera can measure, or out of the picture to the side. A correct
  measurement of what *is* visible still shows a line that goes straight or a little right.
- **Steering to the visible line turns in late.** When the car steers to the line it sees, it first
  goes back to the line and only then turns. This is the same failure seen in run 23:20
  ("short pursuit steers back to the line before a turn"). Better geometry does not fix it, because
  the U is not in the picture yet.
- **The car is already near its limit.** The car's full-lock circle is about the size of the U, so a
  turn-in that is ~1 s late cannot be recovered.

In short: the 2D-vs-3D problem was real (the old line overshoots, the lens is not modelled), but it is
not the reason the U fails. The U fails because the car decides from what it sees *now*, and the U
is not visible early enough.

### 6. What this means for the next step

- Do not try "better geometry" again as a fix for the U.
- The car has to **know the U is coming before it sees it**. For example, it can remember the track
  from the previous lap (after the S comes a left U), or use a timed turn-in after the S. See the lap
  learning work (`lap_controller.py`).
- The two geometry facts are still true for the driving detector. If they ever matter for something
  else:
  - the drawn line is extrapolated to the horizon, and `e_far` is read from that part;
  - the measured fisheye lens is not used.
