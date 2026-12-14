# Results and conclusions (To Do 11)

Version 1.0, 2026-12-14, Haim Barby.

## Final result
- **The Golden Demo, run 2026-12-14 21:16: 4 laps in the first 60 s** (about 15 s a lap) on the pink board, with the computer driving alone. 78.8 s of driving in total, 0 stops, lane tracked in 68 % of frames, 24.9 frames a second, 13.5 ms per frame.
- **The assignment minimum (one lap in under 60 s) is met four times over in one minute.**
- Video: see the top of the [README](../README.md). All recorded races: [races/](../races/). How each number was measured: [TRAINING_AND_BENCHMARK.md](TRAINING_AND_BENCHMARK.md).

## The framework in one paragraph
The laptop receives the car's camera over UDP, turns the pink board into a clean "white paper" picture, finds the lane with two detectors (scan bands, plus line shapes on the ground in metres), steers with a PD controller that aims for where the car will be when the command acts, and sends Wheel and Speed back 25 times a second. A watchdog stops the car if frames or commands stop. Every run saves the original video, the overlay video and a CSV with one row per frame. The same code runs on recorded videos, in two simulators and on the car.

## What worked
- **The same pipeline everywhere.** Recorded videos, the simulators and the live car run the same detection and control code, so a fix found on a recording could be checked in the simulator and then on the car.
- **Lower delay.** Sending the video over UDP instead of RTSP cut the delay from camera to wheels from about 0.5 s to about 0.2 s. This was the biggest single improvement.
- **A measured car model.** The delay, turning circles and dead zone were measured on the real car ([tools/calibrate_car.py](../tools/calibrate_car.py)), not assumed. The first controllers assumed a 30° lock; the real car turns much less.
- **Learning from every failure.** Every run was recorded. Each turn rule in the final version came from a specific failure in a recording and was kept only after replay, the simulator and the car agreed.
- **Board colour handling.** The pink-board view and the colour balance at the start let the same code drive in different rooms and light.

## What was hard
- **The tight U-turns are at the car's physical limit.** At full lock the car's turning circle is about the size of the U-turn, so the entry point decides everything.
- **Driving blind in sharp turns.** The camera is low, so in a sharp turn the lines leave the picture for about 1-1.5 s. Almost every exit we recorded started with a wrong decision in such a blind moment.
- **A large spread between runs.** The same code on the same board gave very different runs (light, battery, the start position). One good run proves little; each version needed several runs.
- **The simulator is not the car.** Versions that passed in the simulator sometimes failed on the board, mostly in the U-turns. The simulator was useful to reject bad ideas, not to prove good ones.
- **A faulty first car.** The first car turned left much wider than right. We only found this by measuring; the swap to a new car on 2026-12-09 changed the calibration.

## Requirements not met
- **The smartphone web app (SRS REQ-19..21)** was not built. The run is started by a double-click on the laptop and stopped with `q` / Ctrl+C. We spent the time on making the car complete laps, which is the pass condition.
- **Detection accuracy against hand-labelled frames (REQ-25)** was not measured. The share of frames where the lane is tracked is used instead.

## If we had more time
1. **A simple phone page** with Start / Stop and the live overlay (REQ-19..21).
2. **A wider-angle or higher camera**, so the car does not lose the line in the sharp turns.
3. **A lap map that steers.** The car already builds a map of the track while driving (display only). Using it to start each sharp turn at the right point would remove most blind moments.
4. **Faster laps.** The speed is capped low (20.5-22) for safety. With fewer blind moments the cap on the straights could rise.
