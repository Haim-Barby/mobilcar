"""The real car's path on the home board from a phone video, on the x_home track (S14r).

    python -m app.tools.phone_path races/s14q4_phone_b.mp4 --offset 19 [--out path.csv]

Each frame is registered to the traced reference frame (ORB + RANSAC homography, so the phone may be
handheld), the car is the largest yellow blob, and its board position is projected on x_home. Prints the
max outward offset per spot per pass, the same number `app.tools.board_screen` gives for the sim.
`--offset` = phone time - recording time (s), only for the time column of `--out` (the recording's clock).
The car's body is ~3 cm above the board, so an oblique view reads up to ~1 cm too far from the camera.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from app.sim import track_gen
from app.tools import trace_track as T
from app.tools.board_screen import TRACK, SpotWidth, table

REF_VIDEO = Path("races/s14q4_phone_a.mp4")    # the frame x_home was traced from
MAX_OFF_M = 0.12                               # farther from the centre line = not the car on the road


def board_path(video: Path, ref_video: Path = REF_VIDEO, rotate: str = "") -> np.ndarray:
    """(n, 3): phone time s, x m, y m in x_home's frame."""
    import cv2

    trace = T.trace(ref_video, board="home")
    ppm, origin = trace["px_per_m"], trace["origin"]
    ref = T.read_image(ref_video, T.HOME_T)
    H_board, _ = T.homography_corners(T.HOME_CORNERS, T.HOME_ASPECT)
    orb = cv2.ORB_create(4000)
    mask = np.zeros(ref.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(T.HOME_CORNERS)], 255)
    kr, dr = orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), mask)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    cap = cv2.VideoCapture(str(video))
    fps, rows, i = cap.get(cv2.CAP_PROP_FPS), [], -1
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if rotate:   # a portrait video of the board (S14k 16:42): turn it back to the reference's landscape
            f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE if rotate == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE)
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        yellow = ((hsv[..., 0] > 15) & (hsv[..., 0] < 35) & (hsv[..., 1] > 110) & (hsv[..., 2] > 120)).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(yellow, 8)
        if n < 2:
            continue
        j = 1 + int(np.argmax(st[1:, 4]))
        if not 80 <= st[j, 4] <= 6000:
            continue
        k, d = orb.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
        if d is None:
            continue
        good = [a for a, b in (p for p in bf.knnMatch(d, dr, k=2) if len(p) == 2) if a.distance < 0.75 * b.distance]
        if len(good) < 30:
            continue
        H, inl = cv2.findHomography(np.float32([k[a.queryIdx].pt for a in good]),
                                    np.float32([kr[a.trainIdx].pt for a in good]), cv2.RANSAC, 3.0)
        if H is None or inl.sum() < 25:
            continue
        p = T._tf(H_board @ H, cen[j][None])[0] / ppm
        rows.append((i / fps, p[0] - origin[0], -p[1] - origin[1]))
    return np.array(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rotate", choices=["", "cw", "ccw"], default="", help="turn each frame 90 deg first")
    a = ap.parse_args(argv)
    track = track_gen.get_track(TRACK)
    widths, rows, t_prev = SpotWidth(track), [], None
    for t, x, y in board_path(a.video, rotate=a.rotate):
        _, s, lat = track.project(np.array([x, y]))
        if abs(lat) > MAX_OFF_M:
            continue
        if t_prev is not None and t - t_prev > 1.5:     # lost for a while: a new pass
            widths.spot, widths.buf = "", []
        t_prev = t
        widths.add(s, lat, t)
        rows.append((t - a.offset, s, lat, x, y))
    if a.out:
        np.savetxt(a.out, rows, delimiter=",", fmt="%.4f", header="rec_t,s_m,lat_m,x_m,y_m", comments="")
    print(f"== {a.video.name}: {len(rows)} car positions\n{table(widths.passes, widths.inward, widths.secs)}")


if __name__ == "__main__":
    main()
