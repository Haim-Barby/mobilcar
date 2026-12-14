"""Pink Board Demo 20: Lap 1 maps the track (Demo 8 stable camera), Lap 2+ takes full control
with pre-planned optimal racing-line commands (Pure Map-Follow + camera safety fallback).

Completely self-contained under tools/pink20/ — zero edits to any existing demo or core driving code.

Usage:
  Live driving:  .venv/bin/python tools/pink20/drive.py --drive --board-cm 70 100
  Watch-only:    .venv/bin/python tools/pink20/drive.py --watch --board-cm 70 100
  Offline check: .venv/bin/python tools/pink20/drive.py --video outputs/run_20261214_132529 --out /tmp/d20
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor/asg4")]

from mobilcar import asg_engine, demo17, pipeline
from mobilcar.config import load_config
from mobilcar.room_map import RoomMapDrive

from tools.pink20.optimal_planner import OptimalController, OptimalPlan

PROFILE = ROOT / "config/universal_pink_blip.json"


class Demo20Pipeline(asg_engine.AsgPipeline):
    """Wraps a Demo 8 AsgPipeline: Lap 1 maps via RoomMapDrive, Lap 2+ drives the OptimalPlan."""

    def __init__(
        self,
        base_pipe: asg_engine.AsgPipeline,
        *,
        board_cm: tuple[float, float] | None = (70.0, 100.0),
        threaded_map: bool = True,
        v_straight: float = 27.0,
        v_corner: float = 19.0,
        v_hairpin: float = 18.0,
        max_offset_m: float = 0.020,
    ):
        self._base_pipe = base_pipe
        self.threaded_map = threaded_map
        self.v_straight = v_straight
        self.v_corner = v_corner
        self.v_hairpin = v_hairpin
        self.max_offset_m = max_offset_m

        self.mapped = RoomMapDrive.for_live(base_pipe, accelerate=False)
        self.mapped.learner.board_cm = board_cm
        if not threaded_map:
            # Offline deterministic mode: stop background thread and call observe() synchronously
            self.mapped.close()

        self.plan: OptimalPlan | None = None
        self.controller: OptimalController | None = None
        self._last_v_mps = 0.17
        self._last_pose_xy = None
        self._last_pose_t = None
        self.rows: list[tuple] = []
        self.last = None

    # Forward AsgPipeline methods/attributes expected by pipeline.run_live / FrameReader / Recorder
    def __getattr__(self, name):
        return getattr(self._base_pipe, name)

    def set_latency(self, latency_s: float) -> None:
        self._base_pipe.set_latency(latency_s)

    def latency_s(self) -> float | None:
        return self._base_pipe.latency_s()

    def crop(self, frame):
        return self._base_pipe.crop(frame)

    def _quick_p_bot(self, frame) -> float:
        """Zero-lag board check on the driving thread so off-board safety never waits for map thread."""
        ref = self.mapped.learner.board.ref
        if ref is None:
            return 1.0
        hsv = cv2.cvtColor(frame[300:352], cv2.COLOR_BGR2HSV)
        hue = np.abs((hsv[..., 0].astype(int) - ref[0] + 90) % 180 - 90)
        same = (hue < 12) & (np.abs(hsv[..., 1].astype(int) - ref[1]) < 70)
        return float(same.mean())

    def _maybe_build_plan(self) -> None:
        if self.plan is not None:
            return
        learner = self.mapped.learner
        if learner.centerline is None:
            return
        mp = self.mapped.motion.p
        lat = self._base_pipe.latency_s()
        latency_s = float(lat) if lat is not None else float(mp.latency_s)
        max_left = abs(float(mp.steer_rad(0.0)))
        max_right = abs(float(mp.steer_rad(100.0)))
        self.plan = OptimalPlan.build(
            learner.centerline.copy(),
            step_m=learner.STEP,
            wheelbase_m=float(mp.wheelbase_m),
            max_left_rad=max_left,
            max_right_rad=max_right,
            latency_s=latency_s,
            max_offset_m=self.max_offset_m,
            v_straight=self.v_straight,
            v_corner=self.v_corner,
            v_hairpin=self.v_hairpin,
        )
        self.controller = OptimalController(self.plan)
        print(
            f"[DEMO 20] Optimal plan ready! {len(self.plan.optimal_path)} stations, "
            f"curvature -{self.plan.curvature_reduction_pct:.1f}%, "
            f"speed {self.plan.plan_speed.min():.0f}-{self.plan.plan_speed.max():.0f}. "
            f"Switching to Pure Map-Follow!"
        )

    def _estimate_speed_mps(self, pose_xy: np.ndarray, t: float, cmd_speed: float) -> float:
        if self._last_pose_xy is not None and self._last_pose_t is not None:
            dt = t - self._last_pose_t
            if 0.01 <= dt <= 0.20:
                v_raw = float(np.linalg.norm(pose_xy - self._last_pose_xy)) / dt
                if 0.05 <= v_raw <= 0.45:
                    self._last_v_mps = 0.7 * self._last_v_mps + 0.3 * v_raw
        self._last_pose_xy = pose_xy.copy()
        self._last_pose_t = t
        v_cmd = 0.14 + 0.0055 * max(cmd_speed - 16.0, 0.0)
        return float(0.6 * self._last_v_mps + 0.4 * v_cmd)

    def step(self, frame, t: float, *, render: bool = True):
        # 1) Run Demo 8 camera pipeline (always computed so safety fallback is instant)
        res = self._base_pipe.step(frame, t, render=False)
        cam_wheel = float(res.command.wheel)
        cam_speed = float(res.command.speed)

        # Keep map motion delay synced with live UDP/RTSP latency
        latency = self._base_pipe.latency_s()
        if latency is not None and latency != self.mapped.motion.p.latency_s:
            self.mapped.motion.p = replace(self.mapped.motion.p, latency_s=latency)

        line, tier = self.mapped.measure(res)

        # Synchronous mode (offline replay / unit tests): update map before deciding Lap 2+ command
        if not self.threaded_map:
            self.mapped.observe(res.frame, t, line, tier)
            self.mapped._publish()

        # 2) Build optimal plan the instant Lap 1 closes
        self._maybe_build_plan()

        # 3) Decide command: Lap 1 = Demo 8 camera; Lap 2+ = Pure Map-Follow OptimalPlan (with safety fallback)
        out_wheel, out_speed = cam_wheel, cam_speed
        mode = "LAP1_MAP"
        reason = "learning"
        station_idx = -1
        dist_m = float(self.mapped.learner.distance)
        p_bot = self._quick_p_bot(res.frame)

        with self.mapped._lock:
            snap_cl, snap_lines, snap_pose, snap_tracking, snap_trail, snap_off_mask, snap_off_now, snap_off_reason, snap_phase = self.mapped._snapshot

        if self.plan is not None and self.controller is not None and snap_pose is not None:
            v_mps = self._estimate_speed_mps(snap_pose[:2], t, cam_speed)
            lat_s = float(latency) if latency is not None else self.plan.latency_s
            hint_idx = int(self.mapped.learner._index)
            opt_wheel, opt_speed, using_map, reason = self.controller.compute(
                pose=snap_pose,
                hint_idx=hint_idx,
                tracking=bool(snap_tracking),
                p_bot=p_bot,
                v_est_mps=v_mps,
                latency_s=lat_s,
                t=t,
                camera_wheel=cam_wheel,
                camera_speed=cam_speed,
            )
            station_idx = self.controller.last_idx
            if using_map:
                out_wheel, out_speed = opt_wheel, opt_speed
                mode = "OPTIMAL"
                res.command = replace(res.command, wheel=out_wheel, speed=out_speed)
                self._base_pipe._set_history(t, wheel=out_wheel, speed=out_speed)
            else:
                mode = "FALLBACK"

        # 4) Feed actual issued command into RoomMapDrive
        if self.threaded_map:
            self.mapped.submit(res.frame.copy(), t, line, tier, out_wheel, out_speed)
        else:
            self.mapped.issued(t, out_wheel, out_speed)

        lap_num = self.mapped.complete_laps + 1
        self.rows.append((
            round(t, 4), lap_num, mode, reason, station_idx, round(dist_m, 3),
            round(cam_wheel, 1), round(cam_speed, 1), round(out_wheel, 1), round(out_speed, 1),
            int(bool(snap_tracking)), round(p_bot, 3),
        ))

        res._demo20 = (mode, reason, lap_num, dist_m, out_wheel, out_speed, snap_pose, bool(snap_tracking))
        if render:
            self.render_result(res)
        self.last = res
        return res

    def render_result(self, res) -> None:
        self._base_pipe.render_result(res)
        res.overlay = self._draw_demo20(res.overlay, res)

    def redraw(self, frame, prev):
        out = self._base_pipe.redraw(frame, prev)
        if prev is not None and hasattr(prev, "_demo20"):
            out = self._draw_demo20(out, prev)
        return out

    def _draw_demo20(self, image: np.ndarray, res) -> np.ndarray:
        out = image.copy()
        info = getattr(res, "_demo20", None)
        if info is None:
            return out
        mode, reason, lap_num, dist_m, wheel, speed, pose, tracking = info

        # Clean top status bar
        if mode == "OPTIMAL":
            bar_col = (35, 130, 55)
            red_pct = self.plan.curvature_reduction_pct if self.plan else 0.0
            txt = f"DEMO 20 | LAP {lap_num} OPTIMAL MAP | w={wheel:.0f} v={speed:.0f} | curv -{red_pct:.0f}%"
        elif mode == "FALLBACK":
            bar_col = (40, 65, 195)
            txt = f"DEMO 20 | LAP {lap_num} SAFETY FALLBACK (CAMERA: {reason})"
        else:
            bar_col = (55, 65, 85)
            txt = f"DEMO 20 | LAP 1 MAPPING (Demo 8) | dist={dist_m:.2f}m | match={self.mapped.learner.last_inliers}"

        cv2.rectangle(out, (0, 0), (out.shape[1], 22), bar_col, -1)
        cv2.putText(out, txt, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # Inset map on the right
        with self.mapped._lock:
            centerline, lines, snap_pose, snap_tr, trail, off_mask, off_now, off_reason, _ = self.mapped._snapshot
        if trail is None or (not lines and not len(trail)):
            return out
        pane = out[83:204, -160:-8]
        pts_list = [trail, *lines]
        if self.plan is not None:
            pts_list.append(self.plan.optimal_path)
        points = np.vstack(pts_list)
        lo, hi = points.min(axis=0), points.max(axis=0)
        scale = min(102 / max(hi[0] - lo[0], 0.16), 134 / max(hi[1] - lo[1], 0.16))
        center = (lo + hi) / 2
        pane[:] = (25, 25, 25)

        def px(p):
            return np.rint((center - p)[..., ::-1] * scale + [76, 60]).astype(np.int32)

        if self.plan is not None:
            # Show learned lane (muted) + optimal racing line (bright cyan/green)
            cv2.polylines(pane, [px(self.plan.centerline)], True, (90, 95, 105), 1, cv2.LINE_AA)
            cv2.polylines(pane, [px(self.plan.optimal_path)], True, (110, 245, 130), 2, cv2.LINE_AA)
        else:
            if len(trail) >= 2:
                tpx = px(trail)
                if off_mask is not None and len(off_mask) == len(trail) and off_mask.any():
                    for i in range(1, len(tpx)):
                        is_off = bool(off_mask[i] or off_mask[i - 1])
                        cv2.line(pane, tuple(tpx[i - 1]), tuple(tpx[i]),
                                 (65, 70, 255) if is_off else (255, 164, 65),
                                 2 if is_off else 1, cv2.LINE_AA)
                else:
                    cv2.polylines(pane, [tpx], False, (255, 164, 65), 1, cv2.LINE_AA)
            cv2.polylines(pane, [px(line) for line in lines], False, (0, 210, 245), 1, cv2.LINE_AA)

        if snap_tr and snap_pose is not None:
            rear = px(snap_pose[:2])
            nose = px(snap_pose[:2] + 0.07 * np.array([math.cos(snap_pose[2]), math.sin(snap_pose[2])]))
            cv2.circle(pane, tuple(rear), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.arrowedLine(pane, tuple(rear), tuple(nose), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.45)
        return out

    def close_and_save(self, folder: Path) -> None:
        if self.threaded_map:
            self.mapped.close()
        self.mapped.save(folder / "lap_map.json")
        if self.plan is not None:
            extra = {
                "map_control_frames": self.controller.map_frames if self.controller else 0,
                "fallback_frames": self.controller.fallback_frames if self.controller else 0,
                "laps_seen": self.mapped.complete_laps,
            }
            self.plan.save_json(folder / "optimal_plan.json", scale=self.mapped.learner.metric_scale, extra=extra)
            img = self.plan.render_image(560, anchor_xy=self.mapped.learner.anchor_pose[:2])
            cv2.imwrite(str(folder / "optimal_map.png"), img)
        with (folder / "demo20_optimal.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "lap", "mode", "reason", "station_idx", "dist_m",
                        "cam_wheel", "cam_speed", "out_wheel", "out_speed", "tracking", "p_bot"])
            w.writerows(self.rows)


def _install_demo8(cfg_path: Path) -> None:
    mg = demo17.load_demo17(str(cfg_path))
    if mg is not None:
        demo17.install(mg)


def run_offline(run_dir: Path, out_dir: Path, board_cm: tuple[float, float] | None) -> Path:
    """Replay an existing recorded run synchronously through Demo 20 (deterministic verification)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _install_demo8(PROFILE)
    cfg = load_config(PROFILE)
    inner = asg_engine.make_pipeline(cfg)
    d20 = Demo20Pipeline(inner, board_cm=board_cm, threaded_map=False)

    rows = {}
    csv_path = run_dir / "commands.csv"
    if csv_path.exists():
        with csv_path.open() as f:
            for r in csv.DictReader(f):
                rows[int(r["frame"])] = (float(r["time"]), int(r["processed"]))

    cap = cv2.VideoCapture(str(run_dir / "original.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if rows:
            if idx not in rows or rows[idx][1] != 1:
                idx += 1
                continue
            t = rows[idx][0]
        else:
            t = idx / fps
        d20.step(frame, t, render=False)
        idx += 1
    cap.release()
    d20.close_and_save(out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", action="store_true", help="Live car: Lap 1 maps, Lap 2+ drives optimal plan")
    mode.add_argument("--watch", action="store_true", help="Live watch-only (no UDP drive commands sent)")
    mode.add_argument("--video", type=Path, help="Offline replay on a recorded outputs/run_* folder")
    ap.add_argument("--config", type=Path, default=PROFILE)
    ap.add_argument("--board-cm", type=float, nargs=2, default=[70.0, 100.0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--v-straight", type=float, default=27.0)
    ap.add_argument("--v-corner", type=float, default=19.0)
    ap.add_argument("--v-hairpin", type=float, default=18.0)
    args = ap.parse_args()

    board_cm = (float(args.board_cm[0]), float(args.board_cm[1])) if args.board_cm else None

    if args.video is not None:
        out = run_offline(args.video, args.out, board_cm)
        print(f"Demo 20 offline results saved to {out}")
        return

    _install_demo8(args.config)
    cfg = load_config(args.config)
    cfg.timing.overlay = False  # Keep top status bar clean for Demo 20 HUD
    inner = asg_engine.make_pipeline(cfg)
    d20 = Demo20Pipeline(
        inner,
        board_cm=board_cm,
        threaded_map=True,
        v_straight=args.v_straight,
        v_corner=args.v_corner,
        v_hairpin=args.v_hairpin,
    )

    orig_factory = asg_engine.make_pipeline
    run_folder = None
    try:
        asg_engine.make_pipeline = lambda _cfg: d20
        print("DEMO 20 | Pink Board Optimal Lap | Lap 1 maps (Demo 8), Lap 2+ drives optimal plan. q / Ctrl+C to stop.")
        run_folder = pipeline.run_live(
            cfg.video.rtsp_url,
            cfg,
            str(args.out),
            drive=args.drive,
            record=True,
        )
    finally:
        asg_engine.make_pipeline = orig_factory
        if run_folder is not None:
            d20.close_and_save(run_folder)
            print(f"Demo 20 optimal plan & maps saved in {run_folder}")


if __name__ == "__main__":
    main()
