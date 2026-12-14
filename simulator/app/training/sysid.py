"""System ID for the real car, ~3 minutes, repeatable on the race surface (S13).

    # laptop on its normal WiFi; car on the race surface with >= 3 x 3 m clear; tape along a straight
    ./app/tools/car_probe/car_hop.ps1 -Module app.training.sysid -Out sysid_mat1.json
    # then measure how far the straight run went (start mark -> rear axle) and analyse:
    python -m app.training.sysid --analyze data/raw/s13a/sysid_mat1.json --dist-m 0.95 [--wheelbase-m 0.1]

Runs through the production path (`RealCar`: capture worker, keepalive, dead man, no-reverse clamp), with
raw channel offsets (`RealCar.set_raw`) so it measures the car, not the current mapping. Every stage is
announced by voice and in a label window; **Space / Esc in the window = stop now** (neutral, abort).

Sequence (total ~3 min, keep battery charge similar between runs):
 1. still 3 s: motion noise floor, live fps.
 2. throttle deadzone x2: steer straight, CH2 +1 every 0.2 s, stopped (neutral) the moment the camera sees
    motion: the first moving value. The car moves only a few cm. The ramp ends at the configured deadzone
    + 12 even if no motion is seen (onset None), so a missed detection never becomes a long acceleration.
 3. straight run: throttle T_mid for 1.5 s, then neutral: drift (-> steer trim), stop time after neutral
    (-> coast-down), and the distance you measure (-> absolute speed scale).
 4. speed curve: circles at steer +48 for 3 throttles (6 s each). Steering is wheel-angle (S13a), so at a
    fixed steer the radius is fixed and yaw rate is proportional to speed.
 5. steering sweep at T_mid: +-32, +-64, +-96, +-127 (5 s each): yaw rate per side -> saturation and
    left/right asymmetry -> per-side steering maxima that give the same max yaw rate both ways.
Analysis: yaw from the car camera (app/training/yaw.py). With --dist-m: v(T) in m/s, turning radius
R = v / yaw rate per steer value, R_min left / right vs. the tightest bend (--track-r-min, sim 0.8 m).
Output: <out>_sysid.json and a ready `mapping:` block for app/real/config/real_car.yaml plus car.yaml hints.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from app.training import yaw as Y

SAY_PS = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.Rate = -3; $s.Volume = 100; "
          "while (($l = [Console]::In.ReadLine()) -ne $null) { $s.SpeakAsyncCancelAll(); [void]$s.SpeakAsync($l) }; "
          "while ($s.State -eq 'Speaking') { Start-Sleep -Milliseconds 100 }")
STEER_SPEED = 48                       # fixed steer for the speed curve
SWEEP = (32, 64, 96, 127)
DPP_FALLBACK = 0.92                    # deg/px at 160 px width (S13a floor run), when no lap is clean
ONSET_RUN = 3                          # consecutive moving frames (~120 ms) = motion onset; a keyframe spike is 1
GLASS_TO_RX_S = 0.16                   # camera -> frame arrival (S13 live: 157 ms p50)


def onset_limit(noise_median: float) -> float:
    """Frame-difference level that counts as moving: 3x the still median (home floor: still ~0.09-0.12,
    crawl 0.25-0.6). 2x also fired on motor vibration (onsets 5-11 vs. 8-14 at 3x, which matches the
    operator's timing); floored so a perfectly static synthetic stream still needs real change."""
    return max(3.0 * noise_median, noise_median + 0.1)


def ramp_onsets(G: list[np.ndarray], T: np.ndarray, steps: list[dict], noise_median: float) -> list[int | None]:
    """Offline: the throttle at which each recorded deadzone ramp started moving (same rule as live)."""
    lim, out = onset_limit(noise_median), []
    for k in (1, 2):
        rs = [s for s in steps if s["label"].startswith(f"ramp{k}_")]
        if not rs:
            continue
        ix = np.where((T >= rs[0]["t"]) & (T < rs[-1]["t"] + rs[-1]["dur"]))[0]
        run, hit = 0, None
        for i in ix[1:]:
            run = run + 1 if Y.motion_score(G[i - 1], G[i]) > lim else 0
            if run >= ONSET_RUN:
                t_move = T[i - ONSET_RUN + 1] - GLASS_TO_RX_S        # first moving frame, at the camera
                hit = max([s["thr"] for s in rs if s["t"] <= t_move] or [0])
                break
        out.append(hit)
    return out


class Abort(Exception):
    pass


class UI:
    """Voice (separate PowerShell process, never blocks) + a big label window; Space/Esc aborts."""

    def __init__(self, enabled: bool = True):
        import cv2
        self.cv2, self.enabled = cv2, enabled
        self.voice = None
        if enabled and sys.platform == "win32":
            try:
                self.voice = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", SAY_PS],
                                              stdin=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
            except OSError:
                self.voice = None
        if enabled:
            cv2.namedWindow("sysid", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("sysid", 1400, 420)

    def show(self, title: str, sub: str = "", speech: str | None = None) -> None:
        print(f"=== {title} === {sub}", flush=True)
        if not self.enabled:
            return
        cv2 = self.cv2
        img = np.zeros((420, 1400, 3), np.uint8)
        for text, y, sc, th, col in ((title, 180, 3.0, 7, (255, 255, 255)), (sub, 300, 1.3, 3, (0, 220, 255)),
                                     ("SPACE / ESC = STOP", 390, 0.9, 2, (80, 80, 255))):
            if text:
                (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, th)
                cv2.putText(img, text, ((1400 - w) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)
        cv2.imshow("sysid", img)
        cv2.waitKey(1)
        if speech and self.voice and self.voice.poll() is None:
            try:
                self.voice.stdin.write(speech + "\n")
                self.voice.stdin.flush()
            except OSError:
                pass

    def poll_abort(self) -> bool:
        return self.enabled and (self.cv2.waitKey(1) & 0xFF) in (27, 32)

    def close(self) -> None:
        if self.voice:
            try:
                self.voice.stdin.close()
                self.voice.wait(timeout=8)
            except Exception:  # noqa: BLE001
                self.voice.kill()
        if self.enabled:
            self.cv2.destroyAllWindows()


class Runner:
    def __init__(self, car, ui: UI, pause: float = 0.0):
        self.car, self.ui = car, ui
        self.pause = pause                       # extra standing time before every stage (operator pace)
        self.cmd = (0, 0)
        self.G: list[np.ndarray] = []
        self.T: list[float] = []
        self.log: list[dict] = []
        self.t0 = time.perf_counter()
        self.noise = None

    def _set(self, steer: int, thr: int) -> None:
        self.cmd = (steer, max(0, thr))
        self.car.set_raw(*self.cmd)

    def pump(self, dur: float, on_frame=None) -> bool:
        """Collect frames for `dur` s, re-sending the command every 50 ms (the RealCar dead man needs it).
        `on_frame(score)` -> True ends the pump early. Returns True if ended early."""
        end = time.perf_counter() + dur
        next_cmd = next_ui = 0.0
        while time.perf_counter() < end:
            now = time.perf_counter()
            if now >= next_cmd:
                self.car.set_raw(*self.cmd)
                next_cmd = now + 0.05
            if now >= next_ui:
                if self.ui.poll_abort():
                    self._set(0, 0)
                    raise Abort()
                next_ui = now + 0.1
            if not self.car.wait_frame(0.05):
                continue
            f = self.car.get_frame()
            if f is None:
                continue
            g = Y.gray_small(f[0])
            score = Y.motion_score(self.G[-1], g) if self.G else 0.0
            self.G.append(g)
            self.T.append(f[1] - self.t0)
            if on_frame is not None and on_frame(score):
                return True
        return False

    def step(self, label: str, steer: int, thr: int, dur: float, on_frame=None) -> bool:
        self._set(steer, thr)
        self.log.append({"label": label, "t": round(time.perf_counter() - self.t0, 3), "steer": steer, "thr": thr, "dur": dur})
        return self.pump(dur, on_frame)

    def announce(self, title: str, sub: str, speech: str, lead: float = 2.5) -> None:
        self.ui.show(title, sub, speech)
        self.step("announce", 0, 0, lead + self.pause)

    def ramp(self, label: str, thr_max: int) -> int | None:
        """CH2 +1 every 0.2 s; neutral as soon as `ONSET_RUN` consecutive frames move. Returns the onset value."""
        hits = [0]
        lim = onset_limit(self.noise)

        def onset(score):
            hits[0] = hits[0] + 1 if score > lim else 0
            return hits[0] >= ONSET_RUN
        for v in range(0, thr_max + 1):
            if self.step(f"{label}_{v}", 0, v, 0.2, onset):
                self.step("rest", 0, 0, 1.5)
                return v
        self.step("rest", 0, 0, 1.5)
        return None


def run(car_ip: str, out: Path, *, voice: bool = True, cfg=None, pause: float = 0.0) -> dict:
    """Drive the sequence and save <out> (steps + meta) and <out>.npz (160x90 gray frames + times).
    `cfg`: a RealCarConfig override (tests / dry runs against the FakeCar)."""
    from app.real.config import RealCarConfig
    from app.real.real_car import RealCar

    cfg = cfg or RealCarConfig.from_yaml(car_ip=car_ip)
    m = cfg.mapping
    t_lo = m.throttle_deadzone + max(2, round(0.25 * (m.throttle_max - m.throttle_deadzone)))
    t_mid = m.throttle_deadzone + round(0.6 * (m.throttle_max - m.throttle_deadzone))
    t_hi = m.throttle_max
    ui = UI(voice)
    car = RealCar(cfg)
    r = Runner(car, ui, pause)
    meta = {"car_ip": car_ip, "mapping_used": m.__dict__, "t_lo": t_lo, "t_mid": t_mid, "t_hi": t_hi,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "aborted": False}
    try:
        ui.show("Starting", "waiting for video", "System I D starting. Waiting for video.")
        end = time.perf_counter() + 10
        got_video = False
        while time.perf_counter() < end:
            if car.wait_frame(0.2):
                got_video = True
                break
            car.set_raw(0, 0)
        if not got_video:      # S13r: a run without video drove every stage blind and saved nothing
            raise RuntimeError("no video from the car within 10 s: aborting sysid (car stays neutral)")
        r.announce("Still 3 seconds", "do not touch the car", "Car stays still for three seconds.", 1.0)
        r.step("still", 0, 0, 3.0)
        n = len(r.G)
        sc = [Y.motion_score(a, b) for a, b in zip(r.G[max(0, n - 70):-1], r.G[max(1, n - 69):])]
        # still-camera noise = the median frame difference: the stream has a single-frame spike about once a
        # second (~8x the median, keyframes), and a p99 noise put the onset limit above a slow crawl (home run
        # 2: the car rolled 3-5 s from ~+7 before a p99 limit fired at +26)
        r.noise = float(np.median(sc)) if sc else 0.1
        meta["noise"] = round(float(np.percentile(sc, 99)) if sc else 1.0, 3)        # analysis: stop detection
        meta["noise_median"] = round(r.noise, 3)
        dz = []
        for k in (1, 2):
            r.announce(f"Deadzone {k}", "throttle creeps up until the car moves", f"Deadzone test {k}. Throttle slowly up.")
            dz.append(r.ramp(f"ramp{k}", min(t_hi, m.throttle_deadzone + 12)))   # capped: a missed onset never runs away
        meta["deadzone_onsets"] = dz
        r.announce("Straight run", f"throttle +{t_mid}, 1.5 s - mark where it stops",
                   "Straight run. Watch where it stops, then measure the distance.", 3.5)
        r.step("straight", 0, t_mid, 1.5)
        r.step("straight_stop", 0, 0, 2.0)
        for k, thr in enumerate((t_lo, t_mid, t_hi), 1):
            r.announce(f"Speed {k} of 3", f"circles: steer +{STEER_SPEED}, throttle +{thr}", f"Right circles. Speed {k}.")
            r.step(f"speed_s{STEER_SPEED}_t{thr}", STEER_SPEED, thr, 6.0)
        for side, sign in (("right", 1), ("left", -1)):
            for c in SWEEP:
                r.announce(f"Steer {side} {c}", f"steer {sign * c:+d}, throttle +{t_mid}", f"Steering {side}. {c}.", 2.0)
                r.step(f"sweep_s{sign * c}_t{t_mid}", sign * c, t_mid, 5.0)
        r.step("end", 0, 0, 1.0)
        ui.show("Done", "measure the straight-run distance", "Done. Measure the straight run distance.")
    except Abort:
        meta["aborted"] = True
        ui.show("STOPPED", "aborted by key", "Stopped.")
    finally:
        try:
            car.set_raw(0, 0)
        finally:
            stats = car.stats()
            car.stop()
            ui.close()
    meta["stats"] = stats
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), G=np.stack(r.G).astype(np.uint8) if r.G else np.zeros((0, Y.H, Y.W), np.uint8),
                        T=np.asarray(r.T))
    run_d = {"meta": meta, "steps": r.log}
    out.write_text(json.dumps(run_d, indent=1), encoding="utf-8")
    return run_d


# ---------------- analysis ----------------
def _interp_cmd(cmds: list[int], w: list[float], target: float) -> float:
    """Smallest command whose |yaw| reaches `target` on a monotone-ish curve (linear between points)."""
    pc, pw = 0.0, 0.0
    for c, v in zip(cmds, w):
        if v >= target:
            return pc + (c - pc) * (target - pw) / max(1e-6, v - pw)
        pc, pw = c, v
    return float(cmds[-1])


def suggest_steering(yaw_r: dict[int, float], yaw_l: dict[int, float], sat_frac: float = 0.92) -> dict:
    """Per-side maxima from |yaw rate| at |command| (same throttle): the saturation command per side, then
    the command on each side that gives the smaller of the two saturated yaw rates (equal max turn both ways)."""
    cr, wr = sorted(yaw_r), [abs(yaw_r[c]) for c in sorted(yaw_r)]
    cl, wl = sorted(yaw_l), [abs(yaw_l[c]) for c in sorted(yaw_l)]
    sat_r = next(c for c, w in zip(cr, wr) if w >= sat_frac * max(wr))
    sat_l = next(c for c, w in zip(cl, wl) if w >= sat_frac * max(wl))
    target = min(abs(yaw_r[sat_r]), abs(yaw_l[sat_l]))
    right_max = round(min(sat_r, _interp_cmd(cr, wr, target)))
    left_max = round(min(sat_l, _interp_cmd(cl, wl, target)))
    return {"sat_right": sat_r, "sat_left": sat_l, "max_yaw_dps": round(target, 1),
            "steer_right_max": max(1, right_max), "steer_left_max": max(1, left_max),
            "asymmetry_left_over_right": round(wl[0] / wr[0], 2) if wr[0] > 0 else None}


def stalled_steps(sweep: dict[int, float], frac: float = 0.5) -> list[int]:
    """Steer commands whose |yaw| fell below `frac` of the best smaller command on the same side: the car
    (nearly) stopped there (binding at full lock, wheel scrub, a snag), so v is not the straight-run speed."""
    out = []
    for sign in (1, -1):
        best = 0.0
        for c in sorted(abs(k) for k in sweep if k * sign > 0):
            w = abs(sweep[sign * c])
            if best > 0 and w < frac * best:
                out.append(sign * c)
            best = max(best, w)
    return out


def analyze(run_json: Path, dist_m: float | None = None, wheelbase_m: float | None = None,
            track_r_min: float = 0.8) -> dict:
    d = json.loads(Path(run_json).read_text(encoding="utf-8"))
    meta, steps = d["meta"], d["steps"]
    z = np.load(Path(run_json).with_suffix(".npz"))
    G = [g.astype(np.float32) for g in z["G"]]
    T = z["T"]
    vx = Y.shift_rates(G, T) if len(G) > 1 else np.zeros(0)

    def sel(t0, t1):
        return np.where((T >= t0) & (T < t1))[0]
    seg = {}
    for s in steps:
        if s["label"].startswith(("speed_", "sweep_")):
            ix = sel(s["t"] + 1.5, s["t"] + s["dur"])
            p = Y.lap_period(G, T, ix)
            seg[s["label"]] = {"steer": s["steer"], "thr": s["thr"], "vx": float(np.median(vx[ix])) if len(ix) else 0.0,
                               "period": p}
    cal = [360.0 / v["period"][0] / abs(v["vx"]) for v in seg.values() if v["period"] and abs(v["vx"]) > 5]
    dpp = float(np.median(cal)) if cal else DPP_FALLBACK
    for v in seg.values():   # S13r run 2: a false 0.3 s lap at -32 (1190 deg/s vs. ~79 from the flow) made the
        if v["period"] and abs(v["vx"]) > 5:                  # rest of that side look "stalled": drop a lap that
            r = (360.0 / v["period"][0]) / (abs(v["vx"]) * dpp)  # disagrees with the flow by more than 2x
            if not 0.5 <= r <= 2.0:
                v["period"] = None
    for v in seg.values():
        v["yaw_dps"] = round(-v["vx"] * dpp, 1)             # + = turning right
        if v["period"]:
            v["yaw_dps"] = round(math.copysign(360.0 / v["period"][0], v["yaw_dps"] or 1.0), 1)
    res: dict = {"run": str(run_json), "deg_per_px": round(dpp, 3), "deg_per_px_from_laps": len(cal),
                 "aborted": meta.get("aborted"), "segments": {k: {kk: vv for kk, vv in v.items() if kk != "period"}
                                                              | {"period_s": round(v["period"][0], 2) if v["period"] else None}
                                                              for k, v in seg.items()}}
    # deadzone from the recorded frames (median still noise; corrects runs whose live onset used a p99 noise)
    still = next((s for s in steps if s["label"] == "still"), None)
    nm = meta.get("noise_median")
    if nm is None and still:
        ix = sel(still["t"], still["t"] + still["dur"])
        nm = float(np.median([Y.motion_score(G[i - 1], G[i]) for i in ix[1:]])) if len(ix) > 2 else None
    res["deadzone_onsets_live"] = meta.get("deadzone_onsets")
    on_off = ramp_onsets(G, T, steps, nm) if nm is not None else []
    res["deadzone_onsets_frames"] = on_off
    on = [x for x in on_off if x is not None] or [x for x in meta.get("deadzone_onsets", []) if x is not None]
    res["throttle_deadzone"] = int(round(float(np.median(on)))) if on else None
    # straight run: drift and stop time
    st = next((s for s in steps if s["label"] == "straight"), None)
    sp = next((s for s in steps if s["label"] == "straight_stop"), None)
    t_mid = meta["t_mid"]
    if st and sp:
        ix = sel(st["t"] + 0.5, st["t"] + st["dur"])
        drift = float(-np.median(vx[ix]) * dpp) if len(ix) else 0.0
        res["straight_drift_dps"] = round(drift, 1)
        ixs = sel(sp["t"], sp["t"] + sp["dur"])
        noise = meta.get("noise", 1.0)
        stop_t = None
        for k in range(1, len(ixs) - 3):
            if all(Y.motion_score(G[ixs[j - 1]], G[ixs[j]]) < 2.0 * noise for j in range(k, k + 3)):
                stop_t = float(T[ixs[k]] - sp["t"])
                break
        res["stop_time_s"] = round(stop_t, 2) if stop_t is not None else None
    sweep = {v["steer"]: v["yaw_dps"] for k, v in seg.items() if k.startswith("sweep_")}
    res["stalled_steer"] = stalled_steps(sweep)          # home run 1: right 96 / 127 at +28 -> ~10 deg/s
    yaw_r = {c: sweep[c] for c in SWEEP if c in sweep}
    yaw_l = {c: sweep[-c] for c in SWEEP if -c in sweep}
    if len(yaw_r) == len(SWEEP) and len(yaw_l) == len(SWEEP):
        res["steering"] = suggest_steering(yaw_r, yaw_l)
        if "straight_drift_dps" in res:
            slope = (abs(yaw_r[SWEEP[0]]) + abs(yaw_l[SWEEP[0]])) / (2 * SWEEP[0])   # deg/s per CH1 unit near centre
            res["steer_trim_suggest"] = int(meta["mapping_used"]["steer_trim"] - round(res["straight_drift_dps"] / slope)) if slope > 0 else None
    spd = sorted((v["thr"], v["yaw_dps"]) for k, v in seg.items() if k.startswith("speed_"))
    res["speed_yaw"] = spd
    m = meta["mapping_used"]
    dz = res["throttle_deadzone"] if res["throttle_deadzone"] is not None else m["throttle_deadzone"]
    mapping = {"steer_trim": res.get("steer_trim_suggest", m["steer_trim"]),
               "steer_right_max": res.get("steering", {}).get("steer_right_max", m["steer_right_max"]),
               "steer_left_max": res.get("steering", {}).get("steer_left_max", m["steer_left_max"]),
               "throttle_deadzone": int(dz), "throttle_max": m["throttle_max"]}
    if "steering" in res:   # S13s: the side whose max is below its saturation can extend to it (wheel > knee)
        st_ = res["steering"]
        for side in ("right", "left"):
            sat = int(st_[f"sat_{side}"])
            mapping[f"steer_{side}_sat"] = sat if sat > mapping[f"steer_{side}_max"] else 0
    res["mapping"] = mapping
    if dist_m and st:
        v_mid = dist_m / st["dur"]                                     # average over the run (includes spin-up)
        w48 = dict(spd).get(t_mid)
        res["v_mid_mps"] = round(v_mid, 2)
        if w48:
            r48 = v_mid / math.radians(abs(w48))
            res["speed_curve_ch2"] = [[thr, round(math.radians(abs(w)) * r48, 2)] for thr, w in spd]
            span = max(1, m["throttle_max"] - dz)
            res["speed_curve_pct"] = [[0, 0.0]] + [[round(100 * (thr - dz) / span), v] for thr, v in res["speed_curve_ch2"]]
        # R = v / omega assumes the straight-run speed; a stalled step breaks that, so it gets no radius
        radius = {c: round(v_mid / math.radians(abs(w)), 2) for c, w in sweep.items()
                  if abs(w) > 1 and c not in res["stalled_steer"]}
        res["radius_m"] = radius
        rr = [radius[c] for c in radius if c > 0]
        rl = [radius[c] for c in radius if c < 0]
        res["r_min_right_m"], res["r_min_left_m"] = (min(rr) if rr else None), (min(rl) if rl else None)
        res["track_r_min_m"] = track_r_min
        res["tightest_bend_ok"] = bool(rr and rl and max(min(rr), min(rl)) < track_r_min)
        if res.get("stop_time_s"):
            res["a_coast_mps2"] = round(v_mid / res["stop_time_s"], 1)
        if wheelbase_m:
            r_used = max(r for r in (res["r_min_right_m"], res["r_min_left_m"]) if r)
            res["max_steer_deg"] = round(math.degrees(math.atan(wheelbase_m / r_used)), 1)
    out = Path(run_json).with_name(Path(run_json).stem + "_sysid.json")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def mapping_yaml(res: dict) -> str:
    m = res["mapping"]
    return "mapping:\n" + "".join(f"  {k}: {v}\n" for k, v in m.items())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("car_ip", nargs="?", help="car IP (car_hop passes the gateway)")
    ap.add_argument("out", nargs="?", type=Path, help="run JSON (frames go to the .npz next to it)")
    ap.add_argument("--analyze", type=Path, help="analyse an earlier run instead of driving")
    ap.add_argument("--dist-m", type=float, help="measured straight-run distance (m): absolute speed scale")
    ap.add_argument("--wheelbase-m", type=float, help="measured wheelbase (m): max steer angle from R_min")
    ap.add_argument("--track-r-min", type=float, default=0.8, help="tightest bend radius of the race track (m)")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--pause", type=float, default=0.0, help="extra seconds standing still before every stage")
    a = ap.parse_args()
    if a.analyze:
        path = a.analyze
    else:
        if not (a.car_ip and a.out):
            ap.error("car_ip and out are required unless --analyze")
        run(a.car_ip, a.out, voice=not a.no_voice, pause=a.pause)
        path = a.out
    res = analyze(path, a.dist_m, a.wheelbase_m, a.track_r_min)
    print(json.dumps({k: v for k, v in res.items() if k != "segments"}, indent=1))
    print("\n# paste into app/real/config/real_car.yaml\n" + mapping_yaml(res))


if __name__ == "__main__":
    main()
