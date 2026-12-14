"""Race referee: progress, laps, exits and CTE for one simulated run (bypass and full render).

Rules (card S6):
- exit = both front wheels or both rear wheels past an edge line (|offset| > lane width,
  same side; the local width where it varies along the track, S14e). The car is put back on
  the centre line at that point, stopped, and the run goes on, so `exits` counts every exit.
- lap = the car's track position passes the start again (the unwrapped position grows by
  one track length). Driving backwards unwinds it.
- `distance_to_first_exit` = odometer at the first exit, or the whole distance if none
  (censored).
Checked once per camera frame (the car moves < 0.4 m between frames).

Restart mode (S14r, `restart_on_wheel`, off by default): one wheel past the OUTER edge line is a fall, and
the car restarts from the start point, as when the real car is lifted back. Outer = the outside of the
tightest bend within `BEND_LOOK` of the car, so corner entry and exit count with the corner (either side
on a straight, R >= `R_STRAIGHT`). The inside line is not a shoulder (the real
car clips it and drives on, S14r phone path); there only the whole car off the road (all four wheels) falls. `exits` counts the
falls, `falls` says when and where (track arc length, named spot, side), and `laps` then counts only laps
driven without a fall (a fall throws the current lap away). `shoulder_m` lets the outer wheel go that far
past the line first: 0 = the strict score (on the road or not); 0.025 = the strip of board outside the
line, which the real car used on every pass of the corner after the S (S14r phone path).

Per-segment stats (S14w): every frame is classed by the centre-line radius at the car: straight
(R >= `R_STRAIGHT`), tight (R < the car's R_min) or normal (between); per class the mean / max
|CTE| and the smallest wheel-to-edge margin (min over the four wheels of local width - |offset|, m;
negative = that wheel is past the edge line).
"""
from __future__ import annotations

import numpy as np

from app.sim import track_gen
from app.sim.track_gen import Track
from app.sim.vehicle import Vehicle

R_STRAIGHT = 0.5    # m: centre-line radius at or above which a frame counts as straight (S14w)
SEGS = ("straight", "normal", "tight")
BEND_LOOK = 0.15    # m each way: restart mode takes "outside" from the tightest bend this close (S14r)


def wheels_out(track: Track, veh: Vehicle, hint: int) -> bool:
    lats, W = track.lateral_many(veh.wheels(), hint, with_width=True)   # local lane width (S14e)

    def pair(a, b):
        return (lats[a] > W[a] and lats[b] > W[b]) or (lats[a] < -W[a] and lats[b] < -W[b])

    return pair(0, 1) or pair(2, 3)


class Referee:
    def __init__(self, track: Track, veh: Vehicle, restart_on_wheel: bool = False, shoulder_m: float = 0.0):
        self.track, self.veh = track, veh
        self.shoulder_m = shoulder_m
        self.restart_on_wheel = restart_on_wheel
        self.falls: list[dict] = []
        car = veh.p
        self.mid = car.wheelbase_m / 2
        # a wheel can only be past an edge line if the body centre is within this of it
        self.reach = float(np.hypot(self.mid, car.track_m / 2)) + 0.01
        self.hint, self.s_prev, _ = track.project(veh.point(self.mid))
        self.s_unwrapped, self.odo = 0.0, 0.0
        self.laps, self.lap_times, self.t_lap = 0, [], 0.0
        self.exits, self.first_exit_t, self.first_exit_d = 0, None, None
        self.ctes: list[float] = []
        self.cte = 0.0
        self.k_tight = 1.0 / car.r_min_m
        self.seg_cte: dict[str, list[float]] = {k: [] for k in SEGS}
        self.seg_margin: dict[str, float] = {k: float("inf") for k in SEGS}

    def update(self, moved: float) -> bool:
        """Call after the car moved `moved` metres since the last call. Returns True when the
        car left the road (it has then been put back on the centre line; restart mode: at the start)."""
        tr, veh = self.track, self.veh
        self.odo += moved
        self.hint, s_now, cte = tr.project(veh.point(self.mid), self.hint, window=int(moved / track_gen.DS) + 8)
        ds = (s_now - self.s_prev + tr.length / 2) % tr.length - tr.length / 2
        self.s_unwrapped += ds
        self.s_prev = s_now
        self.cte = cte
        self.ctes.append(abs(cte))
        ka = abs(float(tr.kappa[self.hint]))
        seg = "straight" if ka * R_STRAIGHT <= 1.0 else ("tight" if ka > self.k_tight else "normal")
        self.seg_cte[seg].append(abs(cte))
        lats, W = tr.lateral_many(veh.wheels(), self.hint, with_width=True)
        self.seg_margin[seg] = min(self.seg_margin[seg], float(np.min(W - np.abs(lats))))
        if self.s_unwrapped >= (self.laps + 1) * tr.length:
            self.laps += 1
            self.lap_times.append(round(veh.t - self.t_lap, 3))
            self.t_lap = veh.t
        if self.restart_on_wheel:
            n = int(BEND_LOOK / track_gen.DS)
            near = tr.kappa[(self.hint + np.arange(-n, n + 1)) % tr.n]
            k = float(near[np.argmax(np.abs(near))])   # + = left bend, whose outside is the right (lat > 0)
            side = np.sign(k) if abs(k) * R_STRAIGHT > 1.0 else 0.0
            over = (np.abs(lats) if side == 0.0 else side * lats) - W - self.shoulder_m
            out = bool(over.max() > 0) or bool(np.all(np.abs(lats) > W + self.shoulder_m))
        else:
            out = abs(cte) > tr.w_s[self.hint] - self.reach and wheels_out(tr, veh, self.hint)
        if out:
            self.exits += 1
            if self.first_exit_t is None:
                self.first_exit_t, self.first_exit_d = round(veh.t, 3), self.odo
            if self.restart_on_wheel:
                self.falls.append(dict(t=round(veh.t, 2), s=round(float(s_now), 2),
                                       spot=track_gen.spot_name(tr.id, s_now),
                                       side="right" if float(np.mean(lats)) > 0 else "left"))
                self.s_unwrapped, self.t_lap = self.laps * tr.length, veh.t
                veh.reset(*tr.pose_at(0.0))
                self.hint, self.s_prev, _ = tr.project(veh.point(self.mid))
                return True
            xr, yr, pr = tr.pose_at(s_now - self.mid)
            veh.reset(xr, yr, pr)
            self.hint, self.s_prev, _ = tr.project(veh.point(self.mid))
            return True
        return False

    @property
    def distance_to_first_exit(self) -> float:
        return self.first_exit_d if self.first_exit_d is not None else self.odo

    def scores(self) -> dict:
        c = self.ctes
        seg = {k: {"frames": len(v), "mean_abs_cte": round(float(np.mean(v)), 4) if v else None,
                   "max_abs_cte": round(float(np.max(v)), 4) if v else None,
                   "min_margin_m": round(self.seg_margin[k], 4) if v else None}
               for k, v in self.seg_cte.items()}
        extra = {"falls": list(self.falls)} if self.restart_on_wheel else {}
        return dict(**extra, segments=seg, distance_to_first_exit_m=round(self.distance_to_first_exit, 3),
                    distance_total_m=round(self.odo, 3), laps=self.laps, exits=self.exits,
                    first_exit_t=self.first_exit_t,
                    max_abs_cte=round(float(np.max(c)), 4) if c else 0.0,
                    mean_abs_cte=round(float(np.mean(c)), 4) if c else 0.0,
                    lap_times=list(self.lap_times))
