"""Web app (S11): phone UI for driving, racing and recording, over one `DriveSession`.

    python -m app.web.server [--source sim|video|real] [--track video] [--video data/raw/sample_fpv.mp4]
        [--real-config app/real/config/real_car.yaml]
        [--controller pd|pp] [--config app/control/config/tuned_real_comp.yaml] [--host 0.0.0.0] [--port 8000] [--no-client-watchdog]
        [--race-client-watchdog]

The page works on a phone (touch pads) and on a laptop (cockpit layout, keyboard driving:
W/A/S/D or arrows, Space/Esc = KILL). A page that goes silent for 1 s kills manual driving;
during an autonomous race it only shows "phone link lost" (`--race-client-watchdog` kills).

Open http://<laptop-ip>:8000 on the phone (USB tethering: the laptop's address on the
tethering interface; allow the port in the Windows firewall for it), or http://localhost:8000.

Endpoints
- `GET /`                 single touch page (static/index.html)
- `GET /video.mjpg`       live overlay, MJPEG
- `WS  /ws`               client -> server: {"type": "joy", "wheel", "speed"}, {"type": "ping"},
                          any message may carry "cap" (0..100 %: the speed cap, also applied in a race),
                          {"type": "cmd", "cmd": "kill|arm|manual|idle|race|record|stop_record"};
                          server -> client: status JSON at 10 Hz
- `POST /api/<cmd>`       same commands over HTTP (kill, arm, manual, idle, race, record, stop_record)
- `GET /api/status`, `GET /api/bundles`, `GET /api/bundle/<id>` (zip download)

Laptop-local kill: in the server's console, press k, space or Enter (the phone -> laptop
link can fail; the client watchdog also kills when the phone goes silent while driving
manually). Malformed WebSocket messages are ignored; they never close the link.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse

from app.car_interface import VideoFileCar
from app.pipeline import Pipeline
from app.web.session import DriveSession, SessionConfig

STATIC = Path(__file__).parent / "static"
COMMANDS = ("kill", "arm", "manual", "idle", "race", "record", "stop_record")


def run_command(s: DriveSession, cmd: str, source: str = "web") -> dict:
    if cmd == "kill":
        return {"ok": True, "kill_ms": round(s.kill(source), 2)}
    if cmd == "arm":
        s.arm()
    elif cmd == "manual":
        return {"ok": s.manual()}
    elif cmd == "idle":
        s.idle()
    elif cmd == "race":
        return {"ok": s.start_race()}
    elif cmd == "record":
        return {"ok": True, "name": s.start_recording()}
    elif cmd == "stop_record":
        s.stop_recording()
    else:
        raise KeyError(cmd)
    return {"ok": True}


def parse_message(text: str | None) -> dict | None:
    """One WebSocket text message as a dict, or None when it is not a JSON object."""
    if not text:
        return None
    try:
        msg = json.loads(text)
    except ValueError:
        return None
    return msg if isinstance(msg, dict) else None


def create_app(session: DriveSession) -> FastAPI:
    app = FastAPI(title="Amazing Race")
    app.state.session = session

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        return session.snapshot()

    @app.post("/api/{cmd}")
    def command(cmd: str):
        if cmd not in COMMANDS:
            raise HTTPException(404, f"unknown command {cmd}")
        return run_command(session, cmd)

    @app.get("/api/bundles")
    def bundles():
        return session.bundles()

    @app.get("/api/bundle/{name}")
    def bundle(name: str):
        try:
            z = session.bundle_zip(name)
        except FileNotFoundError:
            raise HTTPException(404, "no such bundle") from None
        return FileResponse(z, media_type="application/zip", filename=z.name)

    @app.get("/video.mjpg")
    async def video():
        async def frames():
            seq = 0
            while True:
                seq, jpg = await asyncio.to_thread(session.wait_jpeg, seq, 1.0)
                if session._stop.is_set():
                    return
                if jpg is not None:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        session.heartbeat()

        async def push():
            try:
                while True:
                    await sock.send_text(json.dumps(session.snapshot(), default=float))
                    await asyncio.sleep(0.1)
            except Exception:  # noqa: BLE001  socket gone: the receive loop ends the handler
                return

        pusher = asyncio.create_task(push())
        try:
            while True:
                raw = await sock.receive()
                if raw.get("type") == "websocket.disconnect":
                    break
                msg = parse_message(raw.get("text"))
                if msg is None:
                    continue                      # malformed message: ignore it, keep the link
                kind = msg.get("type")
                if kind == "joy":
                    try:
                        session.joystick(float(msg.get("wheel", 50)), float(msg.get("speed", 0)))
                    except (TypeError, ValueError):
                        continue
                elif kind == "cmd" and msg.get("cmd") in COMMANDS:
                    session.heartbeat()
                    # off the event loop: a command can block (car lock, recorder queue) and a
                    # blocked loop would also stall the HTTP /api/kill fallback and the push
                    res = await asyncio.to_thread(run_command, session, msg["cmd"])
                    await sock.send_text(json.dumps({"reply": msg["cmd"], **res}))
                else:
                    session.heartbeat()
                if "cap" in msg:                  # the page's speed cap also caps the race (S13r)
                    try:
                        session.set_race_cap(float(msg["cap"]))
                    except (TypeError, ValueError):
                        pass
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            pusher.cancel()

    return app


def local_kill_thread(session: DriveSession) -> threading.Thread:
    """Console kill on the laptop: k / space / Enter kills, a arms again."""
    def loop():
        try:
            import msvcrt  # Windows: single key, no Enter needed
            while not session._stop.is_set():
                if msvcrt.kbhit():
                    ch = msvcrt.getwch().lower()
                    if ch in ("k", " ", "\r"):
                        print(f"[local kill] {session.kill('laptop key'):.1f} ms", flush=True)
                    elif ch == "a":
                        session.arm()
                        print("[armed]", flush=True)
                session._stop.wait(0.02)
        except ImportError:
            for line in sys.stdin:
                if line.strip().lower() == "a":
                    session.arm()
                else:
                    print(f"[local kill] {session.kill('laptop key'):.1f} ms", flush=True)

    th = threading.Thread(target=loop, name="local-kill", daemon=True)
    th.start()
    return th


def controller_cfgs(config: Path | None, controller: str) -> dict:
    """Pipeline kwargs from a tuned controller file (same loading as eval_sim / benchmark); {} = defaults.
    S13r: the web app ignored the tuned configs, so a real race ran the code-default gains."""
    if not config:
        return {}
    from app.control.pd_image import PDImageConfig
    from app.control.pure_pursuit import PurePursuitConfig
    from app.control.selector import SelectorConfig
    from app.vision.bev import SanityConfig
    from app.vision.edge_track import EdgeTrackConfig
    from app.vision.lane_detector import DetectorConfig
    out = {"edge_cfg": EdgeTrackConfig.from_yaml(config),
           "pd_cfg": PDImageConfig.from_yaml(config), "pp_cfg": PurePursuitConfig.from_yaml(config),
           "sel_cfg": SelectorConfig.from_yaml(config, controller), "sanity_cfg": SanityConfig.from_yaml(config)}
    det_over = DetectorConfig.overrides(config)     # S14v: optional `detector:` section; absent = real.yaml
    if det_over:
        out["det_cfg"] = replace(DetectorConfig.from_yaml(), **det_over)
    return out


def build_session(source: str, *, track: str = "video", video: Path | None = None, controller: str = "pd",
                  seed: int = 0, cfg: SessionConfig | None = None, real_config: Path | None = None,
                  config: Path | None = None) -> DriveSession:
    """`config`: a tuned controller file (e.g. app/control/config/tuned_real_comp.yaml); None = code defaults."""
    pipe = Pipeline(controller=controller, **controller_cfgs(config, controller))
    if source == "sim":
        from app.sim import track_gen
        from app.sim.noise_model import NoiseModel
        from app.sim.sim_car import SimCar
        from app.sim.vehicle import CarParams

        car_p = replace(CarParams.from_yaml(), latency_s=0.1)
        trk = track_gen.get_track(track, lane_w=car_p.lane_w_m)
        rng = np.random.default_rng(seed)

        def make_car():
            return SimCar(trk, car_p, rng=rng, noise_model=NoiseModel.load(), fps=25.0, proc_s="measured",
                          duration_s=24 * 3600.0, texture_seed=seed)
        car = make_car()
        s = DriveSession(car, pipe, cfg, make_car=make_car, truth=lambda: _sim_truth(s.car),
                         lap_count=lambda: s.car.ref.laps)
        return s
    if source == "video":
        path = video or Path("data/raw/sample_fpv.mp4")
        return DriveSession(VideoFileCar(path), pipe, cfg, make_car=lambda: VideoFileCar(path))
    if source == "real":
        from app.real.config import RealCarConfig
        from app.real.real_car import RealCar

        car = RealCar(RealCarConfig.from_yaml(real_config) if real_config else None)
        cfg = replace(cfg or SessionConfig(), realtime=False)   # frames arrive in real time: never pace them
        return DriveSession(car, pipe, cfg, truth=car.stats)
    raise ValueError(source)


def _sim_truth(car) -> dict:
    t = car.truth()
    return {"sim_cte_cm": round(100 * t["sim_cte_m"], 1), "sim_v_mps": round(t["sim_v_mps"], 2),
            "sim_exits": t["sim_exits"], "sim_laps": t["sim_laps"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("sim", "video", "real"), default="sim",
                    help="real = the car over its WiFi (laptop already joined the car AP)")
    ap.add_argument("--real-config", type=Path, help="real_car.yaml override (default app/real/config)")
    ap.add_argument("--track", default="video")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--controller", choices=("pd", "pp"), default="pd")
    ap.add_argument("--config", type=Path, help="tuned controller file, e.g. app/control/config/tuned_real_comp.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-client-watchdog", action="store_true",
                    help="do not kill when the phone goes silent (laptop-only use)")
    ap.add_argument("--race-client-watchdog", action="store_true",
                    help="a silent phone also kills a running race (default: manual driving only)")
    a = ap.parse_args()
    cfg = SessionConfig(require_client=not a.no_client_watchdog, race_client_kill=a.race_client_watchdog)
    session = build_session(a.source, track=a.track, video=a.video, controller=a.controller, seed=a.seed,
                            cfg=cfg, real_config=a.real_config, config=a.config).start()
    local_kill_thread(session)
    print(f"web app on http://{a.host}:{a.port}  (console: k/space/Enter = kill, a = arm)", flush=True)
    import uvicorn
    try:
        uvicorn.run(create_app(session), host=a.host, port=a.port, log_level="warning")
    finally:
        session.close()


if __name__ == "__main__":
    main()
