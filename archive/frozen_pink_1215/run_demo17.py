"""Demo 17 command line = run.py + the demo 17 mirror guard (src/mobilcar/demo17.py).

Same arguments as run.py. The guard's settings are read from the "_demo17" section of --config
(config/real_car_v12_mirror.json); run.py itself and every other demo are unchanged.

  .venv/bin/python run_demo17.py --rtsp --drive --record --config config/real_car_v12_mirror.json
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import run  # noqa: E402
from mobilcar import demo17  # noqa: E402


def _config_arg(argv: list[str]) -> str | None:
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    return None


if __name__ == "__main__":
    path = _config_arg(sys.argv[1:])
    mg = demo17.load_demo17(path) if path else None
    if mg is None:
        sys.exit("run_demo17.py: --config must name a file with a \"_demo17\" section (config/real_car_v12_mirror.json)")
    demo17.install(mg)
    print(f"Demo 17: mirror guard on (pre_ef {mg.pre_ef}, jump {mg.jump}, max {mg.max_s} s).")
    run.main()
