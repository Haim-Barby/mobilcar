import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


import pytest


@pytest.fixture(autouse=True)
def _restore_demo17_install():
    """demo17.install() patches AsgPipeline / CurveAdapter / _step_v4 for the whole process (what the drive
    scripts want). In tests that leaked into later tests (test_v42_clamp_ramp failed only in the full run),
    so every test gets the classes back as they were before it."""
    from mobilcar import asg_engine, demo17
    saved = (asg_engine.AsgPipeline.hold_flip, asg_engine.AsgPipeline.step,
             asg_engine.CurveAdapter.clamp, asg_engine._step_v4, demo17._installed)
    yield
    (asg_engine.AsgPipeline.hold_flip, asg_engine.AsgPipeline.step,
     asg_engine.CurveAdapter.clamp, asg_engine._step_v4, demo17._installed) = saved
