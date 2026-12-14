"""Ground-truth regression for the road-centre detector (TC-001 candidate).

Needs data/frames/labels.json (committed) and the frame PNGs (gitignored,
regenerate with `python -m app.vision.inspect_video`); skips without them.
Thresholds (S4 card): median centre error <= 5% and p95 <= 12% of lane width,
median detector time <= 15 ms per frame. Calibration and hold-out are reported
separately; the hold-out has the same bar. Stage 3b (S7): the same labels and
bars through the BEV path too (raw points -> CameraModel -> ground-plane fit).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from app.tools.eval_detector import FRAMES, LABELS, evaluate

MEDIAN_MAX, P95_MAX, MS_MAX = 0.05, 0.12, 15.0


def _have_data() -> bool:
    if not LABELS.exists():
        return False
    names = json.loads(LABELS.read_text(encoding="utf-8"))["frames"]
    return bool(names) and all((FRAMES / n).exists() for n in names)


pytestmark = pytest.mark.skipif(not _have_data(), reason="labels.json or frame PNGs missing")


@pytest.fixture(scope="module", params=["image", "bev"])
def report(request):
    return evaluate(Path(LABELS), space=request.param)


SPLITS = ["calibration", "holdout", None]


@pytest.mark.parametrize("split", SPLITS)
def test_centre_error_median(report, split):
    s = report.stats(split)
    assert s["n"] >= 10, f"too few labelled rows for {split or 'all'}"
    assert s["median"] <= MEDIAN_MAX


@pytest.mark.parametrize("split", SPLITS)
def test_centre_error_p95(report, split):
    s = report.stats(split)
    print(f"\n{split or 'all'}: n={s['n']} median={s['median']:.3f} p95={s['p95']:.3f}")
    assert s["p95"] <= P95_MAX


def test_time_per_frame(report):
    assert np.median(report.ms) <= MS_MAX
