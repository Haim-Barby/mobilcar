"""Golden-output test for the detector speed-up (S8c): the vectorised detector must give the
same detections as the pre-S8c one on real and sim frames.

`data/detector_golden.npz` holds 24 frames (12 rendered sim frames from Gate 2b runs, 12 from
the three real videos) and the prior each one was detected with. Only the scan bands are
stored: the detector reads nothing else, so a frame that is black outside the bands gives
the same detection. The expected outputs were written by the pre-S8c detector.

Regenerate ONLY when a detector change is meant to change detections:
    python -m app.tests.test_detector_golden <frames.pkl>   (list of (proc frame, prior, t))
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from app.vision.lane_detector import LaneDetector

GOLDEN = Path(__file__).parent / "data" / "detector_golden.npz"
TOL = 1e-9


def _flat(arrs):
    arrs = [np.asarray(a, float).reshape(len(a), -1) if len(a) else np.empty((0, 0)) for a in arrs]
    lens = np.array([len(a) for a in arrs])
    cols = max((a.shape[1] for a in arrs if len(a)), default=0)
    return np.concatenate([a for a in arrs if len(a)] or [np.empty((0, cols))]), lens


def _poly(p) -> np.ndarray:
    out = np.full(3, np.nan)
    if p is not None:
        out[3 - len(p):] = p
    return out


def summarise(det) -> dict:
    """The detection fields the rest of the pipeline reads, as fixed-shape arrays."""
    s = det.state
    runs, runs_len = _flat(det.runs)
    lines, lines_len = _flat(det.line_pts)
    return {
        "runs": runs, "runs_len": runs_len, "lines": lines, "lines_len": lines_len,
        "center_pts": np.asarray(det.center_pts, float).reshape(-1, 3),
        "width_model": np.array(det.width_model, float),
        "ground_width_model": np.array(det.ground_width_model if det.ground_width_model is not None
                                       else (np.nan, np.nan), float),
        "has_state": np.array(s is not None),
        "center_poly": _poly(s.center_poly if s else None),
        "left_poly": _poly(s.left_poly if s else None),
        "right_poly": _poly(s.right_poly if s else None),
        "tier_conf": np.array([s.fallback_tier, s.confidence] if s else [np.nan, np.nan], float),
    }


def _load():
    if not GOLDEN.exists():
        pytest.skip("golden fixture missing")
    z = np.load(GOLDEN)
    return z, int(z["n"])


def _frame(det: LaneDetector, bands: np.ndarray) -> np.ndarray:
    c = det.cfg
    f = np.zeros((c.proc_h, c.proc_w, 3), np.uint8)
    f[det.band_idx.ravel()] = bands
    return f


def test_detector_matches_golden_outputs():
    z, n = _load()
    det = LaneDetector()
    bad = []
    for i in range(n):
        prior = z[f"{i}/prior"]
        d = det.detect(_frame(det, z[f"{i}/bands"]), float(z[f"{i}/t"]), None if np.isnan(prior).all() else prior)
        got = summarise(d)
        for k, v in got.items():
            ref = z[f"{i}/{k}"]
            if v.shape != ref.shape or not np.allclose(v, ref, rtol=TOL, atol=TOL, equal_nan=True):
                bad.append((i, k))
    assert not bad, f"detections changed: {bad[:10]}"


def test_golden_set_covers_real_and_sim_frames():
    z, n = _load()
    assert n >= 20
    kinds = [str(z[f"{i}/kind"]) for i in range(n)]
    assert kinds.count("sim") >= 10 and kinds.count("real") >= 10
    assert sum(bool(z[f"{i}/has_state"]) for i in range(n)) >= n - 2


def _write(frames_pkl: str, n_sim: int = 422) -> None:
    import pickle
    cap = pickle.load(open(frames_pkl, "rb"))
    det = LaneDetector()
    pick = list(np.linspace(0, n_sim - 1, 12).round().astype(int)) + \
        list(np.linspace(n_sim, len(cap) - 1, 12).round().astype(int))
    out = {"n": np.array(len(pick))}
    for j, idx in enumerate(pick):
        frame, prior, t = cap[idx]
        bands = frame[det.band_idx.ravel()]
        d = det.detect(_frame(det, bands), t, prior)
        out[f"{j}/bands"] = bands
        out[f"{j}/prior"] = np.full(3, np.nan) if prior is None else np.asarray(prior, float)
        out[f"{j}/t"] = np.array(t)
        out[f"{j}/kind"] = np.array("sim" if idx < n_sim else "real")
        for k, v in summarise(d).items():
            out[f"{j}/{k}"] = v
    GOLDEN.parent.mkdir(exist_ok=True)
    np.savez_compressed(GOLDEN, **out)
    print(f"wrote {GOLDEN} ({GOLDEN.stat().st_size / 1e3:.0f} kB, {len(pick)} frames)")


if __name__ == "__main__":
    _write(sys.argv[1])
