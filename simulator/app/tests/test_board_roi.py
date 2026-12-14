"""S13d: the ROI crop proposed in S13b (roi_top 0.50 H, roi_bottom 1.0, no hood in view) is
not wired in, because the detector never reads outside it. These tests keep that true: a
change to scan_top / scan_bottom / band that reads above the ROI or the horizon fails here
instead of silently using sky, furniture or the car's own body."""
from app.vision.lane_detector import DetectorConfig, LaneDetector

ROI_TOP, ROI_BOTTOM = 0.50, 1.0     # S13b, findings §10
HORIZON = 0.533                     # S13b live horizon, fraction of H
PITCH_PX = 8                        # warped board: ~1.6 deg of tilt at fx 286 (proc px)


def test_detector_reads_only_inside_the_s13b_roi():
    det = LaneDetector(DetectorConfig.from_yaml())
    h = det.cfg.proc_h
    assert det.band_idx.min() >= ROI_TOP * h
    assert det.band_idx.max() < ROI_BOTTOM * h


def test_farthest_scan_row_stays_below_the_horizon_with_pitch_bounce():
    det = LaneDetector(DetectorConfig.from_yaml())
    assert det.rows.min() > HORIZON * det.cfg.proc_h + PITCH_PX
