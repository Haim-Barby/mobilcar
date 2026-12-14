import math

import numpy as np
import pytest

from mobilcar.room_map import RoomMap, RoomMapDrive, TravelEstimate, board_scale


def test_command_calibration_and_jump_rejection():
    est = TravelEstimate()
    for _ in range(12):
        est.update(.04, .006, .009, True)
    assert est.gain == pytest.approx(1.5)
    assert est.update(.04, .006, None, True) == pytest.approx(.009)
    assert est.update(.04, .006, .048, True) == pytest.approx(.009)
    assert est.rejected == 1 and est.predicted_frames == 2
    est.reset()
    assert est.gain == 1 and est.rejected == 1


def test_board_scale_is_optional_bounded_and_ignores_wrong_aspect_ratio():
    cloud = np.mgrid[0:.60:100j, 0:.85:100j].reshape(2, -1).T
    assert board_scale(cloud, None) == (1, None)
    scale, dims = board_scale(cloud, [100, 70])
    assert 1 < scale < 1.18
    np.testing.assert_allclose(dims, [60, 85], atol=1)
    assert board_scale(cloud, [60, 120])[0] == 1
    assert board_scale(cloud, [30, 40])[0] == 1
    assert board_scale(cloud[:45], [70, 100])[0] == 1


def test_blind_bend_has_a_path_but_no_lane_evidence_and_freeze_breaks_it():
    m = RoomMap(None, 200)
    drive = RoomMapDrive(m, None)
    drive.close()
    frame = np.zeros((360, 640, 3), np.uint8)
    for i in range(20):
        m.observe(frame, .04 * i, None, command_motion=[.007, 0, math.pi / 40])
    assert len(m.trail) == 20
    assert not m.observations and m.centerline is None
    assert m.pose[0] > .07 and m.pose[1] > .07
    drive._publish()
    assert drive.draw_overlay(frame).any()
    assert drive.map_image().any()
    prev = m.pose.copy()
    m.observe(frame, .76, None, command_motion=[.015, 0, 0])
    m.observe(frame, 1.8, None, command_motion=[.2, 0, .5])
    np.testing.assert_allclose(m.pose, prev)
    assert len(m.trail) == 1 and m.freezes == 1


def test_dense_trajectory_bridges_unseen_arc_without_counting_it_as_paint():
    from mobilcar.lap_map import Observation
    m = RoomMap(None, 200)
    n = 150
    radius = n * m.STEP / (2 * math.pi)
    a = np.arange(n + 1) * 2 * math.pi / n
    poses = np.c_[radius * np.sin(a), radius * (1 - np.cos(a)), a]
    m.distance = n * m.STEP
    m.pose = poses[-1].copy()
    m._lap_trail = [(i * m.STEP, p, None) for i, p in enumerate(poses)]
    for i in range(n):
        if 40 <= i <= 61:
            continue
        da = a[4:11]
        line = np.c_[radius * np.sin(da), radius * (1 - np.cos(da))]
        m.observations.append(Observation(i * m.STEP, poses[i], line, 0))
    m._finish(20, m.pose.copy())
    assert m.centerline is not None and m.inferred[55]
    assert .74 < m.measured_coverage < .98
    np.testing.assert_allclose(m.lap_path, poses[:-1, :2], atol=1e-6)
    np.testing.assert_allclose(m.centerline[55], poses[55, :2], atol=.004)


def test_unreliable_forward_does_not_corrupt_command_gain():
    est = TravelEstimate()
    for _ in range(12):
        est.update(.04, .010, .010, True, reliable=True)
    assert est.gain == pytest.approx(1.0)
    # Off-lines / low-texture frames should not drag command_gain downward.
    for _ in range(20):
        est.update(.04, .010, .003, True, reliable=False)
    assert est.gain == pytest.approx(1.0)


def test_off_lines_classifier_catches_real_exits_and_ignores_single_frame_blips():
    m = RoomMap(None, 200)
    # Clean on-board tracking
    assert m._classify_off_lines(0.85, 0.72, True, np.zeros((2, 2)), ("TRACKING", 0.3, 0.9), 0.04, 0.01) == (False, "")
    # Single-frame mild e_near blip (>1.15, <1.35) does not alarm
    assert m._classify_off_lines(0.85, 0.72, True, np.zeros((2, 2)), ("TRACKING", 1.20, 0.9), 0.04, 0.01) == (False, "")
    # Second consecutive frame >1.15 confirms outside_lane
    assert m._classify_off_lines(0.85, 0.72, True, np.zeros((2, 2)), ("TRACKING", 1.22, 0.9), 0.04, 0.01) == (True, "outside_lane")
    # Board edge & off-edge blind
    assert m._classify_off_lines(0.28, 0.20, True, None, ("HOLD", 0.0, 0.0), 0.04, 0.01) == (True, "board_edge")
    assert m._classify_off_lines(0.50, 0.22, True, None, ("HOLD", 0.0, 0.0), 0.04, 0.01) == (True, "off_edge_blind")
    # Stationary blind stop never triggers distance-based blind_hold
    m2 = RoomMap(None, 200)
    for _ in range(40):
        assert m2._classify_off_lines(0.80, 0.70, True, None, ("HOLD", 0.0, 0.0), 0.04, 0.0) == (False, "")
    # Sustained moving blind hold past BLIND_HOLD_DIST_M triggers blind_hold
    triggered = False
    for _ in range(25):
        flag, reason = m2._classify_off_lines(0.80, 0.70, True, None, ("HOLD", 0.0, 0.0), 0.04, 0.02)
        if flag and reason == "blind_hold":
            triggered = True
            break
    assert triggered


def test_off_lines_lap_still_closes_reports_events_and_renders_red():
    from mobilcar.lap_map import Observation
    m = RoomMap(None, 200)
    drive = RoomMapDrive(m, None)
    drive.close()
    n = 150
    radius = n * m.STEP / (2 * math.pi)
    a = np.arange(n + 1) * 2 * math.pi / n
    poses = np.c_[radius * np.sin(a), radius * (1 - np.cos(a)), a]
    # Push the car outward on a gentle arc (samples 45..55) while blind & off-lines
    bumped = poses.copy()
    for i in range(45, 56):
        w = math.sin(math.pi * (i - 44) / 12.0)
        normal = np.array([math.sin(a[i]), -math.cos(a[i])])
        bumped[i, :2] += 0.07 * w * normal
    m.distance = n * m.STEP
    m.pose = bumped[-1].copy()
    m._lap_trail = [
        (i * m.STEP, bumped[i], None, 44 <= i <= 56)
        for i in range(len(bumped))
    ]
    m.off_track_events = [{"start_s": 4.0, "end_s": 5.0, "duration_s": 1.0, "reasons": ["board_edge"]}]
    m.lap_off_lines_s = 1.0
    m.lap_clean = False
    for i in range(n):
        if 44 <= i <= 56:
            continue
        da = a[4:11]
        line = np.c_[radius * np.sin(da), radius * (1 - np.cos(da))]
        m.observations.append(Observation(i * m.STEP, poses[i], line, 0))
    m._finish(20.0, m.pose.copy())
    assert m.centerline is not None
    assert m.lap_off_lines is not None and bool(m.lap_off_lines[45:56].any())
    # Gentle off-line bulge should be bridged closer to the true circle than the outward detour
    assert float(np.linalg.norm(m.centerline[50] - poses[50, :2])) < 0.035
    rep = drive.report()
    assert rep["lap_clean"] is False
    assert rep["lap_off_lines_s"] == 1.0
    assert len(rep["off_track_events"]) == 1
    img = drive.map_image()
    # Red off-lines color (65, 70, 255) in BGR -> strong R > 200 and R - B > 120
    red_pixels = int(((img[:, :, 2] > 200) & (img[:, :, 0] < 100)).sum())
    assert red_pixels > 40


def test_room_map_local_course_tolerates_uturn_angle_and_recovers_globally():
    m = RoomMap(None, 200)
    n = 150
    radius = n * m.STEP / (2 * math.pi)
    a = np.arange(n) * 2 * math.pi / n
    m.centerline = np.c_[radius * np.sin(a), radius * (1 - np.cos(a))]
    m._index = 0
    m._progress = 0.0
    # Slight drift (8 cm) + tight U-turn heading offset (50 deg) stays localized
    m.pose = np.array([m.centerline[20, 0] + 0.08, m.centerline[20, 1], a[20] + math.radians(50)])
    # Even with stale _index = 0 (far from 20), global heading-consistent fallback locks onto ~20
    ahead = m.local_course(update=True)
    assert ahead is not None
    assert abs(m._index - 20) <= 4
    # Opposite-direction heading (170 deg off) is still rejected (never matches opposite hairpin leg)
    m.pose = np.array([m.centerline[20, 0], m.centerline[20, 1], a[20] + math.radians(170)])
    assert m.local_course(update=False) is None


def test_track_update_damps_lateral_drift_only_when_clean_on_track():
    m = RoomMap(None, 200)
    n = 150
    radius = n * m.STEP / (2 * math.pi)
    a = np.arange(n) * 2 * math.pi / n
    m.centerline = np.c_[radius * np.sin(a), radius * (1 - np.cos(a))]
    m._index = 0
    m._progress = 0.0
    frame = np.zeros((360, 640, 3), np.uint8)
    # Place car 8 cm laterally off centerline at index 0 (heading +x, lateral offset +y)
    m.pose = np.array([0.0, 0.08, 0.0])
    # Off-lines frame must NOT pull pose back onto the lane
    m._track_update(frame, 1.0, on_board=True, off_lines=True, cue=("TRACKING", 0.2, 0.9))
    assert m.pose[1] == pytest.approx(0.08)
    # Clean on-track frame gently damps lateral error without disturbing forward x
    m._track_update(frame, 1.04, on_board=True, off_lines=False, cue=("TRACKING", 0.2, 0.9))
    assert 0.06 < m.pose[1] < 0.079
    assert abs(m.pose[0]) < 1e-3


def test_summarize_off_events_filters_micro_outside_lane_wiggles():
    # 2-frame (0.04 s) outside_lane wiggle -> ignored
    entries = [
        (0.00, 0.0, np.zeros(3), None, False, ""),
        (0.04, 0.01, np.zeros(3), None, True, "outside_lane"),
        (0.08, 0.02, np.zeros(3), None, True, "outside_lane"),
        (0.12, 0.03, np.zeros(3), None, False, ""),
        (0.50, 0.10, np.zeros(3), None, False, ""),
    ]
    events, total_s = RoomMap._summarize_off_events(entries)
    assert events == [] and total_s == 0.0
    # Real board_edge exit (even 0.12 s) or sustained outside_lane (>= 0.20 s) -> kept
    entries_real = [
        (0.00, 0.0, np.zeros(3), None, False, ""),
        (0.04, 0.01, np.zeros(3), None, True, "board_edge"),
        (0.12, 0.03, np.zeros(3), None, True, "board_edge"),
        (0.50, 0.10, np.zeros(3), None, False, ""),
    ]
    events2, total_s2 = RoomMap._summarize_off_events(entries_real)
    assert len(events2) == 1 and events2[0]["reasons"] == ["board_edge"] and total_s2 > 0.0



