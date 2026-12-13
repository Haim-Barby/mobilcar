import numpy as np

from mobilcar.lap_map import LapMap, Observation, rotation


def circle_observations(learner, covered=1.0):
    radius = 0.15
    learner.distance = 2 * np.pi * radius

    def point(angle):
        return np.column_stack([radius * np.sin(angle), radius * (1 - np.cos(angle))])

    for distance in np.arange(0, learner.distance * covered, 0.008):
        yaw = distance / radius
        xy = point([yaw])[0]
        line = point(yaw + np.linspace(0.06, 0.30, 18) / radius)
        learner.observations.append(Observation(distance, np.r_[xy, yaw], (line - xy) @ rotation(yaw), 0))
    learner.pose[2] = 2 * np.pi


def test_verified_return_assembles_ordered_centre_and_emits_turn_hint():
    learner = LapMap(None, 0)
    circle_observations(learner)
    learner._finish(12, np.zeros(3))
    assert learner.closed_at == 12
    line = learner.centerline
    assert np.max(np.abs(np.linalg.norm(line - [0, 0.15], axis=1) - 0.15)) < 0.008
    assert learner.bend_ahead()[0] == 1
    learner.pose[2] = np.pi
    assert learner.bend_ahead() is None


def test_return_with_a_long_unobserved_segment_does_not_publish_map():
    learner = LapMap(None, 0)
    circle_observations(learner, covered=0.60)
    learner._finish(12, np.zeros(3))
    assert learner.centerline is None


def test_visual_relocalization_keeps_the_samples_and_updates_pose(monkeypatch):
    learner = LapMap(None, 0, ground_view=lambda frame: None)
    circle_observations(learner)
    learner.pose[:] = [0.12, 0.08, 2.0]
    ref_pose = learner.pose.copy()
    xy = np.array([[0.1, -0.06], [0.19, 0.05], [0.30, -0.08],
                   [0.28, 0.04], [0.15, -0.02], [0.34, 0.06]])
    descriptors = np.eye(len(xy), dtype=np.float32)
    offset = np.array([-0.02, -0.03])
    angle = -0.6
    learner._recent_views.append((ref_pose, (xy @ rotation(angle).T + offset, descriptors, xy)))
    monkeypatch.setattr(learner, "_recovery_features", lambda frame: (xy, descriptors, xy))
    sample_count = len(learner.observations)
    distance = learner.distance

    assert learner.relocalize(None, 8.0)
    np.testing.assert_allclose(learner.pose[:2], ref_pose[:2] + rotation(ref_pose[2]) @ offset, atol=1e-7)
    assert abs(learner.pose[2] - (ref_pose[2] + angle)) < 1e-7
    assert len(learner.observations) == sample_count
    assert learner.distance == distance
