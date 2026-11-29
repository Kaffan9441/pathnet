"""Tests for turning recorded poses into future-path labels (synthetic data only).

Earth frame in these tests: North, East, Down (NED). With the identity
orientation the car faces north, so device x (forward) = north, y (right) = east.
"""

import numpy as np
import pytest

from pathnet.labels import future_path, quat_to_rotation, segment_labels, valid_frames

FPS = 20
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])  # [w, x, y, z], scalar first (comma convention)
STRAIGHT_AHEAD = np.stack([np.arange(1.0, 31.0), np.zeros(30), np.zeros(30)], axis=1)


def yaw_quat(yaw: float) -> np.ndarray:
    """Quaternion for turning `yaw` radians about the down axis (positive = turn right)."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def straight_drive(direction, speed=10.0, n=200, start=(0.0, 0.0, 0.0)):
    """Positions for a car moving at constant speed along `direction`."""
    t = np.arange(n) / FPS
    return np.asarray(start) + np.outer(t * speed, direction)


# --- quaternion -> rotation -------------------------------------------------

def test_identity_quaternion_gives_identity_matrix():
    np.testing.assert_allclose(quat_to_rotation(IDENTITY), np.eye(3), atol=1e-12)


def test_yaw_90_maps_forward_to_east():
    # Device to Earth: the car's forward axis (1,0,0) points east (0,1,0).
    R = quat_to_rotation(yaw_quat(np.pi / 2))
    np.testing.assert_allclose(R @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)


def test_rotation_is_orthonormal():
    q = np.array([0.40461213, -0.41971191, 0.7618702, 0.28228486])  # a real comma2k19 value
    R = quat_to_rotation(q)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)


# --- future_path ------------------------------------------------------------

def test_straight_drive_facing_north():
    positions = straight_drive([1.0, 0.0, 0.0])  # 10 m/s north
    orientations = np.tile(IDENTITY, (len(positions), 1))
    path = future_path(positions, orientations, i=10)
    assert path.shape == (30, 3)
    np.testing.assert_allclose(path, STRAIGHT_AHEAD, atol=1e-9)


def test_straight_drive_facing_east_is_still_straight_ahead():
    positions = straight_drive([0.0, 1.0, 0.0])  # 10 m/s east
    orientations = np.tile(yaw_quat(np.pi / 2), (len(positions), 1))
    path = future_path(positions, orientations, i=10)
    np.testing.assert_allclose(path, STRAIGHT_AHEAD, atol=1e-9)


def test_earth_scale_positions_keep_precision():
    # Real positions are ~6,400 km from the Earth's centre; labels must stay exact.
    positions = straight_drive([1.0, 0.0, 0.0], start=(-2.7e6, -4.3e6, 3.9e6))
    orientations = np.tile(IDENTITY, (len(positions), 1))
    np.testing.assert_allclose(future_path(positions, orientations, i=0), STRAIGHT_AHEAD, atol=1e-6)


def test_worked_example_facing_north():
    # Facing north, a point 5 m north and 2 m east is 5 m ahead and 2 m right.
    positions = np.zeros((80, 3))
    positions[2] = [5.0, 2.0, 0.0]  # frame i+2 = 0.1 s ahead of frame 0
    orientations = np.tile(IDENTITY, (80, 1))
    path = future_path(positions, orientations, i=0)
    np.testing.assert_allclose(path[0], [5.0, 2.0, 0.0], atol=1e-12)


def test_worked_example_facing_east():
    # Same spot on Earth, car facing east: 2 m ahead, 5 m to the LEFT.
    positions = np.zeros((80, 3))
    positions[2] = [5.0, 2.0, 0.0]
    orientations = np.tile(yaw_quat(np.pi / 2), (80, 1))
    path = future_path(positions, orientations, i=0)
    np.testing.assert_allclose(path[0], [2.0, -5.0, 0.0], atol=1e-12)


def test_gentle_right_circle_curves_right():
    # Radius 200 m at 10 m/s, starting north and turning right (towards east).
    R, speed = 200.0, 10.0
    t = np.arange(400) / FPS
    heading = speed * t / R
    positions = np.stack([R * np.sin(heading), R * (1 - np.cos(heading)), np.zeros_like(t)], axis=1)
    orientations = np.array([yaw_quat(h) for h in heading])

    path = future_path(positions, orientations, i=100)  # mid-turn: answer must not depend on i

    angle = speed * np.arange(1, 31) * 0.1 / R  # arc angle travelled to each label point
    expected = np.stack([R * np.sin(angle), R * (1 - np.cos(angle)), np.zeros(30)], axis=1)
    np.testing.assert_allclose(path, expected, atol=1e-6)
    assert np.all(path[:, 1] > 0)  # always to the right
    assert np.all(np.diff(path[:, 1]) > 0)  # bending further right with distance


def test_future_path_rejects_frame_without_full_future():
    positions = straight_drive([1.0, 0.0, 0.0], n=100)
    orientations = np.tile(IDENTITY, (100, 1))
    with pytest.raises(IndexError):
        future_path(positions, orientations, i=50)  # needs frame 110


# --- valid_frames and segment_labels -----------------------------------------

def test_valid_frames_drops_last_60():
    idx = valid_frames(1200)
    assert len(idx) == 1140
    assert idx[0] == 0 and idx[-1] == 1139


def _save_raw(path, array):
    # comma2k19 files are .npy data saved without the extension
    with open(path, "wb") as f:
        np.save(f, array)


def test_segment_labels_on_synthetic_segment(tmp_path):
    n = 1200
    pose = tmp_path / "global_pose"
    pose.mkdir()
    _save_raw(pose / "frame_times", np.arange(n) / FPS)
    _save_raw(pose / "frame_positions", straight_drive([0.0, 1.0, 0.0], n=n))
    _save_raw(pose / "frame_orientations", np.tile(yaw_quat(np.pi / 2), (n, 1)))

    frames, paths = segment_labels(tmp_path)

    assert paths.shape == (1140, 30, 3)
    np.testing.assert_array_equal(frames, np.arange(1140))
    np.testing.assert_allclose(paths[500], STRAIGHT_AHEAD, atol=1e-6)
    saved = np.load(tmp_path / "labels.npz")
    np.testing.assert_array_equal(saved["paths"], paths)
