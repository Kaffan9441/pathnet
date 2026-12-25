import numpy as np
import pytest

from pathnet.baseline import TIMES, baselines, constant_motion, mounting_angles


def test_straight_path_with_a_level_camera():
    path = constant_motion(10.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(path, np.stack([10 * TIMES, 0 * TIMES], axis=1), atol=1e-12)


def test_path_follows_travel_direction_not_camera_axis():
    path = constant_motion(30.0, 0.0, 0.6, 3.6)
    assert path[-1, 1] == pytest.approx(90 * np.cos(np.radians(3.6)) * np.sin(np.radians(0.6)))
    assert 0.9 < path[-1, 1] < 1.0  # to the right


def test_constant_turn_stays_on_a_circle():
    speed, rate = 10.0, 0.05  # radius 200 m, turning right
    path = constant_motion(speed, rate, 0.0, 0.0)
    np.testing.assert_allclose(path[:, 0], 200 * np.sin(rate * TIMES), atol=1e-9)
    np.testing.assert_allclose(path[:, 1], 200 * (1 - np.cos(rate * TIMES)), atol=1e-9)


def test_baselines_shapes_and_the_one_without_speed_ignores_speed():
    out = baselines(np.array([0.0, 30.0]), np.array([0.0, 0.1]), 0.0, 0.0, typical_speed=22.0)
    assert all(p.shape == (2, 30, 2) for p in out.values())
    np.testing.assert_allclose(out["straight_typical_speed"][0], out["straight_typical_speed"][1])
    np.testing.assert_allclose(out["straight_known_speed"][0], 0.0)


def test_mounting_angles_ignore_turns_and_standing_still():
    yaw, pitch = np.radians(0.6), np.radians(3.6)
    ahead = 10 * np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    near = np.array([ahead, ahead, [10.0, 5.0, 0.0], [0.0, 0.0, 0.0]])
    angles = mounting_angles(near, np.array([20.0, 20.0, 20.0, 0.0]), np.array([0.1, 0.2, 9.0, 0.0]))
    np.testing.assert_allclose(angles, [0.6, 3.6], atol=1e-3)
