import numpy as np
import pytest

from pathnet.geometry import CX, CY, FOCAL, device_to_camera, project


def test_camera_constants():
    assert FOCAL == 910.0
    assert (CX, CY) == (582.0, 437.0)


@pytest.mark.parametrize("depth", [5.0, 20.0, 200.0])
def test_point_straight_ahead_projects_to_cx(depth):
    uv, mask = project(np.array([[0.0, 0.0, depth]]))
    assert mask[0]
    assert uv[0, 0] == pytest.approx(CX)


@pytest.mark.parametrize(
    "depth, expected_uv",
    [(20.0, (650.25, 492.51)), (40.0, (616.13, 464.76))],
)
def test_worked_examples(depth, expected_uv):
    # Road point 1.5 m right, 1.22 m down (camera height), `depth` m ahead.
    uv, mask = project(np.array([[1.5, 1.22, depth]]))
    assert mask[0]
    assert uv[0] == pytest.approx(expected_uv, abs=0.01)


def test_farther_point_is_closer_to_image_centre():
    uv, _ = project(np.array([[1.5, 1.22, 10.0], [1.5, 1.22, 50.0]]))
    centre = np.array([CX, CY])
    near_dist, far_dist = np.linalg.norm(uv - centre, axis=1)
    assert far_dist < near_dist


def test_device_to_camera_axes():
    cam = device_to_camera(np.array([[10.0, 2.0, 1.0]]))
    np.testing.assert_array_equal(cam, [[2.0, 1.0, 10.0]])


def test_device_to_camera_keeps_shape():
    pts = np.random.default_rng(0).normal(size=(30, 3))
    assert device_to_camera(pts).shape == (30, 3)


def test_points_behind_camera_are_masked():
    pts = np.array([
        [0.0, 1.0, 10.0],   # in front: kept
        [0.0, 1.0, 0.1],    # at the 0.1 m cutoff: dropped
        [0.0, 1.0, 0.0],    # on the camera plane: dropped
        [0.0, 1.0, -5.0],   # behind: dropped
    ])
    uv, mask = project(pts)
    np.testing.assert_array_equal(mask, [True, False, False, False])
    assert uv.shape == (4, 2)
    assert np.all(np.isfinite(uv))  # no divide-by-zero junk even where masked


def test_path_on_road_rises_with_a_camera_pitched_down():
    from pathnet.geometry import path_on_road
    level = path_on_road(np.array([[10.0, 1.0]]), pitch_deg=0.0)
    np.testing.assert_allclose(level, [[10.0, 1.0, 1.22]])
    tilted = path_on_road(np.array([[10.0, 0.0], [20.0, 0.0]]), pitch_deg=3.6)
    assert (tilted[1, 2] - tilted[0, 2]) / 10 == pytest.approx(-np.tan(np.radians(3.6)))
