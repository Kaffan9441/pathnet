"""Camera geometry for the comma EON road camera.

Frames:
  device frame: x forward, y right, z down (metres, origin at the camera)
  camera frame: X right,  Y down,  Z forward (the usual pinhole convention)
"""

import numpy as np

# comma EON road camera (comma2k19)
IMAGE_W, IMAGE_H = 1164, 874
FOCAL = 910.0  # pixels
CX, CY = 582.0, 437.0  # principal point (image centre)
CAMERA_HEIGHT = 1.22  # metres above the road

MIN_DEPTH = 0.1  # points this close or behind the camera are not drawable

K = np.array([
    [FOCAL, 0.0, CX],
    [0.0, FOCAL, CY],
    [0.0, 0.0, 1.0],
])


def device_to_camera(points: np.ndarray) -> np.ndarray:
    """N x 3 device-frame points -> N x 3 camera-frame points (X = y, Y = z, Z = x)."""
    points = np.asarray(points, dtype=np.float64)
    return points[:, [1, 2, 0]]


def project(points_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection of N x 3 camera-frame points.

    Returns (uv, mask): uv is N x 2 pixel coordinates, mask is True where the
    point is in front of the camera (Z > MIN_DEPTH). Masked-out rows are NaN-free
    but meaningless; use the mask.
    """
    points_cam = np.asarray(points_cam, dtype=np.float64)
    X, Y, Z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
    mask = Z > MIN_DEPTH
    safe_z = np.where(mask, Z, 1.0)  # avoid dividing by zero or a negative depth
    u = FOCAL * X / safe_z + CX
    v = FOCAL * Y / safe_z + CY
    return np.stack([u, v], axis=1), mask


def path_on_road(xy: np.ndarray, pitch_deg: float) -> np.ndarray:
    """N x 2 predicted points (forward, right) -> N x 3 device-frame points on a flat road.

    The model predicts no height. A flat road runs parallel to the direction of travel, which
    a camera pointing `pitch_deg` down sees rising by tan(pitch) per metre.
    """
    xy = np.asarray(xy, dtype=np.float64)
    z = CAMERA_HEIGHT - np.tan(np.radians(pitch_deg)) * xy[:, 0]
    return np.column_stack([xy, z])
