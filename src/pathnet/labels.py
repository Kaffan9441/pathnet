"""Self-supervised labels: the path the car actually drove next, from recorded poses.

comma2k19 records, for every video frame, the camera's pose in ECEF (an
Earth-centred, Earth-fixed grid in metres) plus a quaternion that rotates
device-frame vectors (x forward, y right, z down) into ECEF. A label is the
next 3 s of positions expressed in the device frame of the current frame.
"""

from pathlib import Path

import numpy as np

FPS = 20
HORIZON_S = 3.0
N_POINTS = 30


def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Hamilton quaternion(s) [w, x, y, z] -> rotation matrix (device -> Earth).

    Accepts shape (4,) or (N, 4); returns (3, 3) or (N, 3, 3).
    Same formula as comma2k19's utils/orientation.py quat2rot.
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack([
        np.stack([w*w + x*x - y*y - z*z, 2 * (x*y - w*z),         2 * (w*y + x*z)], axis=-1),
        np.stack([2 * (x*y + w*z),         w*w - x*x + y*y - z*z, 2 * (y*z - w*x)], axis=-1),
        np.stack([2 * (x*z - w*y),         2 * (w*x + y*z),         w*w - x*x - y*y + z*z], axis=-1),
    ], axis=-2)
    return R


def _frame_step(horizon_s: float, n_points: int, fps: int) -> int:
    step = horizon_s * fps / n_points
    if not np.isclose(step, round(step)):
        raise ValueError(f"label spacing {step} frames is not a whole number of frames")
    return int(round(step))


def valid_frames(n_frames: int, horizon_s: float = HORIZON_S, fps: int = FPS) -> np.ndarray:
    """Frame indices that have a complete future of `horizon_s` seconds."""
    return np.arange(max(n_frames - int(round(horizon_s * fps)), 0))


def _to_device(positions, orientations, frames, future_idx):
    """Shift future positions so the car is at the origin, then rotate into its frame."""
    offsets = positions[future_idx] - positions[frames][:, None, :]  # (F, n, 3) in Earth frame
    R = quat_to_rotation(orientations[frames])  # (F, 3, 3) device -> Earth
    # Earth -> device is the inverse rotation, R transposed: out[f,k] = R[f].T @ offsets[f,k]
    return np.einsum("fji,fkj->fki", R, offsets)


def future_path(positions, orientations, i, horizon_s=HORIZON_S, n_points=N_POINTS, fps=FPS):
    """The car's next `horizon_s` seconds as n_points x 3 points in frame i's device frame."""
    positions = np.asarray(positions, dtype=np.float64)
    orientations = np.asarray(orientations, dtype=np.float64)
    step = _frame_step(horizon_s, n_points, fps)
    future_idx = i + step * np.arange(1, n_points + 1)
    if i < 0 or future_idx[-1] >= len(positions):
        raise IndexError(f"frame {i} has no complete {horizon_s} s future")
    return _to_device(positions, orientations, np.array([i]), future_idx[None, :])[0]


def segment_labels(segment_dir, horizon_s=HORIZON_S, n_points=N_POINTS, fps=FPS):
    """Labels for every valid frame of a segment; also saved to segment_dir/labels.npz.

    Returns (frames, paths): frame indices (F,) and paths (F, n_points, 3).
    """
    segment_dir = Path(segment_dir)
    positions = np.load(segment_dir / "global_pose" / "frame_positions")
    orientations = np.load(segment_dir / "global_pose" / "frame_orientations")

    frames = valid_frames(len(positions), horizon_s, fps)
    step = _frame_step(horizon_s, n_points, fps)
    future_idx = frames[:, None] + step * np.arange(1, n_points + 1)[None, :]
    paths = _to_device(positions, orientations, frames, future_idx)

    np.savez(segment_dir / "labels.npz", frames=frames, paths=paths)
    return frames, paths
