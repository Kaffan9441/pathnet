"""Which frames can be used as examples, and what the car was doing at each one."""

from pathlib import Path

import numpy as np

from pathnet.labels import FPS, HORIZON_S, quat_to_rotation, segment_labels

HISTORY = (16, 12, 8, 4, 0)  # frames before "now" that the model sees, oldest first (0.2 s apart)
FUTURE = int(HORIZON_S * FPS)
MAX_PAIR_GAP = 2  # frames; the most a model may look back from each of the five to compare close frames
PAST = max(HISTORY) + MAX_PAIR_GAP  # every model needs this much past, so all are scored on the same examples
MOTION_WINDOW = 4  # frames; speed and turn rate come from the last 0.2 s, never from the future
MAX_SPEED = 60.0  # m/s; a path or history faster than this is a broken recording, not driving
MAX_TIME_ERROR = 0.03  # s; a window whose clock is off by more has dropped frames


def find_segments(root: Path) -> list[Path]:
    """All segment folders under one chunk folder, or under a folder of chunks."""
    root = Path(root).expanduser()
    found = {p.parent for pattern in ("*/*/global_pose", "*/*/*/global_pose") for p in root.glob(pattern)}
    return sorted(found, key=lambda p: (p.parent.name, int(p.name)))


def usable_frames(times: np.ndarray, past: int = PAST) -> np.ndarray:
    """Frames with a complete, gap-free 0.9 s of past and 3 s of future.

    Some segments have dropped frames. There, "60 frames later" is more than 3 s later and
    the label is wrong, so every window that contains a gap is left out.
    """
    times = np.asarray(times)
    now = np.arange(past, len(times) - FUTURE)
    past_ok = np.abs(times[now] - times[now - past] - past / FPS) < MAX_TIME_ERROR
    future_ok = np.abs(times[now + FUTURE] - times[now] - FUTURE / FPS) < MAX_TIME_ERROR
    return now[past_ok & future_ok]


def motion(positions, orientations, now) -> tuple[np.ndarray, np.ndarray]:
    """Speed (m/s) and turn rate (rad/s, + = right) at each frame, from the last 0.2 s."""
    dt = MOTION_WINDOW / FPS
    speed = np.linalg.norm(positions[now] - positions[now - MOTION_WINDOW], axis=1) / dt
    r_now, r_before = quat_to_rotation(orientations[now]), quat_to_rotation(orientations[now - MOTION_WINDOW])
    turn = np.einsum("nji,njk->nik", r_before, r_now)  # rotation since then, in the device frame
    return speed, np.arctan2(turn[:, 1, 0], turn[:, 0, 0]) / dt


def is_plausible(paths: np.ndarray, history: np.ndarray) -> np.ndarray:
    """False where a path (N x 30 x 2) or motion history (N x 4 x 2) is not finite or impossibly fast."""
    steps = np.diff(np.concatenate([np.zeros_like(paths[:, :1]), paths], axis=1), axis=1)
    fastest = np.linalg.norm(steps, axis=-1).max(axis=1) / (HORIZON_S / paths.shape[1])
    with np.errstate(invalid="ignore"):  # comparisons with NaN are False, which is what we want
        return np.isfinite(paths).all(axis=(1, 2)) & np.isfinite(history).all(axis=(1, 2)) & (
            fastest <= MAX_SPEED) & (history[..., 0].max(axis=1) <= MAX_SPEED)


def segment_samples(segment_dir: Path, past: int = PAST) -> dict[str, np.ndarray]:
    """Frame numbers, true paths (forward, right), speed, turn rate and position of usable frames."""
    segment_dir = Path(segment_dir)
    pose = segment_dir / "global_pose"
    positions, orientations, times = (
        np.load(pose / name) for name in ("frame_positions", "frame_orientations", "frame_times"))
    saved = segment_dir / "labels.npz"
    if saved.exists():
        with np.load(saved) as f:
            frames, paths = f["frames"], f["paths"]
    else:
        frames, paths = segment_labels(segment_dir)
    now = usable_frames(times, past)
    if len(now) and not np.array_equal(frames[now], now):
        raise ValueError(f"{saved} does not match the poses; delete it and rerun")
    path = paths[now, :, :2]
    # Speed and turn rate at 0.6, 0.4, 0.2 and 0 s ago: N x 4 x 2.
    history = np.stack([np.stack(motion(positions, orientations, now - back), axis=1) for back in HISTORY[1:]], axis=1)
    keep = is_plausible(path, history)
    now, path, history = now[keep], path[keep], history[keep]
    return {
        "frame": now.astype(np.int32),
        "path": path.astype(np.float32),
        "speed": history[:, -1, 0].astype(np.float32),
        "yaw_rate": history[:, -1, 1].astype(np.float32),
        "history": history.astype(np.float32),
        "position": positions[now],
        "near": paths[now, 4].astype(np.float32),  # 0.5 s ahead in 3D, for the camera mounting angles
    }
