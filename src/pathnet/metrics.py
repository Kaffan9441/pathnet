"""How far predictions are from the path actually driven, in metres."""

import numpy as np

from pathnet.labels import HORIZON_S, N_POINTS

HORIZONS = (1.0, 2.0, 3.0)  # seconds
MOVING = 2.0  # m/s; below this the car is standing still and any "don't move" answer is right
SPEED_BINS = {"stopped (<7 km/h)": (0, MOVING), "slow (7-50)": (MOVING, 13.9), "medium (50-90)": (13.9, 25.0),
              "fast (>90 km/h)": (25.0, np.inf)}
CURVE_BINS = {"straight (radius >2 km)": (0, 1 / 2000), "gentle (500 m-2 km)": (1 / 2000, 1 / 500),
              "sharp (<500 m)": (1 / 500, np.inf)}


def path_errors(paths: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Errors of N paths (N x 30 x 2) against the truth, one row per example."""
    difference = paths - truth
    distance = np.linalg.norm(difference, axis=-1)
    out = {"ade": distance.mean(axis=1)}
    for h in HORIZONS:
        i = round(h / HORIZON_S * N_POINTS) - 1
        out[f"at_{h:.0f}s"] = distance[:, i]
    out["forward_3s"] = np.abs(difference[:, -1, 0])
    out["sideways_3s"] = np.abs(difference[:, -1, 1])
    return out


def curvature(truth: np.ndarray) -> np.ndarray:
    """How sharply the true path bends (1 / radius in metres): total turn divided by length."""
    steps = np.diff(truth, axis=1)
    length = np.linalg.norm(steps, axis=-1).sum(axis=1)
    start, end = truth[:, 5] - truth[:, 0], truth[:, -1] - truth[:, -6]  # 0.5 s each, to smooth noise
    turn = np.arctan2(end[:, 1], end[:, 0]) - np.arctan2(start[:, 1], start[:, 0])
    turn = np.abs((turn + np.pi) % (2 * np.pi) - np.pi)
    # The two half-second pieces are centred 2.4 of the path's 2.9 s apart.
    return turn / np.maximum(length * 24 / 29, 1.0)


def pick(paths: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Reduce K paths to one, two ways.

    most_confident: the path the model would choose. This is the honest number.
    best_of_k: the closest path, chosen by looking at the answer. It shows whether a good
    option was on the list, and must not be compared with a baseline that has one guess.
    """
    rows = np.arange(len(paths))
    error = np.linalg.norm(paths - truth[:, None], axis=-1).mean(axis=-1)
    return {"most_confident": paths[rows, scores.argmax(axis=1)], "best_of_k": paths[rows, error.argmin(axis=1)]}


def slices(truth, speed, drives, on_known_road=None) -> dict[str, np.ndarray]:
    """Named subsets of the examples. Everything except "stopped" is about moving frames only."""
    moving, bend = speed >= MOVING, curvature(truth)
    out = {"all moving": moving}
    out |= {f"speed: {n}": (speed >= lo) & (speed < hi) for n, (lo, hi) in SPEED_BINS.items()}
    out |= {f"curve: {n}": moving & (bend >= lo) & (bend < hi) for n, (lo, hi) in CURVE_BINS.items()}
    if on_known_road is not None:
        out |= {"road: also in training": moving & on_known_road, "road: new": moving & ~on_known_road}
    return out | {f"drive: {d}": moving & (drives == d) for d in np.unique(drives)}


def summarize(predictions: dict[str, np.ndarray], truth, masks) -> dict:
    """{method: {slice: {"n": ..., "ade": ..., "at_1s": ...}}}, averages over examples."""
    out = {}
    for method, paths in predictions.items():
        errors = path_errors(paths, truth)
        out[method] = {
            name: {"n": int(m.sum())} | {k: round(float(v[m].mean()), 3) for k, v in errors.items()}
            for name, m in masks.items() if m.any()
        }
    return out


def table(summary: dict, slice_name: str = "all moving") -> str:
    columns = ["ade", "at_1s", "at_2s", "at_3s", "forward_3s", "sideways_3s"]
    lines = [f"| {slice_name} | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {method} | " + " | ".join(f"{rows[slice_name][c]:.2f}" for c in columns) + " |"
              for method, rows in summary.items() if slice_name in rows]
    return "\n".join(lines)
