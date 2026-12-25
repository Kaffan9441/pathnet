"""How far predictions are from the path actually driven, in metres."""

import numpy as np

from pathnet.labels import HORIZON_S, N_POINTS

HORIZONS = (1.0, 2.0, 3.0)  # seconds
MOVING = 2.0  # m/s; below this the car is standing still and any "don't move" answer is right
SPEED_BINS = {"stopped (<7 km/h)": (0, MOVING), "slow (7-50)": (MOVING, 13.9), "medium (50-90)": (13.9, 25.0),
              "fast (>90 km/h)": (25.0, np.inf)}
CURVE_BINS = {"straight (radius >2 km)": (0, 1 / 2000), "gentle (500 m-2 km)": (1 / 2000, 1 / 500),
              "sharp (<500 m)": (1 / 500, np.inf)}


def along_and_sideways(paths: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split each point's error (N x 30) into along the road and across it, both >= 0.

    "Along the road" is the direction the car was really moving at that point. Getting the
    speed wrong shows up along the road; getting the steering wrong shows up sideways.
    """
    start = np.zeros_like(truth[:, :1])
    step = np.diff(np.concatenate([start, truth], axis=1), axis=1)
    length = np.linalg.norm(step, axis=-1, keepdims=True)
    # Standing still has no direction of motion; use the camera's forward axis.
    tangent = np.where(length > 0.05, step / np.maximum(length, 1e-9), np.array([1.0, 0.0]))
    difference = paths - truth
    along = (difference * tangent).sum(axis=-1)
    across = difference[..., 1] * tangent[..., 0] - difference[..., 0] * tangent[..., 1]
    return np.abs(along), np.abs(across)


def path_errors(paths: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Errors of N paths (N x 30 x 2) against the truth, one value per example."""
    distance = np.linalg.norm(paths - truth, axis=-1)
    along, sideways = along_and_sideways(paths, truth)
    out = {"ade": distance.mean(axis=1), "along": along.mean(axis=1), "sideways": sideways.mean(axis=1)}
    for h in HORIZONS:
        out[f"at_{h:.0f}s"] = distance[:, round(h / HORIZON_S * N_POINTS) - 1]
    return out | {"along_3s": along[:, -1], "sideways_3s": sideways[:, -1]}


def by_distance(paths: np.ndarray, truth: np.ndarray, ranges=((10, 20), (30, 50))) -> dict[str, dict]:
    """Average error of the points that lie 10-20 m and 30-50 m ahead, in the camera's axes.

    Same idea as the ranges in the OP-Deepdive paper (arXiv 2206.08176), but points here are
    0.1 s apart and stop at 3 s, so the numbers are not directly comparable.
    """
    difference, ahead = np.abs(paths - truth), truth[..., 0]
    out = {}
    for lo, hi in ranges:
        m = (ahead >= lo) & (ahead < hi)
        if m.any():
            d = difference[m]
            out[f"{lo}-{hi} m"] = {
                "points": int(m.sum()), "total": round(float(np.linalg.norm(d, axis=-1).mean()), 3),
                "forward": round(float(d[:, 0].mean()), 3), "sideways": round(float(d[:, 1].mean()), 3)}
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


def safest_choice(paths: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Index of the path with the smallest error we should expect, given the scores.

    The most confident path is not always the best bet. With scores of 22/20/20/20/18% spread
    from slow to fast, picking the "winner" can land on an extreme; a middle path is close to
    all of them. This weighs each path's distance to every other path by that path's score.
    """
    apart = np.linalg.norm(paths[:, :, None] - paths[:, None], axis=-1).mean(axis=-1)  # N x K x K
    return np.einsum("nij,nj->ni", apart, scores).argmin(axis=1)


def pick(paths: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Reduce K paths to one, three ways.

    most_confident: the path with the highest score.
    safest: the path with the lowest expected error under the scores (see safest_choice).
    Neither looks at the answer, so both are fair to compare with a baseline.
    best_of_k: the closest path, chosen by looking at the answer. It shows whether a good
    option was on the list, and must not be compared with a baseline that has one guess.
    """
    rows = np.arange(len(paths))
    error = np.linalg.norm(paths - truth[:, None], axis=-1).mean(axis=-1)
    return {"most_confident": paths[rows, scores.argmax(axis=1)],
            "safest": paths[rows, safest_choice(paths, scores)], "best_of_k": paths[rows, error.argmin(axis=1)]}


def slices(truth, speed, drives, on_known_road=None) -> dict[str, np.ndarray]:
    """Named subsets of the examples. Everything except "stopped" is about moving frames only."""
    moving, bend = speed >= MOVING, curvature(truth)
    out = {"all moving": moving}
    out |= {f"speed: {n}": (speed >= lo) & (speed < hi) for n, (lo, hi) in SPEED_BINS.items()}
    out |= {f"curve: {n}": moving & (bend >= lo) & (bend < hi) for n, (lo, hi) in CURVE_BINS.items()}
    if on_known_road is not None:
        out |= {"road: also in training": moving & on_known_road, "road: new": moving & ~on_known_road}
    return out | {f"drive: {d}": moving & (drives == d) for d in np.unique(drives)}


def new_road_score(along: float, sideways: float) -> float:
    """The one number that decides between runs: see docs/experiments.md. Takes averages, in metres."""
    return float(np.sqrt(along * sideways))


def summarize(predictions: dict[str, np.ndarray], truth, masks) -> dict:
    """{method: {slice: {"n": ..., "ade": ..., "at_1s": ...}}}, averages over examples."""
    out = {}
    for method, paths in predictions.items():
        errors = path_errors(paths, truth)
        out[method] = {}
        for name, m in masks.items():
            if m.any():
                row = {k: float(v[m].mean()) for k, v in errors.items()}
                row = {"score": new_road_score(row["along"], row["sideways"])} | row
                out[method][name] = {"n": int(m.sum())} | {k: round(v, 3) for k, v in row.items()}
    return out


def table(summary: dict, slice_name: str = "all moving") -> str:
    # score = square root of along x sideways, the number that decides between runs (docs/experiments.md).
    columns = ["score", "ade", "along", "sideways", "at_1s", "at_2s", "at_3s"]
    # ade = average over the 3 s path; along/sideways split it by direction; all in metres.
    lines = [f"| {slice_name} | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {method} | " + " | ".join(f"{rows[slice_name][c]:.2f}" for c in columns) + " |"
              for method, rows in summary.items() if slice_name in rows]
    return "\n".join(lines)
