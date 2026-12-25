"""Find the moments where the model is most wrong, and say in what way."""

import numpy as np

from pathnet.labels import FPS
from pathnet.metrics import CURVE_BINS, MOVING, SPEED_BINS, curvature, path_errors, pick

APART_S = 15.0  # two failures closer than this in the same drive are one failure
SEGMENT_S = 60.0
DARK = 55  # average brightness (0-255) of the cached crop below which we call it dark


def moments(error: np.ndarray, drives: np.ndarray, seconds: np.ndarray, allowed: np.ndarray, n: int,
            taken: list[int] | None = None) -> list[int]:
    """The n worst examples, at most one per 15 s of a drive. `taken` are already used."""
    chosen = list(taken or [])
    start = len(chosen)
    for i in np.argsort(-error):
        if len(chosen) - start == n:
            break
        if allowed[i] and all(drives[i] != drives[j] or abs(seconds[i] - seconds[j]) >= APART_S for j in chosen):
            chosen.append(int(i))
    return chosen[start:]


def bin_name(value: float, bins: dict) -> str:
    return next(name for name, (lo, hi) in bins.items() if lo <= value < hi)


def explain(path: np.ndarray, truth: np.ndarray) -> str:
    """The biggest part of the error at 3 s, in words. "Left" and "right" are the car's own."""
    step = truth[-1] - truth[-6]
    length = np.linalg.norm(step)
    ahead = step / length if length > 0.25 else np.array([1.0, 0.0])
    gap = path[-1] - truth[-1]
    along, across = gap @ ahead, gap @ np.array([-ahead[1], ahead[0]])
    if abs(along) >= abs(across):
        return f"{'too far ahead (expected more speed)' if along > 0 else 'too short (expected less speed)'}, {abs(along):.1f} m"
    return f"too far {'right' if across > 0 else 'left'}, {abs(across):.1f} m"


def find_failures(raw: dict[str, np.ndarray], choice: str, n_overall: int = 10, n_sideways: int = 10) -> list[dict]:
    """Half the list is the worst overall error, half the worst sideways error.

    Overall error is mostly speed. Without the second half, steering mistakes would never show.
    """
    path = pick(raw["paths"], raw["scores"], raw["truth"])[choice]
    errors, bend = path_errors(path, raw["truth"]), curvature(raw["truth"])
    folders = [str(s).split("/") for s in raw["segments"]]
    drive = np.array([f[-2] for f in folders])[raw["segment"]]
    minute = np.array([int(f[-1]) for f in folders])[raw["segment"]]
    seconds, moving = minute * SEGMENT_S + raw["frame"] / FPS, raw["speed"] >= MOVING

    overall = moments(errors["ade"], drive, seconds, moving, n_overall)
    sideways = moments(errors["sideways"], drive, seconds, moving, n_sideways, taken=overall)
    return [{
        "rank": r + 1, "worst_by": kind, "example": i, "segment": str(raw["segments"][raw["segment"][i]]),
        "frame": int(raw["frame"][i]), "ade_m": round(float(errors["ade"][i]), 2),
        "along_m": round(float(errors["along"][i]), 2), "sideways_m": round(float(errors["sideways"][i]), 2),
        "what_went_wrong": explain(path[i], raw["truth"][i]), "kmh": round(float(raw["speed"][i]) * 3.6),
        "speed_group": bin_name(raw["speed"][i], SPEED_BINS), "curve_group": bin_name(bend[i], CURVE_BINS),
    } for r, (kind, i) in enumerate([("overall error", i) for i in overall] + [("sideways error", i) for i in sideways])]
