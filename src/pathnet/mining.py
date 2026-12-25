"""Find the moments where the model is most wrong, and say in what way."""

from datetime import datetime, timedelta

import numpy as np

from pathnet.labels import FPS
from pathnet.metrics import CURVE_BINS, MOVING, SPEED_BINS, curvature, path_errors, pick

APART_S = 15.0  # two failures closer than this in the same drive are one failure
SEGMENT_S = 60.0


def time_of_day(drive: str, minute: int, frame: int) -> str:
    """Local clock time, from the start time in the drive's name. (Brightness calls lit streets at night daylight.)"""
    start = datetime.strptime(drive.split("|")[-1], "%Y-%m-%d--%H-%M-%S")
    return (start + timedelta(seconds=minute * SEGMENT_S + frame / FPS)).strftime("%H:%M")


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


def explain(path: np.ndarray, truth: np.ndarray, sideways: bool = False) -> str:
    """The biggest part of the error at 3 s, in words, or its sideways part if asked.

    "Left" and "right" are the car's own.
    """
    step = truth[-1] - truth[-6]
    length = np.linalg.norm(step)
    ahead = step / length if length > 0.25 else np.array([1.0, 0.0])
    gap = path[-1] - truth[-1]
    along, across = gap @ ahead, gap @ np.array([-ahead[1], ahead[0]])
    if not sideways and abs(along) >= abs(across):
        return f"{'too far ahead (expected more speed)' if along > 0 else 'too short (expected less speed)'}, {abs(along):.1f} m"
    return f"too far {'right' if across > 0 else 'left'}, {abs(across):.1f} m"


def groups(raw: dict[str, np.ndarray]) -> dict[str, tuple[str, np.ndarray]]:
    """Named places to look for failures: (which error to rank by, which examples count).

    Overall error is mostly speed, so most groups rank by sideways error: otherwise steering
    mistakes would never show. Known and new road are kept apart because a model can do well on
    the first by remembering the route.
    """
    moving = raw["speed"] >= MOVING
    seen, sharp = raw["on_known_road"].astype(bool), curvature(raw["truth"]) >= CURVE_BINS["sharp (<500 m)"][0]
    return {
        "overall": ("ade", moving),
        "known-road": ("sideways", moving & seen),
        "new-road": ("sideways", moving & ~seen),
        "sharp-curve": ("sideways", moving & sharp),
    }


def find_failures(raw: dict[str, np.ndarray], choice: str, wanted: list[str], n_each: int) -> list[dict]:
    """The n worst moments of each wanted group. No moment is listed twice."""
    path = pick(raw["paths"], raw["scores"], raw["truth"])[choice]
    errors, bend = path_errors(path, raw["truth"]), curvature(raw["truth"])
    folders = [str(s).split("/") for s in raw["segments"]]
    drive = np.array([f[-2] for f in folders])[raw["segment"]]
    minute = np.array([int(f[-1]) for f in folders])[raw["segment"]]
    seconds = minute * SEGMENT_S + raw["frame"] / FPS

    found: list[tuple[str, int]] = []
    for name in wanted:
        by, allowed = groups(raw)[name]
        found += [(name, i) for i in moments(errors[by], drive, seconds, allowed, n_each, [i for _, i in found])]
    return [{
        "rank": r + 1, "group": name, "example": i, "segment": str(raw["segments"][raw["segment"][i]]),
        "frame": int(raw["frame"][i]), "ade_m": round(float(errors["ade"][i]), 2),
        "along_m": round(float(errors["along"][i]), 2), "sideways_m": round(float(errors["sideways"][i]), 2),
        "what_went_wrong": explain(path[i], raw["truth"][i], groups(raw)[name][0] == "sideways"), "kmh": round(float(raw["speed"][i]) * 3.6),
        "speed_group": bin_name(raw["speed"][i], SPEED_BINS), "curve_group": bin_name(bend[i], CURVE_BINS),
        "road": "seen in training" if raw["on_known_road"][i] else "new",
    } for r, (name, i) in enumerate(found)]
