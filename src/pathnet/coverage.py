"""Which roads the drives cover, and where to hold out stretches for validation and testing."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from pathnet.labels import FPS

SHARP = 1 / 500  # 1 / radius in metres, as in metrics.CURVE_BINS
MOVING = 2.0  # m/s


@dataclass
class Track:
    """One drive, one row per second."""
    drive: str
    position: np.ndarray  # N x 3, Earth frame
    speed: np.ndarray
    bend: np.ndarray  # 1 / radius


def read_track(drive: str, segments: list[Path]) -> Track:
    """Needs only the poses, so it works before any video is cached."""
    parts = []
    for seg in segments:
        p = np.load(seg / "global_pose" / "frame_positions")[::FPS]
        if len(p) < 4 or not np.isfinite(p).all():
            continue
        step = np.diff(p, axis=0)
        length = np.linalg.norm(step, axis=1)
        cosine = (step[1:] * step[:-1]).sum(axis=1) / np.maximum(length[1:] * length[:-1], 1e-6)
        bend = np.arccos(np.clip(cosine, -1, 1)) / np.maximum((length[1:] + length[:-1]) / 2, 1.0)
        ok = length[1:] <= 60  # a jump in the recording is not driving
        parts.append((p[1:-1][ok], length[1:][ok], np.where(length[1:] > MOVING, bend, 0.0)[ok]))
    if not parts:
        return Track(drive, np.empty((0, 3)), np.empty(0), np.empty(0))
    return Track(drive, *(np.concatenate(x) for x in zip(*parts)))


def road_km(position: np.ndarray, box_m: float = 200.0) -> float:
    """Rough length of distinct road: how many 200 m boxes the drives pass through. Lanes count once."""
    return len(set(map(tuple, np.floor(position / box_m).astype(np.int64)))) * box_m / 1000


def band_table(km: list[np.ndarray], tracks: list[Track], width: float = 0.1) -> dict[str, np.ndarray]:
    """Per 100 m of north_km: moving minutes, how many drives, how many of them sharp-curve minutes."""
    lo = np.floor(min(k.min() for k in km if len(k)) / width) * width
    n = int(np.ceil((max(k.max() for k in km if len(k)) - lo) / width)) + 1
    out = {"start": lo + width * np.arange(n), "minutes": np.zeros(n), "drives": np.zeros(n), "curvy": np.zeros(n)}
    for k, t in zip(km, tracks):
        moving = t.speed >= MOVING
        cell = ((k[moving] - lo) / width).astype(int)
        out["minutes"] += np.bincount(cell, minlength=n) / 60
        out["drives"] += np.bincount(np.unique(cell), minlength=n)
        out["curvy"] += np.bincount(cell[t.bend[moving] >= SHARP], minlength=n) / 60
    return out


def describe(table: dict[str, np.ndarray], val_km, test_km, buffer_km: float = 0.3) -> dict:
    """The same numbers as a proposal, for stretches that are already chosen."""
    mid, minutes, out = table["start"] + (table["start"][1] - table["start"][0]) / 2, table["minutes"], {}
    lost = np.zeros(len(mid), dtype=bool)
    for name, (lo, hi) in (("val", val_km), ("test", test_km)):
        inside = (mid >= lo) & (mid < hi)
        out |= {f"{name}_km": [lo, hi], f"{name}_minutes": round(float(minutes[inside].sum()), 1),
                f"{name}_curvy": round(float(table["curvy"][inside].sum() / max(minutes[inside].sum(), 1e-9)), 3)}
        lost |= (mid >= lo - buffer_km) & (mid < hi + buffer_km)
    return out | {"training_lost": round(float(minutes[lost].sum() / minutes.sum()), 3)}


def propose(table: dict[str, np.ndarray], lengths=(1.0, 1.5, 2.0, 2.5, 3.0), max_lost: float = 0.35, buffer_km: float = 0.3,
            min_curvy: float = 0.5, min_apart_km: float = 2.0) -> list[dict]:
    """Best pairs of held-out stretches (validation, test), best first. Stretches start every 0.5 km.

    Wanted: both as big as possible and equally big, both with a fair share of sharp curves
    (at least `min_curvy` of the average) and `min_apart_km` of road between them, without costing training more than `max_lost`.
    """
    width = float(table["start"][1] - table["start"][0])
    minutes, curvy, total = table["minutes"], table["curvy"], table["minutes"].sum()
    pad, first = round(buffer_km / width), round((np.ceil(table["start"][0] * 2) / 2 - table["start"][0]) / width)
    average = curvy.sum() / total
    stretches = []
    for length in lengths:
        k = round(length / width)
        for i in range(first, len(minutes) - k + 1, round(0.5 / width)):
            m = minutes[i:i + k].sum()
            if m == 0 or curvy[i:i + k].sum() / m < min_curvy * average:
                continue
            if table["drives"][i:i + k].min() < 0.2 * table["drives"].max():  # needs many different days
                continue
            stretches.append((i, i + k, m, curvy[i:i + k].sum() / m, minutes[max(i - pad, 0):i + k + pad].sum()))
    found = []
    for a, b in product(stretches, stretches):
        if (max(a[0], b[0]) - min(a[1], b[1])) * width < min_apart_km or a[4] + b[4] > max_lost * total:
            continue
        ends = [[round(float(table["start"][s[0]]), 2), round(float(table["start"][s[0]] + (s[1] - s[0]) * width), 2)]
                for s in (a, b)]
        found.append({"val_km": ends[0], "test_km": ends[1],
                      "val_minutes": round(float(a[2]), 1), "test_minutes": round(float(b[2]), 1),
                      "val_curvy": round(float(a[3]), 3), "test_curvy": round(float(b[3]), 3),
                      "training_lost": round(float((a[4] + b[4]) / total), 3)})
    return sorted(found, key=lambda f: (-min(f["val_minutes"], f["test_minutes"]), f["training_lost"]))
