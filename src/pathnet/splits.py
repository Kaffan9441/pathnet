"""Train / validation / test split by whole drive.

A drive (comma2k19 calls it a route) is one trip: a folder like
"b0c9d2329ad1606b|2018-08-01--21-13-49" holding several one-minute segments. The part before
the "|" identifies the car. Segments of one drive share traffic, light and weather, and
neighbouring frames are near copies, so a drive goes to one side whole.

To make validation and test cover the same conditions, drives are grouped by car and by
speed (slow, middle, fast). Each group gives one drive to validation and one to test.
"""

import json
import random
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
SPEED_GROUPS = 3
MIN_SEGMENTS = 3  # shorter drives, and drives spent standing still, only go to training
MIN_MEDIAN_SPEED = 2.0  # m/s


def car_of(drive: str) -> str:
    return drive.split("|")[0]


def split_drives(info: dict[str, tuple[float, int]], seed: int = 0) -> dict[str, list[str]]:
    """{drive: (median speed in m/s, number of segments)} -> {"train": [...], "val": ..., "test": ...}."""
    rng = random.Random(seed)
    out = {name: [] for name in SPLITS}
    for car in sorted({car_of(d) for d in info}):
        drives = sorted((d for d in info if car_of(d) == car), key=lambda d: (info[d][0], d))
        eligible = [d for d in drives if info[d][0] >= MIN_MEDIAN_SPEED and info[d][1] >= MIN_SEGMENTS]
        if len(eligible) < 3 * SPEED_GROUPS:
            raise ValueError(f"car {car} has too few drives to hold any out")
        out["train"] += [d for d in drives if d not in eligible]
        for g in range(SPEED_GROUPS):
            lo, hi = g * len(eligible) // SPEED_GROUPS, (g + 1) * len(eligible) // SPEED_GROUPS
            group = eligible[lo:hi]
            rng.shuffle(group)
            out["val"].append(group[0])
            out["test"].append(group[1])
            out["train"] += group[2:]
    return {name: sorted(drives) for name, drives in out.items()}


def road_overlap(query: np.ndarray, reference: np.ndarray, radius_m: float = 15.0) -> np.ndarray:
    """For each query position (N x 3, Earth frame): is any reference position within radius_m?

    A 3D grid with radius-sized cells, checking the 27 cells around each query.
    """
    cells: dict[tuple[int, int, int], list[int]] = {}
    for idx, key in enumerate(map(tuple, np.floor(reference / radius_m).astype(np.int64))):
        cells.setdefault(key, []).append(idx)
    steps = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    hit = np.zeros(len(query), dtype=bool)
    for i, (point, key) in enumerate(zip(query, np.floor(query / radius_m).astype(np.int64))):
        near = [j for s in steps for j in cells.get((key[0] + s[0], key[1] + s[1], key[2] + s[2]), ())]
        if near:
            hit[i] = np.linalg.norm(reference[near] - point, axis=1).min() <= radius_m
    return hit


def save_manifest(path: Path, manifest: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n")


def load_manifest(path: Path) -> dict:
    """Read a split file and refuse it if any drive appears on two sides."""
    manifest = json.loads(Path(path).read_text())
    seen: dict[str, str] = {}
    for name in SPLITS:
        for drive in manifest["drives"][name]:
            if drive in seen:
                raise ValueError(f"{drive} is in both {seen[drive]} and {name}")
            seen[drive] = name
    return manifest
