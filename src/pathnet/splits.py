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
SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"
SPEED_GROUPS = 3
MIN_SEGMENTS = 3  # shorter drives, and drives spent standing still, only go to training
MIN_MEDIAN_SPEED = 2.0  # m/s


def car_of(drive: str) -> str:
    return drive.split("|")[0]


def split_drives(info: dict[str, tuple[float, int]], seed: int = 0, held_out: float = 0.0,
                 keep: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """{drive: (median speed in m/s, number of segments)} -> {"train": [...], "val": ..., "test": ...}.

    held_out: share of each group given to validation, and again to test. At least one each.
    keep: an earlier split, when data is added. Its val and test drives stay on their side, and
    new ones are only taken from drives it did not have: a drive that some model has already
    trained on cannot become a test drive. Fails if a kept drive is missing.
    """
    kept = {side: set(keep[side]) if keep else set() for side in ("val", "test")}
    if missing := sorted((kept["val"] | kept["test"]) - set(info)):
        raise ValueError(f"these held-out drives of the kept split are not in the data: {missing}")
    known = set().union(*keep.values()) if keep else set()
    rng = random.Random(seed)
    out = {name: [] for name in SPLITS}
    for car in sorted({car_of(d) for d in info}):
        drives = sorted((d for d in info if car_of(d) == car), key=lambda d: (info[d][0], d))
        eligible = [d for d in drives if info[d][0] >= MIN_MEDIAN_SPEED and info[d][1] >= MIN_SEGMENTS]
        if len(eligible) < 3 * SPEED_GROUPS:
            raise ValueError(f"car {car} has too few drives to hold any out")
        for side in ("val", "test"):  # whatever their speed or length is now
            out[side] += [d for d in drives if d in kept[side]]
        out["train"] += [d for d in drives if d not in eligible and d not in kept["val"] | kept["test"]]
        for g in range(SPEED_GROUPS):
            lo, hi = g * len(eligible) // SPEED_GROUPS, (g + 1) * len(eligible) // SPEED_GROUPS
            group = eligible[lo:hi]
            rng.shuffle(group)
            n = max(1, round(held_out * len(group)))
            new = [d for d in group if d not in known]
            for side in ("val", "test"):
                wanted = max(n - sum(d in kept[side] for d in group), 0)
                out[side], new = out[side] + new[:wanted], new[wanted:]
            out["train"] += [d for d in group if d not in out["val"] and d not in out["test"]]
    for side in kept:
        assert kept[side] <= set(out[side]), f"a kept {side} drive changed sides"
    return {name: sorted(drives) for name, drives in out.items()}


def north_km(position: np.ndarray, areas: dict) -> np.ndarray:
    """How far north of the reference point each Earth-frame position (N x 3) is, in kilometres."""
    return (np.asarray(position) - areas["origin"]) @ np.asarray(areas["north"]) / 1000


def make_areas(origin: np.ndarray, val: tuple[float, float], test: tuple[float, float], buffer_km: float) -> dict:
    """Held-out stretches of road, as ranges of north_km. Used by the geographic split.

    All of chunks 1-3 follow one road running roughly north-south, so a band between two
    north values cuts out one stretch of it, both directions and side roads included.
    """
    origin = np.asarray(origin, dtype=np.float64)
    up = origin / np.linalg.norm(origin)
    north = np.array([0.0, 0.0, 1.0]) - up[2] * up
    return {"origin": origin.round(3).tolist(), "north": (north / np.linalg.norm(north)).round(9).tolist(),
            "val_km": list(val), "test_km": list(test), "buffer_km": buffer_km}


def in_area(position: np.ndarray, areas: dict | None, side: str) -> np.ndarray:
    """Which positions may be used on this side of the split.

    val and test: only their own stretch. train: everything at least buffer_km from both.
    Without areas (the split by drive alone) every position is allowed.
    """
    if areas is None:
        return np.ones(len(position), dtype=bool)
    km = north_km(position, areas)
    if side != "train":
        lo, hi = areas[f"{side}_km"]
        return (km >= lo) & (km < hi)
    allowed = np.ones(len(position), dtype=bool)
    for lo, hi in (areas["val_km"], areas["test_km"]):
        allowed &= (km < lo - areas["buffer_km"]) | (km >= hi + areas["buffer_km"])
    return allowed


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
