"""Step 3B: choose which whole drives are for training, validation and testing.

Usage:
    uv run python scripts/make_split.py [DATA_DIR] [--out splits/chunks1-3.json]

Needs only the recorded poses, no video. The result is committed, so every run of this
project is tested on the same drives. Also measures each car's camera mounting angles, from
training drives only.
"""

import argparse
from pathlib import Path

import numpy as np

from pathnet.baseline import mounting_angles
from pathnet.samples import find_segments, segment_samples
from pathnet.splits import SPLITS, car_of, road_overlap, save_manifest, split_drives


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="?", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--out", type=Path, default=Path("splits/chunks1-3.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    parts: dict[str, list[dict]] = {}
    for seg in find_segments(args.data):
        parts.setdefault(seg.parent.name, []).append(segment_samples(seg))
    drives = {d: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]} for d, ps in parts.items()}
    info = {d: (float(np.median(v["speed"])) if len(v["speed"]) else 0.0, len(parts[d])) for d, v in drives.items()}
    split = split_drives(info, args.seed)

    cars = {}
    for car in sorted({car_of(d) for d in drives}):
        mine = [drives[d] for d in split["train"] if car_of(d) == car]
        near, speed, path = (np.concatenate([m[k] for m in mine]) for k in ("near", "speed", "path"))
        yaw, pitch = mounting_angles(near, speed, path[:, -1, 1])
        cars[car] = {"travel_yaw_deg": round(yaw, 2), "travel_pitch_deg": round(pitch, 2)}
    typical = float(np.mean(np.concatenate([drives[d]["speed"] for d in split["train"]])))

    known_road = np.concatenate([drives[d]["position"][::4] for d in split["train"]])
    stats = {}
    for name in SPLITS:
        print(f"\n{name}: {len(split[name])} drives, {sum(info[d][1] for d in split[name])} segments")
        for d in split[name]:
            row = {"segments": info[d][1], "median_kmh": round(info[d][0] * 3.6)}
            if name != "train":
                row["on_training_road"] = round(float(road_overlap(drives[d]["position"][::20], known_road).mean()), 2)
                print(f"  {d}  {row}")
            stats[d] = row
    print("\ncamera angles (training drives):", cars, f"\ntypical training speed: {typical:.1f} m/s")
    save_manifest(args.out, {
        "rule": "whole drives only; one val and one test drive per car and speed group",
        "seed": args.seed, "drives": split, "cars": cars, "typical_speed_mps": round(typical, 2), "stats": stats,
    })
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
