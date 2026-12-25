"""Step 3B: choose which whole drives are for training, validation and testing.

Usage:
    uv run python scripts/make_split.py [DATA_DIR] [--out FILE]

    uv run python scripts/make_split.py --geographic --out splits/geographic.json

The plain split holds out whole drives. All these drives follow the same road, though, so most
of the road in validation and test was also driven in training. --geographic keeps the same
held-out drives but also holds out two stretches of road: validation and test are scored only
there, and training never comes within 300 m of them.

Needs only the recorded poses, no video. The result is committed, so every run of this
project is tested on the same drives. Also measures each car's camera mounting angles, from
training drives only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pathnet.baseline import mounting_angles
from pathnet.labels import FPS
from pathnet.samples import find_segments, segment_samples
from pathnet.splits import SPLITS, car_of, in_area, load_manifest, make_areas, road_overlap, save_manifest, split_drives

REFERENCE_POINT = (-2713211.6, -4266767.2, 3874714.6)  # on the road, in metres from the Earth's centre


def chunk_names(segments: list[Path]) -> str:
    """"chunks1-3" for Chunk_1 to Chunk_3, "chunks1-2-5" if some are missing."""
    numbers = sorted({int(s.parts[-3].removeprefix("Chunk_")) for s in segments})
    whole = numbers == list(range(numbers[0], numbers[-1] + 1)) and len(numbers) > 1
    return "chunks" + (f"{numbers[0]}-{numbers[-1]}" if whole else "-".join(map(str, numbers)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="?", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--out", type=Path, help="default: named after the chunks found, e.g. splits/chunks1-3.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--held-out", type=float, default=0.0,
                        help="share of drives each for validation and test (0 = one per car and speed group)")
    parser.add_argument("--keep", type=Path, help="earlier split to extend: its held-out drives and road stretches stay")
    parser.add_argument("--geographic", action="store_true", help="also hold out two stretches of road")
    parser.add_argument("--val-km", type=float, nargs=2, help="held-out stretch (north_km); default 2 to 4")
    parser.add_argument("--test-km", type=float, nargs=2, help="default -2.5 to -0.5")
    parser.add_argument("--buffer-km", type=float, default=0.3)
    args = parser.parse_args()

    old = load_manifest(args.keep) if args.keep else {}
    if old.get("areas") and (args.val_km or args.test_km):
        parser.error("--keep already says which stretches of road are held out; leave out --val-km and --test-km")
    args.geographic |= "areas" in old

    segments = find_segments(args.data)
    if args.out is None:
        args.out = Path("splits") / f"{chunk_names(segments)}{'-geographic' if args.geographic else ''}.json"
    if args.out.exists():
        print(f"{args.out} exists: a split must not change once a model has used it, so this only checks it")

    parts: dict[str, list[dict]] = {}
    for seg in segments:
        parts.setdefault(seg.parent.name, []).append(segment_samples(seg, past=16))  # as when the first files were made
    drives = {d: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]} for d, ps in parts.items()}
    info = {d: (float(np.median(v["speed"])) if len(v["speed"]) else 0.0, len(parts[d])) for d, v in drives.items()}
    split = split_drives(info, args.seed, args.held_out, old.get("drives"))
    areas = old.get("areas")
    if args.geographic and not areas:
        areas = make_areas(REFERENCE_POINT, args.val_km or (2.0, 4.0), args.test_km or (-2.5, -0.5), args.buffer_km)
    total = {name: sum(len(drives[d]["frame"]) for d in split[name]) for name in SPLITS}
    for name in SPLITS:
        for d in split[name]:
            keep = in_area(drives[d]["position"], areas, name)
            drives[d] = {k: v[keep] for k, v in drives[d].items()}

    cars = {}
    for car in sorted({car_of(d) for d in drives}):
        mine = [drives[d] for d in split["train"] if car_of(d) == car]
        near, speed, path = (np.concatenate([m[k] for m in mine]) for k in ("near", "speed", "path"))
        yaw, pitch = mounting_angles(near, speed, path[:, -1, 1])
        cars[car] = {"travel_yaw_deg": round(yaw, 2), "travel_pitch_deg": round(pitch, 2)}
    typical = float(np.mean(np.concatenate([drives[d]["speed"] for d in split["train"]])))

    known_road = np.concatenate([drives[d]["position"][::4] for d in split["train"]])
    stats, minutes = {}, {}
    for name in SPLITS:
        print(f"\n{name}: {len(split[name])} drives, {sum(info[d][1] for d in split[name])} segments")
        for d in split[name]:
            row = {"segments": info[d][1], "median_kmh": round(info[d][0] * 3.6)}
            if name != "train":
                here = drives[d]["position"][::20]
                row["on_training_road"] = round(float(road_overlap(here, known_road).mean()), 2) if len(here) else None
                print(f"  {d}  {row}")
            stats[d] = row
        kept = sum(len(drives[d]["frame"]) for d in split[name])
        minutes[name] = round(kept / FPS / 60, 1)
        print(f"  keeps {minutes[name]:.0f} minutes, {kept / total[name]:.0%} of these drives")
    print("\ncamera angles (training drives):", cars, f"\ntypical training speed: {typical:.1f} m/s")
    share = f"{args.held_out:.0%} of drives each for val and test" if args.held_out else "one val and one test drive"
    rule = f"whole drives only; {share} per car and speed group"
    if areas:
        rule += "; val and test only on their own stretch of road, which training never comes near"
    if old:
        rule += f"; extends {args.keep.name}, whose held-out drives stay"
    manifest = {
        "rule": rule, "seed": args.seed, "minutes": minutes, **({"areas": areas} if areas else {}), "drives": split, "cars": cars, "typical_speed_mps": round(typical, 2), "stats": stats,
    }
    if not args.out.exists():
        save_manifest(args.out, manifest)
        print(f"saved {args.out}")
    elif json.loads(args.out.read_text()) == json.loads(json.dumps(manifest)):
        print(f"{args.out} is reproduced exactly")
    else:
        raise SystemExit(f"{args.out} would change. Use another --out name for a new split")


if __name__ == "__main__":
    main()
