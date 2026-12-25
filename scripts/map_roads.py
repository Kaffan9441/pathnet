"""Map where every drive went, and propose the best road stretches to hold out.

Usage:
    uv run python scripts/map_roads.py [DATA_DIR] [--known-chunks 1 2 3]

Needs only the recorded poses, so it can run while video is still being cached. Writes
outputs/roads.png (every drive, held-out stretches marked) and outputs/roads.json, and prints
the make_split.py command for the best proposal.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from make_split import REFERENCE_POINT
from pathnet.coverage import band_table, describe, propose, read_track, road_km
from pathnet.samples import find_segments
from pathnet.splits import SPLITS_DIR, car_of, load_manifest, make_areas, north_km, road_overlap


def draw(tracks, areas, best, path: Path) -> None:
    north = np.asarray(areas["north"])
    up = np.asarray(areas["origin"]) / np.linalg.norm(areas["origin"])
    east = np.cross(north, up)
    xy = [np.column_stack([(t.position - areas["origin"]) @ east, (t.position - areas["origin"]) @ north]) / 1000
          for t in tracks]
    every = np.concatenate(xy)
    lo, hi = every.min(axis=0) - 1, every.max(axis=0) + 1
    scale = 1400 / (hi - lo).max()  # pixels per km
    size = ((hi - lo) * scale).astype(int)
    image = np.full((size[1], max(size[0], 500), 3), 255, np.uint8)
    for name, colour in (("val_km", (250, 215, 170)), ("test_km", (170, 200, 250))):
        if best:
            a, b = (int((hi[1] - km) * scale) for km in reversed(best[name]))
            image[max(a, 0):max(b, 0)] = colour
            cv2.putText(image, name[:-3], (8, max(a, 0) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 1, cv2.LINE_AA)
    colours = {c: v for c, v in zip(sorted({car_of(t.drive) for t in tracks}), [(180, 90, 30), (40, 40, 200), (40, 140, 40)])}
    for t, p in zip(tracks, xy):
        for u, v in np.column_stack([(p[:, 0] - lo[0]) * scale, (hi[1] - p[:, 1]) * scale]).astype(int):
            cv2.circle(image, (int(u), int(v)), 1, colours.get(car_of(t.drive), (0, 0, 0)), -1)
    cv2.line(image, (20, size[1] - 20), (20 + int(5 * scale), size[1] - 20), (0, 0, 0), 2)
    cv2.putText(image, "5 km", (20, size[1] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="?", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--known-chunks", type=int, nargs="*", default=[1, 2, 3], help="compare the others with these")
    parser.add_argument("--current", type=Path, default=SPLITS_DIR / "geographic.json", help="split in use now")
    parser.add_argument("--held-out", type=float, default=0.15, help="share of drives each for validation and test")
    parser.add_argument("--max-lost", type=float, default=0.35, help="most training road the stretches may cost")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    segments: dict[str, list[Path]] = {}
    for seg in find_segments(args.data):
        segments.setdefault(seg.parent.name, []).append(seg)
    tracks = [t for t in (read_track(d, s) for d, s in sorted(segments.items())) if len(t.position)]
    areas = make_areas(REFERENCE_POINT, (0, 0), (0, 0), 0.3)
    km = [north_km(t.position, areas) for t in tracks]

    chunk = {d: s[0].parent.parent.name for d, s in segments.items()}
    known = {f"Chunk_{n}" for n in args.known_chunks}
    old = [t for t in tracks if chunk[t.drive] in known]
    print("chunk     drives  minutes  distinct road   not within 25 m of chunks", *args.known_chunks)
    per_chunk = {}
    for name in sorted(set(chunk.values()), key=lambda c: int(c.split("_")[-1])):
        mine = [t for t in tracks if chunk[t.drive] == name]
        if not mine:
            continue
        here = np.concatenate([t.position for t in mine])
        others = [t.position for t in old if chunk[t.drive] != name]
        new = float((~road_overlap(here, np.concatenate(others), 25.0)).mean()) if others else float("nan")
        per_chunk[name] = {"drives": len(mine), "minutes": round(len(here) / 60, 1),
                           "distinct_road_km": round(road_km(here), 1), "share_on_new_road": round(new, 3)}
        row = per_chunk[name]
        print(f"{name:<10}{row['drives']:>5}{row['minutes']:>9}{row['distinct_road_km']:>11} km{row['share_on_new_road']:>16.0%}")

    table = band_table(km, tracks)
    print("\nnorth_km   minutes  drives  sharp-curve share")
    coarse = band_table(km, tracks, width=0.5)
    for a, m, d, c in zip(coarse["start"], coarse["minutes"], coarse["drives"], coarse["curvy"]):
        if m >= 1:
            print(f"{a:>6.1f}{m:>11.1f}{int(d):>8}{c / m:>12.0%}")

    now = load_manifest(args.current)["areas"]
    now = describe(table, now["val_km"], now["test_km"], now["buffer_km"])
    options = propose(table, max_lost=args.max_lost)
    best = options[0] if options else None
    draw(tracks, areas, best, args.out / "roads.png")
    (args.out / "roads.json").write_text(json.dumps({"chunks": per_chunk, "current": now, "proposals": options[:10]}, indent=2) + "\n")
    # Moving the stretches makes results before and after impossible to compare, so that needs a good reason.
    for name, option in (("stretches in use now", now), ("best new proposal", best)):
        if option is None:
            print("\nno new pair of stretches fits; allow a higher --max-lost")
            continue
        print(f"\n{name}: {option}\n  with {args.held_out:.0%} of drives held out per side: about "
              f"{option['val_minutes'] * args.held_out:.0f} validation and {option['test_minutes'] * args.held_out:.0f} test minutes")
        print("  uv run python scripts/make_split.py --geographic --held-out {} --val-km {} {} --test-km {} {} "
              "--keep splits/chunks1-3.json --out splits/geographic-all.json".format(
                  args.held_out, *option["val_km"], *option["test_km"]))


if __name__ == "__main__":
    main()
