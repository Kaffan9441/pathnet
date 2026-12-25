"""Step 8: find 20 different moments where the model is most wrong, and make clips of them.

Usage:
    uv run python scripts/mine_failures.py --run v1        # after scripts/evaluate.py

    uv run python scripts/mine_failures.py --run v1 --only new-road --each 20

By default: 5 worst moments each of overall error, and of sideways error on road seen in
training, on new road, and on sharp curves. Moments are at least 15 s apart.

Uses validation drives, never the test ones: studying failures is part of improving the model.
Writes runs/<run>/failures/: failures.csv, summary.md, overview.jpg and one MP4 per moment.
Blue = the path the model chose, pale = its other candidates, green = what the car really did.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from pathnet.draw import GREEN, caption, draw_map, draw_paths
from pathnet.metrics import safest_choice
from pathnet.mining import DARK, find_failures
from pathnet.preprocess import CACHE_NAME
from pathnet.video import Mp4Writer, read_frames

REPO = Path(__file__).resolve().parents[1]
GROUPS = ["overall", "known-road", "new-road", "sharp-curve"]
SHOW = 40  # video frames shown before and after the moment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v1")
    parser.add_argument("--split", type=Path, default=REPO / "splits/chunks1-3.json")
    parser.add_argument("--only", nargs="+", choices=GROUPS, default=GROUPS, help="which groups to look at")
    parser.add_argument("--each", type=int, default=5, help="moments per group")
    parser.add_argument("--clips", type=int, default=20, help="make videos for the first N")
    args = parser.parse_args()

    run = REPO / "runs" / args.run
    name = f"eval_val_{args.split.stem}"
    if not (run / f"{name}.npz").exists():
        raise SystemExit(f"{run / name}.npz not found: run scripts/evaluate.py first")
    with np.load(run / f"{name}.npz") as f:
        raw = dict(f)
    choice = json.loads((run / f"{name}.json").read_text())["better_choice_rule_here"][args.run]
    failures = find_failures(raw, choice, args.only, args.each)
    if not failures:
        raise SystemExit(f"no moving examples in {args.only}")
    folder = "failures" if args.only == GROUPS else "failures-" + "-".join(args.only)
    out = run / (folder if args.split.stem == "chunks1-3" else f"{folder}_{args.split.stem}")
    out.mkdir(exist_ok=True)

    chosen = safest_choice(raw["paths"], raw["scores"]) if choice == "safest" else raw["scores"].argmax(axis=1)
    lookup = {(int(s), int(n)): i for i, (s, n) in enumerate(zip(raw["segment"], raw["frame"]))}
    tiles = []
    for f in failures:
        segment, centre, s = Path(f["segment"]), f["frame"], int(raw["segment"][f["example"]])
        f["light"] = "dark" if np.load(segment / CACHE_NAME, mmap_mode="r")[centre].mean() < DARK else "daylight"
        if f["rank"] > args.clips:
            continue
        held = None
        with Mp4Writer(out / f"{f['rank']:02d}.mp4", 1164, 874) as video:
            for n, image in read_frames(segment, max(centre - SHOW, 0), centre + SHOW):
                held = lookup.get((s, n), held)  # predictions exist for every 4th frame; hold them in between
                if held is not None:
                    show = (raw["paths"][held], raw["scores"][held], int(chosen[held]), raw["truth"][held])
                    image = draw_paths(image, *show, pitch_deg=float(raw["pitch"][held]))
                    draw_map(image, *show)
                caption(image, [f"#{f['rank']}  {f['group']}, road {f['road']}", f["what_went_wrong"] + " at 3 s",
                                f"{f['kmh']} km/h, error {f['ade_m']} m, sideways {f['sideways_m']} m"])
                if n == centre:
                    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1), GREEN, 6)
                    tiles.append(cv2.resize(image, (582, 436), interpolation=cv2.INTER_AREA))
                video.write(image)
        print(f"{f['rank']:2d}. {f['group']:<12s}{f['ade_m']:6.2f} m  {f['what_went_wrong']}  {segment.parent.name}/{segment.name}", flush=True)

    with open(out / "failures.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, failures[0])
        writer.writeheader()
        writer.writerows(failures)
    lines = [f"# {len(failures)} worst moments ({args.run}, validation, {choice} path)\n"]
    for key in ("speed_group", "curve_group", "road", "light"):
        counts = Counter(f[key] for f in failures).most_common()
        lines.append(f"- {key.replace('_', ' ')}: " + ", ".join(f"{k} {v}" for k, v in counts))
    lines += ["", "| # | group | error | sideways | what went wrong | km/h | curve | road | light |", "|---" * 9 + "|"]
    lines += [f"| {f['rank']} | {f['group']} | {f['ade_m']} m | {f['sideways_m']} m | {f['what_went_wrong']} | {f['kmh']} "
              f"| {f['curve_group']} | {f['road']} | {f['light']} |" for f in failures]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    if tiles:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(out / "overview.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
