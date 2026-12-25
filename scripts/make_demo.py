"""Step 10: the demo video. The model runs live on recorded drives, one frame at a time.

Usage:
    uv run python scripts/make_demo.py --run v1 [--engine tensorrt]

Shows one stretch from each validation drive, then the model's worst moment, so the video does
not hide failures. The FPS counter is measured while the video is being made: decoding, crop,
model and drawing, but not the MP4 encoding, which a car would not do.
Blue = the path the model chose, pale = its other candidates, green = what the car really did.
"""

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from pathnet.dataset import PathDataset
from pathnet.draw import RED, caption, draw_map, draw_paths
from pathnet.evaluation import camera_angles
from pathnet.live import ENGINES, LivePredictor, make_engine, pair_gap_of
from pathnet.metrics import MOVING, curvature, safest_choice
from pathnet.preprocess import crop_resize
from pathnet.splits import load_manifest
from pathnet.training import load_model
from pathnet.video import Mp4Writer, read_frames

REPO = Path(__file__).resolve().parents[1]


def pick_scenes(data: PathDataset, seconds: float) -> list[tuple[int, int]]:
    """For each drive, the (segment, first frame) of the stretch with the most bending road.

    Chosen from the road only, without looking at how well the model does there.
    """
    c, frames = data.columns, int(seconds * 20)
    bend, drives, scenes = curvature(c["path"]) * (c["speed"] >= MOVING), data.drive_of(), []
    for drive in np.unique(drives):
        best = (-1.0, 0, 0)
        for s in np.unique(c["segment"][drives == drive]):
            here = c["segment"] == s
            for start in range(16, 1200 - 60 - frames, 100):
                inside = here & (c["frame"] >= start) & (c["frame"] < start + frames)
                if inside.sum() >= frames * 0.95:
                    best = max(best, (float(bend[inside].mean()), int(s), start))
        if best[0] >= 0:
            scenes.append(best[1:])
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v1")
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=REPO / "splits/chunks1-3.json")
    parser.add_argument("--engine", choices=ENGINES, default="pytorch")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--seconds", type=float, default=12.0, help="length of each scene")
    parser.add_argument("--scenes", type=int, default=6)
    args = parser.parse_args()

    run, split = REPO / "runs" / args.run, load_manifest(args.split)
    data = PathDataset.from_split(args.data.expanduser(), split, "val")
    pitch, c = camera_angles(data, split)[1], data.columns
    row = {(int(s), int(f)): i for i, (s, f) in enumerate(zip(c["segment"], c["frame"]))}
    scenes = [(s, f, "") for s, f in pick_scenes(data, args.seconds)[:args.scenes]]
    folder = "failures" if args.split.stem == "chunks1-3" else f"failures_{args.split.stem}"
    failures = run / folder / "failures.csv"
    if failures.exists():
        rows = list(csv.DictReader(failures.open()))
        # The worst moment overall, and the worst on a road the model had never seen.
        for f in [rows[0]] + [r for r in rows[1:] if r["group"] == "new-road"][:1]:
            where = next(i for i, s in enumerate(data.segments) if str(s) == f["segment"])
            label = "WORST ON NEW ROAD" if f["group"] == "new-road" else "WORST MOMENT IN VALIDATION"
            scenes.append((where, max(int(f["frame"]) - 80, 16), f"{label}: {f['what_went_wrong']} at 3 s"))
    else:
        print("no failures.csv: run scripts/mine_failures.py first to include the worst moment")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(run / "best.pt", device)
    evaluation = run / f"eval_val_{args.split.stem}.json"
    choice = json.loads(evaluation.read_text())["better_choice_rule_here"][args.run] if evaluation.exists() else "safest"
    engine = make_engine(args.engine, model, run / "export", args.precision, allow_cpu=device == "cpu")
    live = LivePredictor(engine, pair_gap_of(model.config))

    recent, every = deque(maxlen=20), []
    with Mp4Writer(run / "demo.mp4", 1164, 874) as video:
        for s, start, note in scenes:
            segment = data.segments[s]
            live.reset()
            warm_up = 16 + live.pair_gap
            frames = read_frames(segment, max(start - warm_up, 0), start + int((8 if note else args.seconds) * 20))
            while True:
                clock = time.perf_counter()
                item = next(frames, None)
                if item is None:
                    break
                n, image = item
                live.push(crop_resize(image))
                i = row.get((s, n))
                out = live.predict(speed=float(c["speed"][i]) if i is not None else None) if (
                    i is not None or not model.config.use_speed) else None
                if out is None or i is None or n < start:
                    continue
                paths, scores = out
                chosen = int(safest_choice(paths[None], scores[None])[0] if choice == "safest" else scores.argmax())
                image = draw_paths(image, paths, scores, chosen, c["path"][i], float(pitch[i]))
                draw_map(image, paths, scores, chosen, c["path"][i])
                recent.append(time.perf_counter() - clock)
                every.append(recent[-1])
                caption(image, [f"pathnet: camera only, {len(recent) / sum(recent):.0f} FPS ({engine.name})",
                                "blue: predicted next 3 s   green: what the car did",
                                f"recorded drive not used in training, {c['speed'][i] * 3.6:.0f} km/h"], size=0.62)
                if note:
                    strip = image[-52:-12, 12:-12]
                    strip[:] = strip // 4
                    cv2.putText(image, note, (24, image.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2, cv2.LINE_AA)
                video.write(image)
            print(f"{segment.parent.name}/{segment.name} from frame {start} {note}", flush=True)
    print(f"saved {run / 'demo.mp4'}: {len(every) / 20:.0f} s, median {1000 * np.median(every):.1f} ms per frame on {engine.name}")


if __name__ == "__main__":
    main()
