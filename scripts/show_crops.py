"""Step 3A check: show cached 256x128 crops from 3 drives, with the true path drawn on them.

Usage:
    uv run python scripts/show_crops.py [--out outputs/step3a_crops.png]

Builds the cache for the 3 segments if needed. The green path is projected with the
full-image camera model, then moved onto the crop with full_to_crop, which checks
the crop constants we will use to draw predictions later.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from pathnet.geometry import CAMERA_HEIGHT, device_to_camera, project
from pathnet.labels import segment_labels
from pathnet.preprocess import CACHE_NAME, full_to_crop, preprocess_segment

CHUNK = Path.home() / "data/comma2k19/Chunk_1"
DONGLE = "b0c9d2329ad1606b"
# (label, drive, segment, frames): the three drives used in Step 2.
PICKS = [
    ("night curve", "2018-07-27--06-50-48", "7", [615, 655, 675]),
    ("highway", "2018-08-17--12-07-08", "27", [285, 570, 855]),
    ("slow traffic", "2018-07-30--13-44-30", "13", [44, 89, 133]),
]
UPSCALE = 2  # shown at 512x256 so it is easy to see; pixels are not smoothed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("outputs/step3a_crops.png"))
    args = parser.parse_args()

    rows = []
    for label, drive, seg_name, frames in PICKS:
        seg = CHUNK / f"{DONGLE}|{drive}" / seg_name
        print(f"{label}: {seg.parent.name}/{seg.name}: {preprocess_segment(seg)}")
        cache = np.load(seg / CACHE_NAME, mmap_mode="r")
        label_frames, paths = segment_labels(seg)
        tiles = []
        for i in frames:
            img = cv2.cvtColor(np.ascontiguousarray(cache[i]), cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_NEAREST)
            road = paths[np.searchsorted(label_frames, i)] + [0.0, 0.0, CAMERA_HEIGHT]
            uv, mask = project(device_to_camera(road))
            pts = np.round(full_to_crop(uv[mask]) * UPSCALE).astype(np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(img, f"{label}  f{i}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(cv2.copyMakeBorder(img, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
        rows.append(np.hstack(tiles))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack(rows))
    print(f"saved {args.out}  ({cache.shape[2]}x{cache.shape[1]} crops shown at {UPSCALE}x)")


if __name__ == "__main__":
    main()
