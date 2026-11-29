"""Step 1: draw a straight 3-30 m path onto the first frame of a comma2k19 segment.

Usage:
    uv run python scripts/draw_path.py [SEGMENT_DIR] [--out outputs/step1_straight_path.png]

SEGMENT_DIR is a folder containing video.hevc. Defaults to the comma2k19 GitHub
example segment downloaded under ~/data/comma2k19/example/.
"""

import argparse
from pathlib import Path

import av
import cv2
import numpy as np

from pathnet.geometry import CAMERA_HEIGHT, CX, CY, device_to_camera, project

DEFAULT_SEGMENT = (
    Path.home() / "data/comma2k19/example/b0c9d2329ad1606b|2018-08-02--08-34-47/40"
)


def read_first_frame(video_path: Path) -> np.ndarray:
    """Decode the first frame of a raw HEVC stream as a BGR uint8 image."""
    with av.open(str(video_path), format="hevc") as container:
        frame = next(container.decode(video=0))
        return frame.to_ndarray(format="bgr24")


def straight_path(n: int = 30, start: float = 3.0, end: float = 30.0) -> np.ndarray:
    """n points straight ahead on the road, in the device frame (x fwd, y right, z down)."""
    x = np.linspace(start, end, n)
    return np.stack([x, np.zeros(n), np.full(n, CAMERA_HEIGHT)], axis=1)


def draw_path(image: np.ndarray, path_device: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uv, mask = project(device_to_camera(path_device))
    pts = np.round(uv[mask]).astype(np.int32)
    out = image.copy()
    cv2.polylines(out, [pts.reshape(-1, 1, 2)], isClosed=False, color=(0, 255, 0),
                  thickness=3, lineType=cv2.LINE_AA)
    for p in pts:
        cv2.circle(out, tuple(int(c) for c in p), 4, (0, 0, 255), -1, cv2.LINE_AA)
    # Principal point: where a level camera's horizon (and vanishing point) would be.
    cv2.drawMarker(out, (int(CX), int(CY)), (255, 255, 0), cv2.MARKER_CROSS, 24, 2)
    return out, uv[mask]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("segment", nargs="?", type=Path, default=DEFAULT_SEGMENT)
    parser.add_argument("--out", type=Path, default=Path("outputs/step1_straight_path.png"))
    args = parser.parse_args()

    frame = read_first_frame(args.segment / "video.hevc")
    print(f"frame: {frame.shape[1]} x {frame.shape[0]}")

    out, uv = draw_path(frame, straight_path())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), out)

    print(f"path near end (3 m):  u={uv[0, 0]:.0f}, v={uv[0, 1]:.0f}")
    print(f"path far end (30 m):  u={uv[-1, 0]:.0f}, v={uv[-1, 1]:.0f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
