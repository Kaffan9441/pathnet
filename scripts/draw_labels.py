"""Step 2: draw the true future path (labels from poses) on real comma2k19 frames.

Usage:
    uv run python scripts/draw_labels.py [CHUNK_DIR] [--out-dir outputs]

Labels every segment in CHUNK_DIR (saving labels.npz next to each), picks the
curviest segment plus a typical and a straight one, and draws the next 3 s
(green) on 3 frames of each. Also estimates the camera's mounting angles.
"""

import argparse
from pathlib import Path

import av
import cv2
import numpy as np

from pathnet.geometry import CAMERA_HEIGHT, CX, device_to_camera, project
from pathnet.labels import segment_labels
from pathnet.samples import usable_frames

DEFAULT_CHUNK = Path.home() / "data/comma2k19/Chunk_1"
MIN_SPEED = 5.0  # m/s; slower frames have paths too short to see


def read_frames(video_path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode the video up to the last wanted frame; return those frames as BGR."""
    out = {}
    with av.open(str(video_path), format="hevc") as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                out[idx] = frame.to_ndarray(format="bgr24")
            if idx >= max(wanted):
                break
    return out


def draw(image, path, text):
    road = path + np.array([0.0, 0.0, CAMERA_HEIGHT])  # camera path -> road under it
    uv, mask = project(device_to_camera(road))
    pts = np.round(uv[mask]).astype(np.int32)
    out = image.copy()
    cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, (0, 255, 0), 4, cv2.LINE_AA)
    for p in pts[4::5]:  # a dot every 0.5 s
        cv2.circle(out, tuple(int(c) for c in p), 5, (0, 160, 0), -1, cv2.LINE_AA)
    cv2.line(out, (int(CX), out.shape[0] - 60), (int(CX), out.shape[0]), (255, 255, 0), 2)
    cv2.putText(out, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out, uv[mask]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chunk", nargs="?", type=Path, default=DEFAULT_CHUNK)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    segments = sorted(p.parent for p in args.chunk.glob("*/*/global_pose"))
    print(f"labelling {len(segments)} segments...")
    labels = {}
    for seg in segments:
        frames, paths = segment_labels(seg)
        # Where the video has dropped frames, "3 s later" is really later and the path too long.
        good = usable_frames(np.load(seg / "global_pose" / "frame_times"))
        if len(good):
            labels[seg] = frames[good], paths[good]

    # How far sideways the car is after 3 s, per segment (moving frames only).
    def speed(paths):  # m/s, from the first 0.5 s of each path
        return np.linalg.norm(paths[:, 4], axis=1) / 0.5

    lateral = {}
    for seg, (_, paths) in labels.items():
        moving = speed(paths) > MIN_SPEED
        lateral[seg] = np.abs(paths[moving, -1, 1]).max() if moving.any() else 0.0
    ranked = sorted((s for s in labels if lateral[s] > 0), key=lambda s: lateral[s])
    picks = {"curve": ranked[-1], "typical": ranked[len(ranked) // 2], "straight": ranked[0]}

    # Camera mounting estimate: direction of the first 0.5 s of motion, in the camera's view,
    # over all moving, nearly straight frames (yaw: left/right turn, pitch: up/down tilt).
    near = np.concatenate([
        p[(speed(p) > MIN_SPEED) & (np.abs(p[:, -1, 1]) < 0.5), 4] for _, p in labels.values()
    ])
    yaw = np.degrees(np.median(np.arctan2(near[:, 1], near[:, 0])))
    pitch = np.degrees(np.median(np.arctan2(-near[:, 2], near[:, 0])))
    print(f"\nmotion direction seen by camera over {len(near)} straight frames:")
    print(f"  yaw   {yaw:+.2f} deg (+ = motion appears to the right)")
    print(f"  pitch {pitch:+.2f} deg (+ = motion appears to go upward)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for name, seg in picks.items():
        frames, paths = labels[seg]
        moving = np.flatnonzero(speed(paths) > MIN_SPEED)
        if name == "curve":
            peak = moving[np.argmax(np.abs(paths[moving, -1, 1]))]
            chosen = [max(peak - 40, moving[0]), peak, min(peak + 20, moving[-1])]
        else:
            chosen = list(moving[np.linspace(0, len(moving) - 1, 5).astype(int)[1:4]])
        images = read_frames(seg / "video.hevc", {int(frames[c]) for c in chosen})
        print(f"\n{name}: {seg.parent.name}/{seg.name}  (max sideways after 3 s: {lateral[seg]:.1f} m)")
        for i in chosen:
            path, frame = paths[i], int(frames[i])
            text = f"{name}  frame {frame}  {speed(paths)[i]*3.6:.0f} km/h  3 s: {path[-1,1]:+.1f} m right"
            out, uv = draw(images[frame], path, text)
            fname = args.out_dir / f"step2_{name}_f{frame:04d}.png"
            cv2.imwrite(str(fname), out)
            tiles.append(cv2.resize(out, (582, 437)))
            print(f"  frame {frame:4d}: start u={uv[0,0]:6.1f} ({uv[0,0]-CX:+.1f} px from centre column), "
                  f"3 s end {path[-1,0]:.0f} m ahead {path[-1,1]:+.1f} m right -> {fname}")

    grid = np.vstack([np.hstack(tiles[r * 3:(r + 1) * 3]) for r in range(3)])
    cv2.imwrite(str(args.out_dir / "step2_grid.png"), grid)
    print(f"\nsaved {args.out_dir / 'step2_grid.png'}")


if __name__ == "__main__":
    main()
