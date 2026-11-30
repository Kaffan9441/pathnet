"""Preprocessing cache: decode each segment's video once, keep a small road band.

Each frame (1164 x 874) is cropped to a 1024 x 512 band around the road and
horizon, shrunk 4x to 256 x 128, and stored as RGB uint8 in
`frames_256x128.npy` (N x 128 x 256 x 3) next to the segment.
"""

import logging
import os
from pathlib import Path
from typing import Iterable, Iterator

import av
import cv2
import numpy as np

from pathnet.geometry import IMAGE_H, IMAGE_W

log = logging.getLogger(__name__)

# The one place the crop is defined (also documented in docs/build-steps.md, Step 3A).
CROP_TOP, CROP_BOTTOM = 200, 712  # rows kept; horizon is near v = 380
CROP_LEFT, CROP_RIGHT = 70, 1094  # columns kept; centred on cx = 582
OUT_W, OUT_H = 256, 128  # 4x smaller in each direction
SCALE = (CROP_RIGHT - CROP_LEFT) / OUT_W  # 4.0 full-image pixels per cached pixel
CACHE_NAME = f"frames_{OUT_W}x{OUT_H}.npy"

assert (CROP_BOTTOM - CROP_TOP) / OUT_H == SCALE, "crop and output must have the same aspect"


def crop_resize(frame: np.ndarray) -> np.ndarray:
    """Full RGB frame (874 x 1164 x 3, uint8) -> road band (128 x 256 x 3, uint8)."""
    if frame.shape != (IMAGE_H, IMAGE_W, 3):
        raise ValueError(f"expected a {IMAGE_H} x {IMAGE_W} x 3 frame, got {frame.shape}")
    band = frame[CROP_TOP:CROP_BOTTOM, CROP_LEFT:CROP_RIGHT]
    # INTER_AREA averages each 4x4 block: the right choice when shrinking (no shimmer).
    return cv2.resize(band, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


def full_to_crop(uv: np.ndarray) -> np.ndarray:
    """Full-image pixel coordinates (N x 2, u then v) -> cached-image coordinates."""
    uv = np.asarray(uv, dtype=np.float64)
    return (uv - [CROP_LEFT, CROP_TOP]) / SCALE


def _expected_frames(segment_dir: Path) -> int:
    return len(np.load(segment_dir / "global_pose" / "frame_times"))


def cache_is_valid(segment_dir) -> bool:
    """True if the cache exists, memory-maps cleanly, and has the right shape and dtype."""
    segment_dir = Path(segment_dir)
    path = segment_dir / CACHE_NAME
    if not path.exists():
        return False
    try:
        cache = np.load(path, mmap_mode="r")
    except Exception:  # truncated or not an .npy at all
        return False
    expected = (_expected_frames(segment_dir), OUT_H, OUT_W, 3)
    return cache.dtype == np.uint8 and cache.shape == expected


def decode_frames(video_path: Path) -> Iterator[np.ndarray]:
    """Yield every frame of a raw HEVC file as RGB uint8."""
    with av.open(str(video_path), format="hevc") as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def preprocess_segment(segment_dir, frame_source: Iterable[np.ndarray] | None = None) -> str:
    """Build the cache for one segment.

    Returns "exists" (already valid, nothing done), "done", or "skipped: <reason>".
    `frame_source` is for tests; by default frames are decoded from video.hevc.
    """
    segment_dir = Path(segment_dir)
    if cache_is_valid(segment_dir):
        return "exists"

    n_expected = _expected_frames(segment_dir)
    if frame_source is None:
        frame_source = decode_frames(segment_dir / "video.hevc")

    final = segment_dir / CACHE_NAME
    tmp = segment_dir / (CACHE_NAME + ".tmp")
    # Write straight to disk as frames arrive, so a whole segment is never held in RAM.
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n_expected, OUT_H, OUT_W, 3))
    n = 0
    try:
        for frame in frame_source:
            if n == n_expected:
                n += 1  # one too many is enough to know the counts disagree
                break
            out[n] = crop_resize(frame)
            n += 1
        out.flush()
    finally:
        del out
        if n != n_expected:
            tmp.unlink(missing_ok=True)

    if n != n_expected:
        decoded = f"more than {n_expected}" if n > n_expected else str(n)
        reason = f"skipped: frame count: decoded {decoded} frames, frame_times has {n_expected}"
        log.warning("%s: %s", segment_dir, reason)
        return reason

    os.replace(tmp, final)  # atomic: the cache appears only once it is complete
    return "done"
