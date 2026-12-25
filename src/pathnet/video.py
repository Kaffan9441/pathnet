"""Reading comma2k19 video and writing MP4s."""

from pathlib import Path

import av
import numpy as np


def read_frames(segment: Path, first: int, last: int):
    """(frame number, RGB image) for first..last. A raw stream can only be read from its start."""
    with av.open(str(Path(segment) / "video.hevc"), format="hevc") as container:
        for n, frame in enumerate(container.decode(video=0)):
            if n > last:
                break
            if n >= first:
                yield n, frame.to_ndarray(format="rgb24")


class Mp4Writer:
    def __init__(self, path: Path, width: int, height: int, fps: int = 20, crf: int = 20):
        self._container = av.open(str(path), "w")
        self._stream = self._container.add_stream("libx264", rate=fps, options={"crf": str(crf), "preset": "medium"})
        self._stream.width, self._stream.height, self._stream.pix_fmt = width // 2 * 2, height // 2 * 2, "yuv420p"

    def write(self, image: np.ndarray) -> None:
        image = np.ascontiguousarray(image[:self._stream.height, :self._stream.width])
        self._container.mux(self._stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._container.mux(self._stream.encode())
        self._container.close()
