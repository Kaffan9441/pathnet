"""PyTorch dataset over the cached frames.

Frames stay on disk and are memory-mapped, because the full cache (~69 GB) is far bigger than
RAM. One example reads five 98 KB frames from the disk (or from the system's file cache).
"""

import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from pathnet.preprocess import CACHE_NAME, cache_is_valid
from pathnet.samples import HISTORY, find_segments, segment_samples
from pathnet.splits import in_area

log = logging.getLogger(__name__)
MAX_OPEN = 64  # memory-mapped files each loader process keeps open
FIELDS = ("path", "speed", "yaw_rate")


class PathDataset(Dataset):
    """Examples from the given drives: five frames in, the car's true path out."""

    def __init__(self, data_root: Path, drives: list[str], every: int = 1, need_frames: bool = True,
                 areas: dict | None = None, side: str = "train"):
        wanted = set(drives)
        self.segments: list[Path] = []
        columns: dict[str, list] = {k: [] for k in ("segment", "frame", "position", "history", *FIELDS)}
        no_cache = 0
        for seg in find_segments(data_root):
            if seg.parent.name not in wanted:
                continue
            if need_frames and not cache_is_valid(seg):
                no_cache += 1
                continue
            samples = segment_samples(seg)
            keep = (samples["frame"] % every == 0) & in_area(samples["position"], areas, side)
            if not keep.any():
                continue
            for k in ("frame", "position", "history", *FIELDS):
                columns[k].append(samples[k][keep])
            columns["segment"].append(np.full(int(keep.sum()), len(self.segments), dtype=np.int32))
            self.segments.append(seg)
        if not self.segments:
            raise FileNotFoundError(f"no cached segments for these drives under {data_root}")
        found = {s.parent.name for s in self.segments}
        if absent := wanted - found:
            log.warning("%d of %d drives have nothing to use here (not downloaded, not cached, or outside "
                        "this side's roads): %s", len(absent), len(wanted), ", ".join(sorted(absent)[:5]))
        if no_cache:
            log.warning("%d segments have no valid cache and are left out", no_cache)
        self.columns = {k: np.concatenate(v) for k, v in columns.items()}
        self._open: OrderedDict[int, np.ndarray] = OrderedDict()  # filled separately in each loader process

    @classmethod
    def from_split(cls, data_root: Path, split: dict, side: str, every: int = 1, need_frames: bool = True):
        """The examples on one side of a split file."""
        return cls(data_root, split["drives"][side], every, need_frames, split.get("areas"), side)

    def __len__(self) -> int:
        return len(self.columns["frame"])

    def frames(self, i: int) -> np.ndarray:
        """The five input frames of example i, oldest first: 5 x 128 x 256 x 3, uint8 RGB."""
        seg = int(self.columns["segment"][i])
        if seg not in self._open:
            self._open[seg] = np.load(self.segments[seg] / CACHE_NAME, mmap_mode="r")
            if len(self._open) > MAX_OPEN:
                self._open.popitem(last=False)  # close the one unused for longest
        self._open.move_to_end(seg)
        now = int(self.columns["frame"][i])
        return np.stack([self._open[seg][now - back] for back in HISTORY])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = {k: torch.as_tensor(self.columns[k][i]) for k in FIELDS}
        return item | {"frames": torch.from_numpy(self.frames(i)), "index": torch.tensor(i)}

    def drive_of(self) -> np.ndarray:
        """Drive name of every example."""
        names = np.array([s.parent.name for s in self.segments])
        return names[self.columns["segment"]]


class EpochSampler(Sampler[int]):
    """A fixed number of random examples per epoch, different each epoch, the same on every rerun.

    Neighbouring frames are nearly identical, so an "epoch" is a random slice of the data
    rather than all of it. Slices do not repeat an example until all have been used.
    """

    def __init__(self, n_examples: int, per_epoch: int, seed: int = 0):
        self.n, self.per_epoch, self.seed, self.epoch = n_examples, min(per_epoch, n_examples), seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.per_epoch

    def __iter__(self):
        slices = self.n // self.per_epoch
        order = np.random.default_rng([self.seed, self.epoch // slices]).permutation(self.n)
        start = (self.epoch % slices) * self.per_epoch
        yield from order[start:start + self.per_epoch].tolist()
