"""PyTorch dataset over the cached frames.

Frames stay on disk and are memory-mapped, because the full cache (~69 GB) is far bigger than
RAM. One example reads five 98 KB frames from the disk (or from the system's file cache), or
five close pairs when the model compares neighbouring frames.
"""

import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from pathnet.labels import FPS, HORIZON_S, N_POINTS, future_path
from pathnet.preprocess import CACHE_NAME, cache_is_valid
from pathnet.samples import FUTURE, HISTORY, MAX_PAIR_GAP, MAX_TIME_ERROR, find_segments, segment_samples
from pathnet.splits import in_area

log = logging.getLogger(__name__)
MAX_OPEN = 64  # memory-mapped files each loader process keeps open
FIELDS = ("path", "speed", "yaw_rate")
PLAYBACK_RATES = (0.5, 1.5, 2.0)  # with an even pair_gap, every step is a whole number of frames
MAX_PLAYED_SPEED = 45.0  # m/s; do not invent speeds no car in the data comes near


class PathDataset(Dataset):
    """Examples from the given drives: five frames in, the car's true path out.

    pair_gap > 0 adds, to each of the five, the frame that many frames earlier (6 channels).

    change_speed is the share of examples played at another speed (training only). A clip played
    twice as fast looks like driving the same road twice as fast, and the label is read from the
    poses at the same rate. Without this the network can learn "a road like this means 30 m/s"
    from the scenery, which fails on a new drive. With it, only motion gives the speed away.
    """

    def __init__(self, data_root: Path, drives: list[str], every: int = 1, need_frames: bool = True,
                 areas: dict | None = None, side: str = "train", pair_gap: int = 0, change_speed: float = 0.0,
                 seed: int = 0):
        if not 0 <= pair_gap <= MAX_PAIR_GAP:
            raise ValueError(f"pair_gap can be 0 to {MAX_PAIR_GAP}; examples are not checked for more past than that")
        if change_speed and pair_gap % 2:
            raise ValueError("changing the playback speed needs an even pair_gap, because half speed halves it")
        self.pair_gap, self.change_speed, self.seed = pair_gap, change_speed, seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()  # seen by the loader's processes too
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
        self._poses = [_load_poses(s) for s in self.segments] if change_speed else []

    @classmethod
    def from_split(cls, data_root: Path, split: dict, side: str, every: int = 1, need_frames: bool = True,
                   **options):
        """The examples on one side of a split file."""
        return cls(data_root, split["drives"][side], every, need_frames, split.get("areas"), side, **options)

    def __len__(self) -> int:
        return len(self.columns["frame"])

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(epoch)

    def rate_of(self, i: int) -> float:
        """Playback speed of example i in this epoch. Depends on nothing else, so a resumed run repeats it."""
        rng = np.random.default_rng([self.seed, int(self._epoch), i])
        return float(rng.choice(PLAYBACK_RATES)) if rng.random() < self.change_speed else 1.0

    def frames(self, i: int, rate: float = 1.0) -> np.ndarray:
        """The five inputs of example i, oldest first: 5 x 128 x 256 x 3 (6 with pairs), uint8 RGB."""
        seg = int(self.columns["segment"][i])
        if seg not in self._open:
            self._open[seg] = np.load(self.segments[seg] / CACHE_NAME, mmap_mode="r")
            if len(self._open) > MAX_OPEN:
                self._open.popitem(last=False)  # close the one unused for longest
        self._open.move_to_end(seg)
        video, now = self._open[seg], int(self.columns["frame"][i])
        steps = [now - int(back * rate) for back in HISTORY]
        if not self.pair_gap:
            return np.stack([video[t] for t in steps])
        gap = int(self.pair_gap * rate)
        return np.stack([np.concatenate([video[t], video[t - gap]], axis=-1) for t in steps])

    def path_at_rate(self, i: int, rate: float) -> np.ndarray | None:
        """True path of example i with its clip played at `rate`, or None if this clip can't give one."""
        positions, orientations, times = self._poses[int(self.columns["segment"][i])]
        now, past, future = int(self.columns["frame"][i]), int((max(HISTORY) + self.pair_gap) * rate), int(FUTURE * rate)
        if self.columns["speed"][i] * rate > MAX_PLAYED_SPEED or now < past or now + future >= len(times):
            return None
        span = times[[now, now + future]] - times[[now - past, now]]
        if np.abs(span - np.array([past, future]) / FPS).max() > MAX_TIME_ERROR:  # dropped frames
            return None
        return future_path(positions, orientations, now, HORIZON_S * rate, N_POINTS)[:, :2].astype(np.float32)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item, rate = {k: torch.as_tensor(self.columns[k][i]) for k in FIELDS}, 1.0
        if self.change_speed and (wanted := self.rate_of(i)) != 1.0:
            path = self.path_at_rate(i, wanted)
            if path is not None:
                rate = wanted
                item = {"path": torch.from_numpy(path), "speed": item["speed"] * rate, "yaw_rate": item["yaw_rate"] * rate}
        return item | {"frames": torch.from_numpy(self.frames(i, rate)), "index": torch.tensor(i)}

    def drive_of(self) -> np.ndarray:
        """Drive name of every example."""
        names = np.array([s.parent.name for s in self.segments])
        return names[self.columns["segment"]]


def _load_poses(segment: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(np.load(segment / "global_pose" / f"frame_{k}") for k in ("positions", "orientations", "times"))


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
