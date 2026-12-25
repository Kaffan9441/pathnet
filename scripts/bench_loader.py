"""Measure how fast examples can be read from disk, without a model.

Usage:
    uv run python scripts/bench_loader.py [--data ~/data/comma2k19] [--workers 2 4 6 8]

Compare the result with the "examples/s" that training prints. If they are close, the disk or
CPU is the bottleneck, not the GPU. Later runs can look faster because the system keeps
recently read files in RAM, so trust the first number for a cold cache.
"""

import argparse
import time
from pathlib import Path

from pathnet.dataset import EpochSampler, PathDataset
from pathnet.splits import load_manifest
from pathnet.training import make_loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=Path(__file__).parents[1] / "splits/chunks1-3.json")
    parser.add_argument("--workers", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    start = time.time()
    data = PathDataset.from_split(args.data.expanduser(), load_manifest(args.split), "train")
    print(f"{len(data)} training examples indexed in {time.time() - start:.1f} s")
    for n, workers in enumerate(args.workers):
        sampler = EpochSampler(len(data), args.batches * args.batch_size, seed=n)  # new examples each time
        loader = iter(make_loader(data, args.batch_size, workers, sampler))
        next(loader)  # leave process start-up out of the measurement
        start, count = time.time(), 0
        for batch in loader:
            count += len(batch["path"])
        rate = count / (time.time() - start)
        print(f"{workers} workers: {rate:6.0f} examples/s  ({rate * 5 * 98304 / 1e6:.0f} MB/s)", flush=True)


if __name__ == "__main__":
    main()
