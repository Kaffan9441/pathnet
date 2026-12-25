"""Sanity check: can the model memorise a handful of examples?

Usage:
    uv run python scripts/overfit.py [--data ~/data/comma2k19] [--examples 16] [--steps 200]

If it cannot, something is broken (labels, loss or gradients) and a long run would be wasted.
The error here says nothing about how good the model is on roads it has not seen.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from pathnet.dataset import PathDataset
from pathnet.metrics import path_errors, pick
from pathnet.model import PathNet
from pathnet.splits import load_manifest
from pathnet.training import seed_everything, step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=Path(__file__).parents[1] / "splits/chunks1-3.json")
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    seed_everything(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = PathDataset.from_split(args.data.expanduser(), load_manifest(args.split), "train")
    chosen = np.linspace(0, len(data) - 1, args.examples).astype(int)
    batch = default_collate([data[int(i)] for i in chosen])
    truth = batch["path"].numpy()

    model = PathNet()
    model.set_path_stats(torch.from_numpy(data.columns["path"]))
    model.to(device, memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    def error() -> float:
        # Stay in train mode: with one fixed batch, BatchNorm's running averages mean nothing.
        with torch.no_grad():
            paths, scores = model(batch["frames"].to(device))
        return path_errors(pick(paths.cpu().numpy(), scores.cpu().numpy(), truth)["most_confident"], truth)["ade"].mean()

    first = error()
    for i in range(args.steps):
        parts = step(model, scaler, batch, device, args.examples, augment=False)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if (i + 1) % 10 == 0:
            print(f"step {i + 1:4d}  loss {float(parts['loss']):.4f}", flush=True)
    last = error()
    print(f"average error on the {args.examples} memorised examples: {first:.2f} m -> {last:.2f} m")
    raise SystemExit(0 if last < 0.1 * first else "did not memorise them: do not start a long run")


if __name__ == "__main__":
    main()
