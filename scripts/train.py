"""Step 5-7: train the model.

Usage:
    uv run python scripts/train.py --run v1 [--data ~/data/comma2k19]

Stop it any time and run the same command again: it continues after the last finished
epoch. Everything goes to runs/<run>/: best.pt, last.pt (to continue from), epochs/ (the weights
after every epoch), log.jsonl and train.log.
"""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from pathnet.model import BACKBONES, ModelConfig
from pathnet.splits import load_manifest, save_manifest
from pathnet.training import TrainConfig, train

DEFAULT_SPLIT = Path(__file__).parents[1] / "splits/chunks1-3.json"


def main() -> None:
    d = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v1", help="name of the folder under runs/")
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--backbone", choices=BACKBONES, default=d.model.backbone)
    parser.add_argument("--paths", type=int, default=d.model.n_paths, help="number of candidate paths K")
    parser.add_argument("--use-speed", action="store_true", help="also give the model the measured speed (not video only)")
    parser.add_argument("--pair-gap", type=int, default=d.model.pair_gap,
                        help="show the network each frame with the one this many frames earlier (0 = off)")
    parser.add_argument("--speed-head", action="store_true", help="also learn to estimate speed (still video only)")
    parser.add_argument("--change-speed", type=float, default=d.change_speed,
                        help="share of training examples played at 0.5, 1.5 or 2 times the speed")
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--samples-per-epoch", type=int, default=d.samples_per_epoch)
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--lr", type=float, default=d.lr)
    parser.add_argument("--workers", type=int, default=d.workers)
    parser.add_argument("--flip", action="store_true", help="also train on mirrored examples")
    parser.add_argument("--augment", choices=("light", "strong"), default=d.augment, help="see augment.py")
    parser.add_argument("--average", type=float, default=d.average,
                        help="keep a running average of the weights, e.g. 0.999 (0 = off)")
    parser.add_argument("--dropout", type=float, default=d.model.dropout)
    parser.add_argument("--weight-decay", type=float, default=d.weight_decay)
    parser.add_argument("--seed", type=int, default=d.seed, help="change it to see how much results vary by luck")
    parser.add_argument("--anneal-from", type=float, default=d.anneal_from,
                        help="start the annealed winner-takes-all loss at this many metres (0 = plain)")
    args = parser.parse_args()

    out = Path("runs") / args.run
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "train.log")])
    config = TrainConfig(
        model=ModelConfig(args.backbone, args.paths, use_speed=args.use_speed, pair_gap=args.pair_gap,
                          speed_head=args.speed_head, dropout=args.dropout),
        seed=args.seed, augment=args.augment, average=args.average, weight_decay=args.weight_decay, change_speed=args.change_speed, epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch, batch_size=args.batch_size, lr=args.lr, workers=args.workers,
        anneal_from=args.anneal_from, flip=args.flip)
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    split = load_manifest(args.split)
    save_manifest(out / "split.json", split)  # so evaluation knows what this run has seen
    best = train(config, args.data.expanduser(), split, out)
    logging.info("best checkpoint: %s", best)


if __name__ == "__main__":
    main()
