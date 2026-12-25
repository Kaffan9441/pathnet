"""Step 6: compare the model with the baselines on drives it never trained on.

Usage:
    uv run python scripts/evaluate.py --run v1                          # validation drives
    uv run python scripts/evaluate.py --run v2-newroads --also v1 \\
        --split splits/geographic.json                                  # two models, same examples
    uv run python scripts/evaluate.py --run v1 --final-test             # the test drives, once
    uv run python scripts/evaluate.py --baselines-only                  # needs poses, no video

The score in the validation report on splits/geographic.json is what decides between runs (see
docs/experiments.md). The training log only picks the best epoch within a run.

Validation reports go to runs/<run>/. The test report goes to results/ and should be committed:
once that file exists, the test side of that split cannot be scored again.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pathnet.evaluation import check_test_unused, evaluate, file_hash, markdown
from pathnet.splits import load_manifest

REPO = Path(__file__).resolve().parents[1]


def split_used_by(run: str) -> dict:
    """The split a run was trained with. Runs from before it was recorded used the first one."""
    saved = REPO / "runs" / run / "split.json"
    return load_manifest(saved if saved.exists() else REPO / "splits/chunks1-3.json")


def rule_from_validation(run: str, split: Path, checkpoint: Path) -> str:
    """Which path to pick, as decided on the validation drives with these same weights."""
    report = REPO / "runs" / run / f"eval_val_{split.stem}.json"
    if not report.exists():
        raise SystemExit(f"score the validation drives first: {report} not found")
    found = json.loads(report.read_text())
    if found["checkpoints"].get(run) != file_hash(checkpoint):
        raise SystemExit(f"{report} was made with other weights; score the validation drives again first")
    return found["better_choice_rule_here"][run]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v1")
    parser.add_argument("--also", nargs="*", default=[], help="other runs to score on the same examples")
    parser.add_argument("--epoch", type=int, help="score this epoch of --run instead of its best one")
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=REPO / "splits/chunks1-3.json")
    parser.add_argument("--every", type=int, default=4, help="score every Nth frame")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--final-test", action="store_true", help="score the test drives; works once per split")
    args = parser.parse_args()
    if args.final_test and args.baselines_only:
        raise SystemExit("--final-test needs a trained model")
    if args.final_test and args.also:
        raise SystemExit("--final-test scores one model, chosen beforehand. Comparing runs is what validation is for")

    out = REPO / "runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    runs = [] if args.baselines_only else [args.run, *args.also]
    checkpoints = {run: REPO / "runs" / run / "best.pt" for run in runs}
    if args.epoch is not None:
        if args.final_test or args.baselines_only:
            raise SystemExit("--epoch is for looking into a run on the validation drives")
        checkpoints[args.run] = out / "epochs" / f"epoch-{args.epoch:02d}.pt"
    if missing := [str(p) for p in checkpoints.values() if not p.exists()]:
        raise SystemExit(f"not found, train first: {missing}")
    side = "test" if args.final_test else "val"
    name = "baselines" if args.baselines_only else "eval"
    base = out / (f"{name}_{side}_{args.split.stem}" + (f"_epoch-{args.epoch:02d}" if args.epoch is not None else ""))
    path_choice = None
    if args.final_test:
        path_choice = {args.run: rule_from_validation(args.run, args.split, checkpoints[args.run])}
        base = REPO / "results" / f"test_{args.split.stem}"
        check_test_unused(base.with_suffix(".json"))

    report, raw = evaluate(load_manifest(args.split), side, args.data.expanduser(), checkpoints, args.every,
                           workers=args.workers, need_frames=not args.baselines_only,
                           trained_on={run: split_used_by(run) for run in runs}, path_choice=path_choice)
    report["split"] = args.split.name
    base.parent.mkdir(exist_ok=True)
    base.with_suffix(".md").write_text(markdown(report))
    base.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    for run, arrays in raw.items() if args.epoch is None else ():
        np.savez(REPO / "runs" / run / f"eval_{side}_{args.split.stem}.npz", **arrays)
    print(markdown(report))
    print(f"saved {base}.json and .md" + (": commit them now" if args.final_test else ""))


if __name__ == "__main__":
    main()
