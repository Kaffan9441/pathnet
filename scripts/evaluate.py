"""Step 6: compare the model with the baselines on drives it never trained on.

Usage:
    uv run python scripts/evaluate.py --run v1                  # validation drives
    uv run python scripts/evaluate.py --baselines-only          # no model needed
    uv run python scripts/evaluate.py --run v1 --final-test     # the test drives, once

The test drives can be scored once. Do it when every choice is made and nothing will change.
Writes runs/<run>/eval_<side>.json, .md and .npz.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pathnet.evaluation import claim_test_split, evaluate
from pathnet.metrics import table
from pathnet.splits import load_manifest


def markdown(report: dict) -> str:
    errors = report["errors_m"]
    names = list(next(iter(errors.values())))
    shown = [n for n in names if not n.startswith("drive")]
    parts = [f"Side: {report['side']} ({report['drives']} drives, {report['segments']} segments, "
             f"{report['examples']} examples). Average error in metres; lower is better."]
    for name in shown:
        n = next(iter(errors.values()))[name]["n"]
        parts.append(table(errors, name).replace(f"| {name} |", f"| {name} (n={n}) |", 1))
    lines = ["| points ahead | method | total | forward | sideways |", "|---|---|---|---|---|"]
    for method, ranges in report["by_distance_ahead"].items():
        lines += [f"| {r} | {method} | {v['total']:.3f} | {v['forward']:.3f} | {v['sideways']:.3f} |"
                  for r, v in ranges.items()]
    return "\n\n".join(parts + ["\n".join(lines)]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v1")
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=Path(__file__).parents[1] / "splits/chunks1-3.json")
    parser.add_argument("--every", type=int, default=4, help="score every Nth frame")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--final-test", action="store_true", help="score the test drives; works once")
    args = parser.parse_args()

    out = Path("runs") / args.run
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = None if args.baselines_only else out / "best.pt"
    if checkpoint and not checkpoint.exists():
        raise SystemExit(f"{checkpoint} not found: train first")
    side = "test" if args.final_test else "val"
    if args.final_test:
        if args.baselines_only:
            raise SystemExit("--final-test needs a trained model")
        claim_test_split(Path("runs/test_split_used.json"), args.run)

    report, raw = evaluate(load_manifest(args.split), side, args.data.expanduser(), checkpoint, args.every)
    name = "baselines_val" if args.baselines_only else f"eval_{side}"
    (out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / f"{name}.md").write_text(markdown(report))
    if checkpoint:
        np.savez(out / f"{name}.npz", **raw)
    print(markdown(report))
    print(f"saved {out / name}.json, .md")


if __name__ == "__main__":
    main()
