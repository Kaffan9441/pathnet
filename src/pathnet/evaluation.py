"""Score the model and every baseline on one side of the split."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from pathnet.baseline import baselines
from pathnet.dataset import PathDataset
from pathnet.ego_mlp import fit_and_predict
from pathnet.live import pair_gap_of
from pathnet.metrics import MOVING, by_distance, new_road_score, path_errors, pick, slices, summarize, table
from pathnet.splits import car_of, road_overlap
from pathnet.training import load_model, make_loader, predict

CHOICES = ("most_confident", "safest")  # ways to pick one path without seeing the answer


def camera_angles(dataset: PathDataset, split: dict) -> tuple[np.ndarray, np.ndarray]:
    """(yaw, pitch) of the direction of travel for every example, from its car's calibration."""
    per_segment = [split["cars"][car_of(s.parent.name)] for s in dataset.segments]
    yaw = np.array([c["travel_yaw_deg"] for c in per_segment])
    pitch = np.array([c["travel_pitch_deg"] for c in per_segment])
    return yaw[dataset.columns["segment"]], pitch[dataset.columns["segment"]]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def check_test_unused(record: Path) -> None:
    """The test drives are scored once. The committed report is the proof that it happened."""
    if record.exists():
        raise SystemExit(f"the test side of this split was already scored: see {record}. "
                         "Choosing between models with it would make its score meaningless.")


def evaluate(split: dict, side: str, data_root: Path, checkpoints: dict[str, Path], every: int = 4,
             batch_size: int = 64, workers: int = 4, need_frames: bool = True,
             trained_on: dict[str, dict] | None = None, ego_steps: int = 3000,
             path_choice: dict[str, str] | None = None) -> tuple[dict, dict[str, dict]]:
    """Score models (by run name) and baselines on the same examples.

    Returns (report, {run: arrays for failure mining}). need_frames=False is only for scoring
    the baselines on a machine that has the recorded poses but no video. trained_on gives the
    split each run was trained with, if it is not this one.

    path_choice says, per run, which rule picks one path out of K. On validation it is left out
    and the better rule is found. On the test side it must be given: finding it there would be
    choosing with the test drives.
    """
    if side == "test" and set(path_choice or {}) != set(checkpoints):
        raise ValueError("the test side needs the path-picking rule that validation chose")
    trained_on = {run: split for run in checkpoints} | (trained_on or {})
    for run, its_split in trained_on.items():
        if leaked := set(its_split["drives"]["train"]) & set(split["drives"][side]):
            raise ValueError(f"{run} was trained on drives that are being scored: {sorted(leaked)}")
    if checkpoints and not need_frames:
        raise ValueError("models need frames")
    data = PathDataset.from_split(data_root, split, side, every, need_frames)
    known = PathDataset.from_split(data_root, split, "train", every, need_frames)
    c, k = data.columns, known.columns
    truth, moving, (yaw, pitch) = c["path"], c["speed"] >= MOVING, camera_angles(data, split)

    methods, raw, choice = {}, {}, {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run, checkpoint in checkpoints.items():
        model = load_model(checkpoint, device)
        data.pair_gap = pair_gap_of(model.config)
        paths, scores = predict(model, make_loader(data, batch_size, workers), device)
        picked = pick(paths, scores, truth)
        methods |= {f"{run}: most confident": picked["most_confident"], f"{run}: safest": picked["safest"],
                    f"{run}: best of K (needs the answer)": picked["best_of_k"]}
        if path_choice:
            choice[run] = path_choice[run]
        else:
            errors = {name: path_errors(picked[name], truth) for name in CHOICES}
            score = {name: new_road_score(e["along"][moving].mean(), e["sideways"][moving].mean()) for name, e in errors.items()}
            choice[run] = min(score, key=score.get)
        raw[run] = {"paths": paths, "scores": scores, "frame": c["frame"], "segment": c["segment"], "truth": truth,
                    "speed": c["speed"], "pitch": pitch, "segments": np.array([str(s) for s in data.segments])}
    methods |= baselines(c["speed"], c["yaw_rate"], yaw, pitch, split["typical_speed_mps"])
    methods["ego_motion_mlp"] = fit_and_predict(k["history"], k["path"], camera_angles(known, split)[0],
                                                c["history"], yaw, steps=ego_steps)

    seen = road_overlap(c["position"], k["position"][::3])
    new_road = {}
    for run, its_split in trained_on.items():
        its_road = seen
        if its_split is not split:
            used = PathDataset.from_split(data_root, its_split, "train", every, need_frames)
            its_road = road_overlap(c["position"], used.columns["position"][::3])
        raw[run]["on_known_road"] = its_road  # road this run saw in training, whatever split is scored
        new_road[run] = round(float((~its_road[moving]).mean()), 3)
    report = {
        "side": side, "drives": len(np.unique(data.drive_of())), "segments": len(data.segments),
        "examples": len(data), "moving_examples": int(moving.sum()), "scored_every_n_frames": every,
        "share_on_road_not_in_training": round(float((~seen[moving]).mean()), 3),
        "share_on_road_new_to_each_run": new_road,
        "training_segments": len(known.segments),
        "checkpoints": {run: file_hash(path) for run, path in checkpoints.items()},
        "path_choice_from_validation" if path_choice else "better_choice_rule_here": choice,
        "errors_m": summarize(methods, truth, slices(truth, c["speed"], data.drive_of(), seen)),
        "by_distance_ahead": {name: by_distance(p[moving], truth[moving]) for name, p in methods.items()},
    }
    return report, raw


def markdown(report: dict) -> str:
    errors = report["errors_m"]
    first = next(iter(errors.values()))
    new = report["share_on_road_not_in_training"]
    per_run = "".join(f" For {run} it is {share:.0%}." for run, share in
                      report["share_on_road_new_to_each_run"].items() if share != new)
    rules = report.get("path_choice_from_validation") or report["better_choice_rule_here"]
    headline = "".join(f" {run}: {rule.replace('_', ' ')}." for run, rule in rules.items())
    parts = [f"{report['side']}: {report['drives']} drives, {report['examples']} examples "
             f"({report['moving_examples']} moving). Average error in metres; lower is better.\n\n"
             f"**{new:.0%} of the moving examples are on road outside this split's training set.**{per_run} Baselines with "
             "\"known_speed\" and ego_motion_mlp are given the measured speed; the video model is not."
             + (f" Path to quote, chosen on validation:{headline}" if headline else "")]
    parts += [table(errors, name).replace(f"| {name} |", f"| {name} (n={first[name]['n']}) |", 1)
              for name in first if not name.startswith("drive")]
    lines = ["| points ahead | method | total | forward | sideways |", "|---|---|---|---|---|"]
    for method, ranges in report["by_distance_ahead"].items():
        lines += [f"| {r} | {method} | {v['total']:.3f} | {v['forward']:.3f} | {v['sideways']:.3f} |"
                  for r, v in ranges.items()]
    return "\n\n".join(parts + ["\n".join(lines)]) + "\n"
