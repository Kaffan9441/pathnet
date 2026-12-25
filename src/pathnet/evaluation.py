"""Score the model and every baseline on one side of the split."""

import json
from pathlib import Path

import numpy as np
import torch

from pathnet.baseline import baselines
from pathnet.dataset import PathDataset
from pathnet.ego_mlp import fit_and_predict
from pathnet.metrics import MOVING, by_distance, pick, slices, summarize
from pathnet.splits import car_of, road_overlap
from pathnet.training import load_model, make_loader, predict


def camera_angles(dataset: PathDataset, split: dict) -> tuple[np.ndarray, np.ndarray]:
    """(yaw, pitch) of the direction of travel for every example, from its car's calibration."""
    per_segment = [split["cars"][car_of(s.parent.name)] for s in dataset.segments]
    yaw = np.array([c["travel_yaw_deg"] for c in per_segment])
    pitch = np.array([c["travel_pitch_deg"] for c in per_segment])
    return yaw[dataset.columns["segment"]], pitch[dataset.columns["segment"]]


def claim_test_split(ledger: Path, run: str) -> None:
    """Allow the test split to be scored once, ever, and write down that it happened."""
    if ledger.exists():
        raise SystemExit(f"the test split was already used ({ledger}: {ledger.read_text().strip()}). "
                         "Choosing between models with it would make its score meaningless.")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"run": run}) + "\n")


def evaluate(split: dict, side: str, data_root: Path, checkpoint: Path | None, every: int = 4,
             batch_size: int = 64, workers: int = 4) -> tuple[dict, dict[str, np.ndarray]]:
    """Returns (report, raw arrays for failure mining)."""
    # Baselines use the same cached segments as the model, so both are scored on the same examples.
    data = PathDataset.from_split(data_root, split, side, every)
    known = PathDataset.from_split(data_root, split, "train", every)
    c, k = data.columns, known.columns
    truth, (yaw, pitch) = c["path"], camera_angles(data, split)

    methods = baselines(c["speed"], c["yaw_rate"], yaw, pitch, split["typical_speed_mps"])
    methods["ego_motion_mlp"] = fit_and_predict(k["history"], k["path"], camera_angles(known, split)[0],
                                                c["history"], yaw)
    raw = {"frame": c["frame"], "segment": c["segment"], "speed": c["speed"], "truth": truth, "pitch": pitch,
           "segments": np.array([str(s) for s in data.segments])}
    if checkpoint is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(checkpoint, device)
        raw["paths"], raw["scores"] = predict(model, make_loader(data, batch_size, workers), device)
        chosen = pick(raw["paths"], raw["scores"], truth)
        methods = {"model, most confident path": chosen["most_confident"], "model, safest path": chosen["safest"],
                   "model, best of K (needs the answer)": chosen["best_of_k"]} | methods

    seen = road_overlap(c["position"], k["position"][::3])
    moving = c["speed"] >= MOVING
    report = {
        "side": side, "drives": len(split["drives"][side]), "segments": len(data.segments), "examples": len(data),
        "training_segments": len(known.segments),
        "errors_m": summarize(methods, truth, slices(truth, c["speed"], data.drive_of(), seen)),
        "by_distance_ahead": {name: by_distance(p[moving], truth[moving]) for name, p in methods.items()},
    }
    return report, raw
