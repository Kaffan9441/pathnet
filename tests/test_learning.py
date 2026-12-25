"""Model, loss, dataset and training loop, on made-up data."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import pathnet.training as training
from pathnet.dataset import EpochSampler, PathDataset
from pathnet.evaluation import evaluate, file_hash, markdown
from pathnet.loss import path_loss
from pathnet.model import BACKBONES, ModelConfig, PathNet
from pathnet.preprocess import CACHE_NAME, OUT_H, OUT_W
from pathnet.samples import HISTORY
from pathnet.training import TrainConfig, load_model, temperature_at

ONES = torch.ones(30, 2)


def make_segment(root, drive, name="0", n=120, speed=10.0):
    """A fake cached segment. Pixel value = frame number, so the loader's choice can be read back."""
    seg = root / "Chunk_9" / drive / name
    (seg / "global_pose").mkdir(parents=True)
    positions = np.stack([np.arange(n) * speed / 20, np.zeros(n), np.zeros(n)], axis=1)
    for file, arr in [("frame_times", np.arange(n) / 20), ("frame_positions", positions),
                      ("frame_orientations", np.tile([1.0, 0, 0, 0], (n, 1)))]:
        with open(seg / "global_pose" / file, "wb") as f:
            np.save(f, arr)
    frames = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, OUT_H, OUT_W, 3))
    np.save(seg / CACHE_NAME, frames)
    return seg


# --- dataset -------------------------------------------------------------------

def test_example_has_the_right_frames_in_the_right_order(tmp_path):
    make_segment(tmp_path, "car|a")
    data = PathDataset(tmp_path, ["car|a"])
    assert len(data) == 120 - 78
    item = data[10]
    now = int(data.columns["frame"][10])
    assert item["frames"][:, 0, 0, 0].tolist() == [now - h for h in HISTORY]
    assert item["frames"].dtype == torch.uint8 and item["path"].shape == (30, 2)
    np.testing.assert_allclose(item["path"][:, 0], np.arange(1, 31), atol=1e-4)


def test_only_the_requested_drives_are_loaded(tmp_path):
    make_segment(tmp_path, "car|a")
    make_segment(tmp_path, "car|b")
    data = PathDataset(tmp_path, ["car|b"], every=4)
    assert set(data.drive_of()) == {"car|b"} and (data.columns["frame"] % 4 == 0).all()
    with pytest.raises(FileNotFoundError):
        PathDataset(tmp_path, ["car|missing"])


def test_uncached_segments_are_left_out(tmp_path):
    make_segment(tmp_path, "car|a", "0")
    (make_segment(tmp_path, "car|a", "1") / CACHE_NAME).unlink()
    assert len(PathDataset(tmp_path, ["car|a"]).segments) == 1


def test_open_files_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr("pathnet.dataset.MAX_OPEN", 2)
    for name in "012":
        make_segment(tmp_path, "car|a", name)
    data = PathDataset(tmp_path, ["car|a"])
    for i in (0, 50, 100, 1):  # segments 0, 1, 2, 0
        assert data.frames(i)[-1, 0, 0, 0] == data.columns["frame"][i]
        assert len(data._open) <= 2
    assert list(data._open) == [2, 0]


def test_epoch_sampler_covers_everything_then_reshuffles():
    sampler = EpochSampler(10, 4)
    epochs = []
    for e in range(3):
        sampler.set_epoch(e)
        epochs.append(list(sampler))
    assert not set(epochs[0]) & set(epochs[1])  # no repeats until the data runs out
    assert set(epochs[2]) != set(epochs[0])
    sampler.set_epoch(1)
    assert list(sampler) == epochs[1]  # a resumed run sees the same examples


# --- loss ----------------------------------------------------------------------

def test_only_the_closest_path_is_corrected():
    truth = torch.zeros(1, 30, 2)
    paths = torch.stack([torch.full((30, 2), 1.0), torch.full((30, 2), 5.0)])[None].requires_grad_()
    loss, _ = path_loss(paths, torch.zeros(1, 2), truth, ONES, share_others=0.0)
    loss.backward()
    assert paths.grad[0, 0].abs().sum() > 0 and paths.grad[0, 1].abs().sum() == 0


def test_scores_are_pushed_towards_the_winner():
    truth = torch.zeros(1, 30, 2)
    paths = torch.stack([torch.full((30, 2), 5.0), torch.zeros(30, 2)])[None]
    scores = torch.zeros(1, 2, requires_grad=True)
    path_loss(paths, scores, truth, ONES)[0].backward()
    assert scores.grad[0, 1] < 0 < scores.grad[0, 0]


def test_loss_works_with_a_single_path():
    loss, _ = path_loss(torch.ones(2, 1, 30, 2), torch.zeros(2, 1), torch.zeros(2, 30, 2), ONES)
    assert torch.isfinite(loss) and loss > 0


def test_annealed_loss_shares_the_correction_then_becomes_winner_takes_all():
    truth = torch.zeros(1, 30, 2)
    paths = torch.stack([torch.full((30, 2), 1.0), torch.full((30, 2), 2.0)])[None].requires_grad_()

    def share_of_loser(temperature):
        loss, _ = path_loss(paths, torch.zeros(1, 2), truth, ONES, temperature=temperature)
        grad = torch.autograd.grad(loss, paths)[0].abs().sum(dim=(0, 2, 3))
        return float(grad[1] / grad.sum())

    assert share_of_loser(100.0) == pytest.approx(0.5, abs=0.01)
    assert share_of_loser(0.05) < 1e-3
    assert [temperature_at(p, 5.0) for p in (0.0, 0.5, 1.0)] == [5.0, 0.0, 0.0]
    assert temperature_at(0.25, 0.0) == 0.0  # off by default


def test_wins_are_counted_per_path():
    truth = torch.zeros(3, 30, 2)
    paths = torch.stack([torch.full((30, 2), 9.0), torch.zeros(30, 2)]).expand(3, 2, 30, 2)
    assert path_loss(paths, torch.zeros(3, 2), truth, ONES)[1]["wins"].tolist() == [0, 3]


# --- model ---------------------------------------------------------------------

@pytest.mark.parametrize("backbone", ["efficientnet_b0", "regnet_y_400mf"])
def test_model_shapes(backbone):
    model = PathNet(ModelConfig(backbone, n_paths=3), pretrained=False).eval()
    frames = torch.randint(0, 255, (2, 5, OUT_H, OUT_W, 3), dtype=torch.uint8)
    paths, scores = model(frames)
    assert paths.shape == (2, 3, 30, 2) and scores.shape == (2, 3)


def test_model_can_tell_the_order_of_frames():
    head = PathNet(pretrained=False).head
    features = torch.randn(1, 5, 256)
    assert not torch.allclose(head(features)[0], head(features.flip(1))[0])


def test_paths_start_apart_and_near_the_training_average():
    model = PathNet(pretrained=False).eval()
    truth = torch.randn(100, 30, 2) + torch.arange(1, 31)[None, :, None]
    model.set_path_stats(truth)
    paths, _ = model(torch.zeros(1, 5, OUT_H, OUT_W, 3, dtype=torch.uint8))
    ends = paths[0, :, -1, 0]
    assert (ends.diff() > 0).all() and (ends - truth[:, -1, 0].mean()).abs().max() < 3


def test_speed_input_changes_the_answer():
    model = PathNet(ModelConfig(use_speed=True), pretrained=False).eval()
    frames = torch.zeros(1, 5, OUT_H, OUT_W, 3, dtype=torch.uint8)
    assert not torch.allclose(model(frames, torch.tensor([5.0]))[0], model(frames, torch.tensor([30.0]))[0])


# --- training loop --------------------------------------------------------------

@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Two fake drives, a tiny backbone, and a function that trains on them (and may crash)."""
    for drive in ("car|a", "car|b"):
        make_segment(tmp_path, drive)
    monkeypatch.setitem(BACKBONES, "efficientnet_b0", (_tiny_backbone, None, 1280))
    split = {"drives": {"train": ["car|a"], "val": ["car|b"]}}

    def run(name, crash_in_epoch=None, **changes):
        settings = {"epochs": 3, "samples_per_epoch": 8, "batch_size": 4, "workers": 0} | changes
        config, real, calls = TrainConfig(**settings), training.validate, []

        def validate(*args):
            calls.append(1)
            if crash_in_epoch is not None and len(calls) == crash_in_epoch + 1:
                raise KeyboardInterrupt
            return real(*args)

        monkeypatch.setattr(training, "validate", validate)
        try:
            return training.train(config, tmp_path, split, tmp_path / name)
        finally:
            monkeypatch.setattr(training, "validate", real)

    run.root = tmp_path
    return run


def test_stopping_and_rerunning_gives_exactly_the_same_model(tiny):
    tiny("whole")
    with pytest.raises(KeyboardInterrupt):
        tiny("stopped", crash_in_epoch=1)
    tiny("stopped")  # same command again
    a, b = (torch.load(tiny.root / n / "last.pt", weights_only=True) for n in ("whole", "stopped"))
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k  # weights and BatchNorm averages
    epochs = [json.loads(line)["epoch"] for line in (tiny.root / "stopped/log.jsonl").read_text().splitlines()]
    assert epochs == [0, 1, 2]


def test_resuming_with_other_settings_is_refused(tiny):
    best = tiny("run")
    assert load_model(best).config == ModelConfig()
    with pytest.raises(ValueError, match="other settings"):
        tiny("run", epochs=9)


def test_checkpoints_from_before_new_options_still_resume(tiny):
    with pytest.raises(KeyboardInterrupt):
        tiny("old", crash_in_epoch=1)
    path = tiny.root / "old/last.pt"
    state = torch.load(path, weights_only=True)
    del state["random_state"]
    settings = json.loads(state["train_config"])
    del settings["flip"]
    torch.save(state | {"train_config": json.dumps(settings)}, path)
    tiny("old")
    assert torch.load(path, weights_only=True)["epoch"] == 2


def test_mirroring_flips_image_and_path_together():
    torch.manual_seed(0)
    frames = torch.zeros(64, 5, 4, 6, 3)
    frames[:, :, :, 0] = 1.0  # bright left edge
    path = torch.ones(64, 30, 2)
    out, mirrored = training.mirror_half(frames, path)
    flipped = out[:, 0, 0, -1, 0] == 1.0
    assert 10 < flipped.sum() < 54
    assert torch.equal(mirrored[:, 0, 1] == -1.0, flipped) and (mirrored[..., 0] == 1.0).all()


def test_speed_watch_warns_on_a_sharp_drop_only():
    watch = training.SpeedWatch()
    assert [watch.update(r) for r in (50, 200, 150, 60, 190)] == [False, False, False, True, False]


def test_evaluation_scores_model_and_baselines_on_the_same_examples(tiny):
    best = tiny("run", epochs=1)
    split = {"drives": {"train": ["car|a"], "val": ["car|b"]}, "typical_speed_mps": 10.0,
             "cars": {"car": {"travel_yaw_deg": 0.0, "travel_pitch_deg": 0.0}}}
    report, raw = evaluate(split, "val", tiny.root, {"run": best}, every=4, workers=0, ego_steps=20)
    moving = {method: rows["all moving"]["n"] for method, rows in report["errors_m"].items()}
    assert set(moving.values()) == {report["moving_examples"]} and len(moving) == 7
    assert report["errors_m"]["straight_known_speed"]["all moving"]["ade"] < 0.01  # the fake car goes straight
    assert report["share_on_road_not_in_training"] == 0.0  # both fake drives use the same road
    assert len(raw["run"]["paths"]) == report["examples"]
    assert "0% of the moving examples" in markdown(report)
    row = report["errors_m"]["run: most confident"]["all moving"]
    assert row["score"] == pytest.approx((row["along"] * row["sideways"]) ** 0.5, abs=0.002)


def test_the_test_side_uses_the_rule_validation_chose(tiny, tmp_path, monkeypatch):
    best = tiny("run", epochs=1)
    split = {"drives": {"train": ["car|a"], "val": [], "test": ["car|b"]}, "typical_speed_mps": 10.0,
             "cars": {"car": {"travel_yaw_deg": 0.0, "travel_pitch_deg": 0.0}}}
    options = {"every": 4, "workers": 0, "ego_steps": 20}
    with pytest.raises(ValueError, match="validation chose"):
        evaluate(split, "test", tiny.root, {"run": best}, **options)
    for rule in ("most_confident", "safest"):
        report, _ = evaluate(split, "test", tiny.root, {"run": best}, path_choice={"run": rule}, **options)
        assert report["path_choice_from_validation"] == {"run": rule} and "better_choice_rule_here" not in report

    script = _script("evaluate")
    monkeypatch.setattr(script, "REPO", tmp_path)
    folder = tmp_path / "runs/run"
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match="validation drives first"):
        script.rule_from_validation("run", Path("splits/x.json"), best)
    saved = {"checkpoints": {"run": "other weights"}, "better_choice_rule_here": {"run": "safest"}}
    (folder / "eval_val_x.json").write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="other weights"):
        script.rule_from_validation("run", Path("splits/x.json"), best)
    saved["checkpoints"]["run"] = file_hash(best)
    (folder / "eval_val_x.json").write_text(json.dumps(saved))
    assert script.rule_from_validation("run", Path("splits/x.json"), best) == "safest"
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--run", "run", "--also", "v1", "--final-test"])
    with pytest.raises(SystemExit, match="one model"):
        script.main()


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_backbone(weights=None):
    net = torch.nn.Module()
    net.features = torch.nn.Sequential(torch.nn.Conv2d(3, 1280, 32, stride=32), torch.nn.ReLU())
    return net
