"""Seeing motion: paired frames, changed playback speed, and the speed estimate. Made-up data."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

import pathnet.training as training
from pathnet.dataset import PLAYBACK_RATES, PathDataset
from pathnet.model import BACKBONES, ModelConfig, PathNet, widen_first_conv
from pathnet.preprocess import OUT_H, OUT_W
from pathnet.samples import HISTORY
from pathnet.training import TrainConfig, changed_settings, step
from tests.test_learning import _tiny_backbone, make_segment

PAIRS = ModelConfig(pair_gap=2, speed_head=True)


# --- pairs ---------------------------------------------------------------------

def test_each_frame_is_paired_with_the_one_just_before_it(tmp_path):
    make_segment(tmp_path, "car|a")
    data = PathDataset(tmp_path, ["car|a"], pair_gap=2)
    now = int(data.columns["frame"][10])
    frames = data[10]["frames"]
    assert frames.shape == (5, OUT_H, OUT_W, 6)
    assert frames[:, 0, 0, 0].tolist() == [now - h for h in HISTORY]
    assert frames[:, 0, 0, 3].tolist() == [now - h - 2 for h in HISTORY]


def test_pairs_do_not_change_which_examples_exist(tmp_path):
    # Runs with and without pairs must be scored on the same examples.
    make_segment(tmp_path, "car|a")
    single, pairs = PathDataset(tmp_path, ["car|a"]), PathDataset(tmp_path, ["car|a"], pair_gap=2)
    np.testing.assert_array_equal(single.columns["frame"], pairs.columns["frame"])
    assert pairs[0]["frames"][0, 0, 0].tolist() == [2, 2, 2, 0, 0, 0]  # the first example's oldest pair


def test_no_pair_reaches_across_dropped_frames(tmp_path):
    seg = make_segment(tmp_path, "car|a", n=300)
    times = np.load(seg / "global_pose/frame_times")
    times[100:] += 0.5
    with open(seg / "global_pose/frame_times", "wb") as f:
        np.save(f, times)
    frames = PathDataset(tmp_path, ["car|a"]).columns["frame"]  # also without pairs: same examples for all
    assert frames[frames >= 100].min() == 100 + 18
    with pytest.raises(ValueError, match="pair_gap"):
        PathDataset(tmp_path, ["car|a"], pair_gap=4)


# --- playback speed --------------------------------------------------------------

@pytest.mark.parametrize("rate", PLAYBACK_RATES)
def test_faster_playback_matches_a_car_that_really_drives_faster(tmp_path, rate):
    make_segment(tmp_path, "car|slow", n=300, speed=10.0)
    make_segment(tmp_path, "car|fast", n=300, speed=10.0 * rate)
    slow = PathDataset(tmp_path, ["car|slow"], pair_gap=2, change_speed=1.0)
    fast = PathDataset(tmp_path, ["car|fast"], pair_gap=2)
    np.testing.assert_allclose(slow.path_at_rate(50, rate), fast[50]["path"], atol=1e-4)
    now = int(slow.columns["frame"][50])
    frames = slow.frames(50, rate)
    assert frames[:, 0, 0, 0].tolist() == [now - h * rate for h in HISTORY]
    assert frames[-1, 0, 0, 3] == now - 2 * rate


def test_played_examples_keep_frames_speed_and_path_together(tmp_path):
    make_segment(tmp_path, "car|a", n=300, speed=10.0)
    data = PathDataset(tmp_path, ["car|a"], pair_gap=2, change_speed=1.0)
    seen = set()
    for epoch in range(40):
        data.set_epoch(epoch)
        item = data[60]
        rate = (int(item["frames"][-1, 0, 0, 0]) - int(item["frames"][-1, 0, 0, 3])) / 2
        assert float(item["speed"]) == pytest.approx(10.0 * rate, rel=1e-4)
        assert float(item["path"][-1, 0]) == pytest.approx(30.0 * rate, rel=1e-4)
        seen.add(rate)
    assert seen == set(PLAYBACK_RATES)


def test_playback_refuses_what_the_clip_cannot_show(tmp_path):
    seg = make_segment(tmp_path, "car|a", n=300, speed=30.0)
    data = PathDataset(tmp_path, ["car|a"], pair_gap=2, change_speed=1.0)
    assert data.path_at_rate(50, 2.0) is None  # 60 m/s: no such driving in the data
    assert data.path_at_rate(50, 0.5) is not None
    assert data.path_at_rate(len(data) - 1, 1.5) is None  # the clip ends before 4.5 s
    times = np.load(seg / "global_pose/frame_times")
    times[70:] += 0.5  # half a second of dropped frames
    with open(seg / "global_pose/frame_times", "wb") as f:
        np.save(f, times)
    data = PathDataset(tmp_path, ["car|a"], pair_gap=2, change_speed=1.0)
    first_after_gap = int(np.flatnonzero(data.columns["frame"] == 88)[0])
    assert data.path_at_rate(first_after_gap, 1.5) is None  # its longer past would cross the gap
    with pytest.raises(ValueError, match="even"):
        PathDataset(tmp_path, ["car|a"], pair_gap=1, change_speed=0.5)


# --- model ---------------------------------------------------------------------

def test_widened_first_layer_starts_out_like_the_pretrained_one():
    layers = torch.nn.Sequential(torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, 2, 1, bias=False), torch.nn.SiLU()))
    x = torch.randn(2, 3, 16, 16)
    before = layers(x)
    widen_first_conv(layers)
    torch.testing.assert_close(layers(torch.cat([x, x], dim=1)), before)  # two equal frames = one frame


def test_a_pair_can_be_encoded_once_and_reused_live():
    model = PathNet(PAIRS, pretrained=False).eval()
    frames = torch.randint(0, 255, (1, 5, OUT_H, OUT_W, 6), dtype=torch.uint8)
    one_by_one = torch.cat([model.encode(frames[:, t:t + 1]) for t in range(5)], dim=1)
    torch.testing.assert_close(model(frames)[0], model.head(one_by_one)[0], atol=1e-3, rtol=1e-3)


def test_speed_is_learned_from_but_never_given_to_the_network():
    model = PathNet(PAIRS, pretrained=False)
    model.set_path_stats(torch.randn(50, 30, 2) + 10)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    batch = {"frames": torch.randint(0, 255, (2, 5, OUT_H, OUT_W, 6), dtype=torch.uint8),
             "path": torch.ones(2, 30, 2), "speed": torch.tensor([5.0, 30.0])}
    parts = step(model, scaler, batch, torch.device("cpu"), 2, augment=False)
    assert parts["speed"] > 0 and model.head.speed.weight.grad.abs().sum() > 0
    model.eval()
    torch.testing.assert_close(model(batch["frames"], None)[0], model(batch["frames"], batch["speed"])[0])


def test_old_checkpoints_still_load_and_resume():
    v1 = asdict(TrainConfig())
    for new in ("change_speed", "speed_weight"):
        v1.pop(new)
    for new in ("pair_gap", "speed_head"):
        v1["model"].pop(new)
    assert changed_settings(json.loads(json.dumps(v1)), TrainConfig()) == []
    assert changed_settings(v1, TrainConfig(model=PAIRS)) == ["model"]
    old = PathNet(ModelConfig(**v1["model"]), pretrained=False)
    assert "head.speed.weight" not in old.state_dict()


@pytest.mark.parametrize("workers", [0, 2])
def test_a_stopped_run_continues_exactly_as_if_it_never_stopped(tmp_path, monkeypatch, workers):
    """With everything that uses chance switched on, and with separate loader processes."""
    for drive in ("car|a", "car|b"):
        make_segment(tmp_path, drive, n=300)
    monkeypatch.setitem(BACKBONES, "efficientnet_b0", (_tiny_backbone, None, 1280))
    split = {"drives": {"train": ["car|a"], "val": ["car|b"]}}
    config = TrainConfig(model=ModelConfig(pair_gap=2, speed_head=True, dropout=0.2), epochs=3, samples_per_epoch=16,
                         batch_size=4, workers=workers, flip=True, augment="strong", average=0.9, change_speed=0.5)
    real = training.validate

    def run(name, stop_in=None):
        calls = []

        def validate(*args):
            calls.append(1)
            if len(calls) == stop_in:
                raise KeyboardInterrupt
            return real(*args)

        monkeypatch.setattr(training, "validate", validate)
        if stop_in:
            with pytest.raises(KeyboardInterrupt):
                training.train(config, tmp_path, split, tmp_path / name)
        training.train(config, tmp_path, split, tmp_path / name)
        return torch.load(tmp_path / name / "last.pt", weights_only=True)

    whole, resumed = run("whole"), run("resumed", stop_in=2)
    for part in ("model", "average"):
        for k, v in whole[part].items():
            torch.testing.assert_close(resumed[part][k], v, atol=0, rtol=0, msg=k)


def test_memory_trial_uses_the_settings_of_the_run(monkeypatch):
    config = TrainConfig(model=PAIRS, flip=True, augment="strong", speed_weight=0.7)
    seen = []
    monkeypatch.setattr(training, "step", lambda *args, **options: seen.append((args[4], options)))
    model = PathNet(PAIRS, pretrained=False)
    size = training.fit_micro_batch(model, None, {"path": torch.zeros(8, 30, 2)}, torch.device("cpu"),
                                    **training.step_options(config))
    assert size == 8 and seen == [(8, {"flip": True, "speed_weight": 0.7, "strong_augment": True})]


def small_run(tmp_path, monkeypatch, epochs):
    for drive in ("car|a", "car|b"):
        if not (tmp_path / "Chunk_9" / drive).exists():
            make_segment(tmp_path, drive)
    monkeypatch.setitem(BACKBONES, "efficientnet_b0", (_tiny_backbone, None, 1280))
    config = TrainConfig(epochs=epochs, samples_per_epoch=8, batch_size=4, workers=0)
    return config, tmp_path, {"drives": {"train": ["car|a"], "val": ["car|b"]}}, tmp_path / "run"


def test_every_epoch_is_kept_and_best_is_the_one_with_the_lowest_score(tmp_path, monkeypatch):
    run = small_run(tmp_path, monkeypatch, 4)
    scores, real = iter([3.0, 1.0, 2.0, 1.5]), training.validate
    monkeypatch.setattr(training, "validate", lambda *a: real(*a) | {"most_confident/score": next(scores)})
    best = torch.load(training.train(*run), weights_only=True)
    kept = [torch.load(p, weights_only=True) for p in sorted((tmp_path / "run/epochs").glob("*.pt"))]
    assert [k["epoch"] for k in kept] == [0, 1, 2, 3] and best["epoch"] == 1
    for k, v in best["model"].items():
        torch.testing.assert_close(v, kept[1]["model"][k], atol=0, rtol=0)
    assert "optimizer" not in kept[0]


def test_a_run_that_chose_by_another_rule_is_not_continued(tmp_path, monkeypatch):
    run = small_run(tmp_path, monkeypatch, 2)
    real = training.validate
    calls = []

    def stop(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(training, "validate", stop)
    with pytest.raises(KeyboardInterrupt):
        training.train(*run)
    last = tmp_path / "run/last.pt"
    state = torch.load(last, weights_only=True)
    torch.save({k: v for k, v in state.items() if k != "best_score"} | {"best_ade": 1.0}, last)
    with pytest.raises(ValueError, match="another rule"):
        training.train(*run)
    torch.save(state, last)
    training.train(*run)
    epochs = [json.loads(r)["epoch"] for r in (tmp_path / "run/log.jsonl").read_text().splitlines()]
    assert epochs == [0, 1]
