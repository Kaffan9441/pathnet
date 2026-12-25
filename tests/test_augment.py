"""Augmentation must keep picture and answer in agreement. Checked by drawing points in 3D."""

import numpy as np
import pytest
import torch

from pathnet.augment import erase, recolour, remount, strong
from pathnet.geometry import device_to_camera, project
from pathnet.model import ModelConfig, PathNet
from pathnet.preprocess import OUT_H, OUT_W, full_to_crop
from pathnet.training import RunningAverage


def turn(yaw, pitch):
    """Device frame rotation (x forward, y right, z down): yaw + = right, then pitch + = up."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])


def blob(points):
    """A frame with a soft white dot where each 3D point (forward, right, down) appears."""
    uv, _ = project(device_to_camera(points))
    v, u = np.mgrid[:OUT_H, :OUT_W] + 0.5
    image = sum(np.exp(-((u - a) ** 2 + (v - b) ** 2) / 4.5) for a, b in full_to_crop(uv))
    return np.repeat(image[..., None], 3, axis=-1) * 255


@pytest.mark.parametrize("yaw_deg, pitch_deg", [(3.0, 0.0), (-2.0, 0.0), (0.0, 1.5), (2.0, -1.0)])
def test_turning_the_picture_matches_really_turning_the_camera(yaw_deg, pitch_deg):
    yaw, pitch = np.radians([yaw_deg, pitch_deg])
    point = np.array([[20.0, 1.5, 1.22]])
    seen_by_turned_camera = point @ turn(yaw, pitch)  # rows times R = R transposed times columns
    before = torch.tensor(blob(point), dtype=torch.float32)[None, None]
    after, _ = remount(before, torch.zeros(1, 30, 2), torch.tensor([yaw]).float(), torch.tensor([pitch]).float())
    expected = blob(seen_by_turned_camera)
    got = after[0, 0, ..., 0].numpy()
    where = [np.array([(m * axis).sum() / m.sum() for axis in np.mgrid[:OUT_H, :OUT_W]])
             for m in (got * (got > 20), expected[..., 0] * (expected[..., 0] > 20))]
    np.testing.assert_allclose(where[0], where[1], atol=0.15)  # pixels


@pytest.mark.parametrize("yaw_deg", [3.0, -3.0])
def test_path_turns_with_the_camera(yaw_deg):
    path = torch.stack([torch.arange(1, 31).float(), torch.linspace(0, 2, 30)], dim=1)[None]
    yaw = torch.tensor([np.radians(yaw_deg)]).float()
    _, turned = remount(torch.zeros(1, 1, OUT_H, OUT_W, 3), path, yaw, torch.zeros(1))
    expected = np.column_stack([path[0].numpy(), np.zeros(30)]) @ turn(float(yaw), 0.0)
    np.testing.assert_allclose(turned[0].numpy(), expected[:, :2], atol=1e-4)
    # A camera turned right sees the road ahead go off to the left.
    assert (turned[0, -1, 1] < path[0, -1, 1]) == (yaw_deg > 0)


def test_no_turn_changes_nothing():
    frames, path = torch.rand(2, 5, OUT_H, OUT_W, 6) * 255, torch.rand(2, 30, 2)
    same, still = remount(frames, path, torch.zeros(2), torch.zeros(2))
    torch.testing.assert_close(same, frames, atol=0.02, rtol=0)
    torch.testing.assert_close(still, path)


def test_every_frame_of_an_example_gets_the_same_treatment():
    torch.manual_seed(0)
    one = torch.randint(0, 255, (6, 1, OUT_H, OUT_W, 3)).float()
    frames = one.repeat(1, 5, 1, 1, 2)  # five equal frames, each paired with itself
    out, _ = strong(frames, torch.ones(6, 30, 2))
    torch.testing.assert_close(out, out[:, :1, ..., :3].repeat(1, 5, 1, 1, 2))
    assert out.min() >= 0 and out.max() <= 255
    assert not torch.allclose(out[0, 0], frames[0, 0])


def test_erase_and_recolour_differ_between_examples():
    torch.manual_seed(1)
    frames = torch.full((16, 5, OUT_H, OUT_W, 3), 200.0)
    share = (erase(frames, share=1.0)[:, 0, ..., 0] == 114).float().mean(dim=(1, 2))
    assert ((share > 0.005) & (share < 0.17)).all() and share.unique().numel() > 10
    assert recolour(frames).mean(dim=(1, 2, 3, 4)).unique().numel() > 10


def test_running_average_follows_slowly_and_does_not_touch_the_model():
    model = PathNet(ModelConfig(dropout=0.2), pretrained=False)
    average = RunningAverage(model, 0.9)
    weight = model.head.scores.weight
    with torch.no_grad():
        weight.fill_(0.0)
    for _ in range(200):
        average.update(model)
    with torch.no_grad():
        weight.fill_(1.0)
    average.update(model)
    torch.testing.assert_close(average.model.head.scores.weight, torch.full_like(weight, 0.1))
    assert weight.min() == 1.0 and not average.model.training
