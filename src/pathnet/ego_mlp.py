"""A learned baseline with no camera: predict the path from recent speed and turn rate only.

On this kind of test, a network that never looks at the road can score surprisingly well,
because the last second of motion says a lot about the next three. If the video model does
not beat it somewhere that matters (curves, for example), the camera is not adding anything.
The speed and turn rate come from the recorded poses over the same 0.8 s the video model sees.
"""

import numpy as np
import torch
from torch import nn

from pathnet.labels import N_POINTS


def rotate(paths: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    """Turn N x 30 x 2 paths to the right by `degrees` (one angle per path)."""
    a = np.radians(np.asarray(degrees, dtype=np.float64))[:, None]
    x, y = paths[..., 0], paths[..., 1]
    return np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)], axis=-1)


def _inputs(history: np.ndarray) -> torch.Tensor:
    scaled = np.stack([(history[..., 0] - 20) / 10, history[..., 1] * 20], axis=-1)
    return torch.from_numpy(scaled.reshape(len(history), -1).astype(np.float32))


def fit_and_predict(train_history, train_paths, train_yaw, test_history, test_yaw,
                    steps: int = 3000, batch: int = 4096, seed: int = 0) -> np.ndarray:
    """Train on the training drives, return paths for the others.

    `*_yaw` is each car's camera mounting angle. Paths are learned relative to the direction of
    travel, so the two cars' different mountings do not count against this baseline.
    """
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = _inputs(train_history).to(device)
    y = torch.from_numpy(rotate(train_paths, -train_yaw).astype(np.float32)).to(device)
    mean, std = y.mean(0), y.std(0).clamp_min(0.05)
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                        nn.Linear(256, N_POINTS * 2)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        i = torch.randint(len(x), (min(batch, len(x)),), device=device)
        out = net(x[i]).view(-1, N_POINTS, 2) * std + mean
        loss = (out - y[i]).norm(dim=-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.inference_mode():
        out = net(_inputs(test_history).to(device)).view(-1, N_POINTS, 2) * std + mean
    return rotate(out.cpu().numpy(), test_yaw)
