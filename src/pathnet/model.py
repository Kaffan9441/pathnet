"""The network: five frames in, K possible paths with a confidence each out.

    frame -> image backbone -> small grid of features -> 256 numbers      (the "encoder")
    5 x 256 numbers -> two 1D convolutions over time -> K paths + scores  (the "head")

The two halves are separate so that a live system can encode each frame once and reuse the
result for the next 0.8 s, instead of encoding five frames every time.

With pair_gap > 0 the encoder sees each frame together with the one `pair_gap` frames before
it (6 channels instead of 3). How far the road moves between two close frames is what shows
speed, and that is lost once each frame has been squeezed to 256 numbers on its own. A pair
is still encoded once and reused, so running live costs the same as with single frames.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torchvision import models

from pathnet.labels import N_POINTS
from pathnet.preprocess import OUT_H, OUT_W
from pathnet.samples import HISTORY

BACKBONES = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, 1280),
    "regnet_y_400mf": (models.regnet_y_400mf, models.RegNet_Y_400MF_Weights.IMAGENET1K_V2, 440),
}
DOWNSCALE = 32  # both backbones shrink the image 32x


@dataclass(frozen=True)
class ModelConfig:
    backbone: str = "efficientnet_b0"
    n_paths: int = 5
    feature_dim: int = 256
    use_speed: bool = False  # True gives the model the measured speed; the main model is video only
    pair_gap: int = 0  # > 0: encode each frame together with the one this many frames earlier
    dropout: float = 0.0  # share of features hidden at random during training
    speed_head: bool = False  # also estimate speed: an extra answer to learn from, never an input


def widen_first_conv(features: nn.Module) -> None:
    """Let a 3-channel backbone take two stacked RGB frames.

    Both frames start with half the pretrained filters, so the layer's output has the size the
    rest of the pretrained network expects. Training then pulls the two halves apart.
    """
    name, old = next((n, m) for n, m in features.named_modules() if isinstance(m, nn.Conv2d))
    new = nn.Conv2d(6, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.copy_(old.weight.repeat(1, 2, 1, 1) / 2)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    parent = features.get_submodule(name.rpartition(".")[0])
    setattr(parent, name.rpartition(".")[2], new)


class Encoder(nn.Module):
    """One frame or pair (B x 3 or 6 x H x W, uint8 or 0-255) -> B x feature_dim."""

    def __init__(self, config: ModelConfig, pretrained: bool):
        super().__init__()
        build, weights, channels = BACKBONES[config.backbone]
        net = build(weights=weights if pretrained else None)
        self.features = net.features if hasattr(net, "features") else nn.Sequential(net.stem, net.trunk_output)
        self.channels = 6 if config.pair_gap else 3
        if config.pair_gap:
            widen_first_conv(self.features)
        # Keep the grid of features instead of averaging it away: where the lane lines are matters.
        cells = (OUT_H // DOWNSCALE) * (OUT_W // DOWNSCALE)
        self.squeeze = nn.Sequential(nn.Conv2d(channels, 32, 1), nn.BatchNorm2d(32), nn.SiLU())
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(32 * cells, config.feature_dim), nn.SiLU())
        self.register_buffer("mean", self.per_channel(0.485, 0.456, 0.406))
        self.register_buffer("std", self.per_channel(0.229, 0.224, 0.225))

    def per_channel(self, *rgb: float) -> torch.Tensor:
        return torch.tensor(rgb).repeat(self.channels // 3).view(1, self.channels, 1, 1) * 255

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image.to(self.mean.dtype) - self.mean) / self.std
        return self.out(self.squeeze(self.features(x)))


class Head(nn.Module):
    """Features of the five frames (B x 5 x feature_dim) -> paths (B x K x 30 x 2, metres), scores (B x K)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        d, self.k = config.feature_dim, config.n_paths
        self.time = nn.Sequential(nn.Conv1d(d, d, 3), nn.SiLU(), nn.Conv1d(d, d, 3), nn.SiLU(), nn.Flatten())
        assert len(HISTORY) == 5  # two width-3 convolutions turn exactly 5 time steps into 1
        self.use_speed = config.use_speed
        self.dropout = nn.Dropout(config.dropout)
        self.mix = nn.Sequential(nn.Linear(d + config.use_speed, d), nn.SiLU())
        self.paths = nn.Linear(d, self.k * N_POINTS * 2)
        self.scores = nn.Linear(d, self.k)
        self.speed = nn.Linear(d, 1) if config.speed_head else None
        # Paths are predicted as (metres - average) / spread, both measured on the training set.
        self.register_buffer("path_mean", torch.zeros(N_POINTS, 2))
        self.register_buffer("path_std", torch.ones(N_POINTS, 2))

    def forward(self, features: torch.Tensor, speed: torch.Tensor | None = None):
        x = self.summary(features, speed)
        return self.path_and_scores(x)

    def summary(self, features, speed=None) -> torch.Tensor:
        x = self.dropout(self.time(self.dropout(features).transpose(1, 2)))
        if self.use_speed:
            x = torch.cat([x, (speed.to(x.dtype).view(-1, 1) - 20) / 10], dim=1)
        return self.mix(x)

    def path_and_scores(self, x):
        raw = self.paths(x).view(-1, self.k, N_POINTS, 2).float()
        return self.path_mean.float() + self.path_std.float() * raw, self.scores(x).float()

    def estimated_speed(self, x) -> torch.Tensor:
        """Speed in m/s, read from the video features."""
        return self.speed(x).squeeze(-1).float() * 10 + 20


class PathNet(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig(), pretrained: bool = True):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config, pretrained)
        self.head = Head(config)

    def set_path_stats(self, paths: torch.Tensor) -> None:
        """Measure average and spread from the training paths, and start the K paths apart.

        If every path started the same, one would win every example and the others would
        never learn, so each starts at a different overall speed.
        """
        self.head.path_mean.copy_(paths.mean(0))
        self.head.path_std.copy_(paths.std(0).clamp_min(0.05))
        with torch.no_grad():
            spread = torch.linspace(-1, 1, self.config.n_paths).view(-1, 1)
            offsets = torch.zeros(self.config.n_paths, N_POINTS, 2)
            offsets[..., 0] = spread
            self.head.paths.weight.mul_(0.1)
            self.head.paths.bias.copy_(offsets.flatten())

    def forward(self, frames: torch.Tensor, speed: torch.Tensor | None = None):
        """frames: B x 5 x H x W x 3 (6 with pairs: the frame, then the earlier one), uint8 RGB, oldest first."""
        return self.head(self.encode(frames), speed)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        b, t = frames.shape[:2]
        images = frames.flatten(0, 1).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return self.encoder(images).view(b, t, -1)

    def forward_with_speed(self, frames, speed=None):
        """As forward, plus the estimated speed (None without a speed head). Used in training."""
        x = self.head.summary(self.encode(frames), speed)
        return *self.head.path_and_scores(x), self.head.estimated_speed(x) if self.config.speed_head else None
