"""Harder training images, with the label corrected wherever the picture's meaning changes.

Why: all the data is two cars on one commute. A network can score well by recognising the
place. These changes keep the driving information and spoil the "I have seen this" clues.

Every change is the same for all five frames of an example (and both frames of a pair).
Otherwise the picture would appear to move in ways the car did not.
"""

import torch
import torch.nn.functional as F

from pathnet.geometry import CX, CY, FOCAL
from pathnet.preprocess import CROP_LEFT, CROP_TOP, OUT_H, OUT_W, SCALE

MAX_YAW, MAX_PITCH = 3.0, 1.5  # degrees


def remount(frames: torch.Tensor, path: torch.Tensor, yaw: torch.Tensor, pitch: torch.Tensor):
    """What the camera would have recorded if it were mounted turned by yaw (+ = right) and pitch (+ = up).

    frames: B x T x H x W x C, float. path: B x 30 x 2 (forward, right). yaw, pitch: B, radians.
    Turning a camera on the spot changes every pixel in a known way that does not depend on how
    far away things are, so this is exact except at the image border, where edge pixels repeat.
    The path is turned with the camera. The pitch correction of the path leaves out the road's
    small height change, which is worth about 0.1 m at 90 m.
    """
    b, t, h, w, c = frames.shape
    cos_y, sin_y, cos_p, sin_p = yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin()
    f, cx, cy = FOCAL / SCALE, (CX - CROP_LEFT) / SCALE, (CY - CROP_TOP) / SCALE
    v, u = torch.meshgrid(torch.arange(h, device=frames.device) + 0.5, torch.arange(w, device=frames.device) + 0.5,
                          indexing="ij")
    right, down = ((u - cx) / f)[None], ((v - cy) / f)[None]  # viewing direction of each new pixel, forward = 1
    sin_p, cos_p, sin_y, cos_y = (x.view(-1, 1, 1) for x in (sin_p, cos_p, sin_y, cos_y))
    # New camera axes -> old camera axes: first undo the pitch, then the yaw.
    level_forward, old_down = cos_p + sin_p * down, -sin_p + cos_p * down
    old_forward, old_right = cos_y * level_forward - sin_y * right, sin_y * level_forward + cos_y * right
    grid = torch.stack([(old_right / old_forward * f + cx) / w, (old_down / old_forward * f + cy) / h], dim=-1) * 2 - 1
    flat = frames.permute(0, 1, 4, 2, 3).reshape(b, t * c, h, w)
    flat = F.grid_sample(flat, grid.to(flat.dtype), mode="bilinear", padding_mode="border", align_corners=False)
    x, y = path[..., 0], path[..., 1]
    cos_y, sin_y, cos_p = cos_y[:, 0], sin_y[:, 0], cos_p[:, 0]
    turned = torch.stack([(cos_y * x + sin_y * y) * cos_p, cos_y * y - sin_y * x], dim=-1)
    return flat.view(b, t, c, h, w).permute(0, 1, 3, 4, 2), turned


def _some(n: int, share: float, device) -> torch.Tensor:
    return (torch.rand(n, device=device) < share).view(-1, 1, 1, 1, 1)


def recolour(frames: torch.Tensor) -> torch.Tensor:
    """Brightness, contrast, white balance, grey, blur. The path stays the same."""
    b, t, h, w, c = frames.shape
    device = frames.device

    def random(lo, hi, last=1):
        return torch.empty(b, 1, 1, 1, last, device=device).uniform_(lo, hi)

    balance = random(0.85, 1.15, 3).repeat(1, 1, 1, 1, c // 3)
    frames = frames * random(0.6, 1.4) * balance + random(-30, 30)
    grey = frames.view(b, t, h, w, c // 3, 3).mean(-1, keepdim=True).expand(-1, -1, -1, -1, -1, 3).reshape(b, t, h, w, c)
    frames = torch.where(_some(b, 0.15, device), grey, frames)
    flat = frames.permute(0, 1, 4, 2, 3).reshape(b, t * c, h, w)
    soft = F.avg_pool2d(flat, 3, stride=1, padding=1, count_include_pad=False)
    soft = soft.view(b, t, c, h, w).permute(0, 1, 3, 4, 2)
    return torch.where(_some(b, 0.2, device), soft, frames).clamp(0, 255)


def erase(frames: torch.Tensor, share: float = 0.5) -> torch.Tensor:
    """Cover one random box, so that no single landmark can be relied on."""
    b, _, h, w, _ = frames.shape
    device = frames.device
    box_h, box_w = (torch.empty(b, 1, device=device).uniform_(0.1, 0.4) * s for s in (h, w))
    top, left = torch.rand(b, 1, device=device) * (h - box_h), torch.rand(b, 1, device=device) * (w - box_w)
    rows, cols = torch.arange(h, device=device)[None], torch.arange(w, device=device)[None]
    inside = ((rows >= top) & (rows < top + box_h))[:, :, None] & ((cols >= left) & (cols < left + box_w))[:, None, :]
    covered = inside[:, None, :, :, None] & _some(b, share, device)
    return torch.where(covered, frames.new_tensor(114.0), frames)


def strong(frames: torch.Tensor, path: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """All of the above with random settings. frames: uint8 or float, B x T x H x W x C."""
    assert frames.shape[2:4] == (OUT_H, OUT_W)
    b, device = len(frames), frames.device
    yaw = torch.empty(b, device=device).uniform_(-MAX_YAW, MAX_YAW).deg2rad()
    pitch = torch.empty(b, device=device).uniform_(-MAX_PITCH, MAX_PITCH).deg2rad()
    frames, path = remount(frames.float(), path, yaw, pitch)
    return erase(recolour(frames)), path
