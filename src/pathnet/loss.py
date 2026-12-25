"""Winner-takes-all loss.

Only the predicted path closest to the truth is corrected. If all K were corrected, they
would all move to the same average path, and the average of "stay" and "change lane" is
driving along the lane line. A second term teaches the scores to say which path will win.
"""

import torch
import torch.nn.functional as F


def average_error(paths: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Average distance in metres between each path (B x K x 30 x 2) and the truth (B x 30 x 2)."""
    return (paths - truth[:, None]).norm(dim=-1).mean(dim=-1)


def path_loss(paths, scores, truth, spread, score_weight: float = 0.5, share_others: float = 0.05,
              temperature: float = 0.0):
    """Returns (total loss, dict of parts). parts["wins"] counts how often each path won.

    `spread` (30 x 2) puts forward and sideways errors on the same scale; without it the much
    larger forward errors would drown out steering. The losing paths get a small share of the
    correction so that a path that never wins can still come back.

    temperature > 0 (metres) switches to the annealed version: the correction is shared out by
    how close each path is, softmax(-error / temperature). Cooling it towards 0 during training
    ends at plain winner-takes-all.
    """
    k = paths.shape[1]
    error = average_error(paths, truth).detach()
    winner = error.argmin(dim=1)
    won = F.one_hot(winner, k).to(error.dtype)
    if temperature > 0:
        weight = torch.softmax(-error / temperature, dim=1)
    elif k > 1:
        weight = won * (1.0 - share_others) + (1.0 - won) * share_others / (k - 1)
    else:
        weight = won
    target = (truth[:, None] / spread).expand_as(paths)
    per_path = F.smooth_l1_loss(paths / spread, target, beta=0.1, reduction="none").mean(dim=(2, 3))
    regression = (weight * per_path).sum(dim=1).mean()
    choice = F.cross_entropy(scores, winner)
    parts = {"regression": regression.detach(), "choice": choice.detach(), "wins": won.sum(dim=0)}
    return regression + score_weight * choice, parts
