"""Can a small network read speed from video, or does it only recognise the place?

Usage:
    uv run python scripts/probe_motion.py {single,pair2} DATA_DIR [--steps 500] [--seed 0]

Both arms are identical except for what the image part sees. "single" squeezes each frame to
256 numbers on its own and compares them afterwards (v1's design). "pairG" sees each frame
stacked with the one G frames earlier. Clips are played at 0.5, 1 and 1.5 times the speed, so
the same scenery comes with three different right answers.

Small grey images and a tiny network, so it runs on a CPU. It compares designs and says
nothing about final accuracy. DATA_DIR should hold a handful of cached segments.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch import nn

from pathnet.samples import find_segments, segment_samples

parser = argparse.ArgumentParser()
parser.add_argument("arm")
parser.add_argument("data")
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
arm, steps, seed = args.arm, args.steps, args.seed
gap = int(arm[4:]) if arm.startswith("pair") else 0
torch.manual_seed(seed)
rng = np.random.default_rng(seed)
VAL = ("2018-05-18--10-58-35", "2018-08-01--21-13-49")
data = {"train": [], "val": []}
for s in find_segments(args.data):
    f = np.load(s / "frames_256x128.npy", mmap_mode="r")
    g = np.empty((len(f), 96, 256), np.uint8)  # road part, 96x256 grey
    for i in range(len(f)):
        cv2.cvtColor(np.ascontiguousarray(f[i, 32:]), cv2.COLOR_RGB2GRAY, dst=g[i])
    del f
    d = segment_samples(s)
    data["val" if s.parent.name.endswith(VAL) else "train"].append(
        (s.parent.name[-20:] + "/" + s.name, g, d["frame"], d["speed"])
    )


def batch(split, n, rng, seg=None, rate=None):
    X, Y = [], []
    while len(X) < n:
        name, g, fr, v = data[split][rng.integers(len(data[split])) if seg is None else seg]
        j = rng.integers(len(fr))
        r = rate or rng.choice([0.5, 1.0, 1.5])
        now = fr[j]
        if now - (16 + max(gap, 0)) * r < 0:
            continue
        fs = []
        for b in (16, 12, 8, 4, 0):
            t = int(now - b * r)
            fs.append([g[t], g[int(t - gap * r)]] if gap else [g[t]])
        X.append(fs)
        Y.append(v[j] * r)
    return torch.from_numpy(np.array(X)).float() / 64 - 2, torch.tensor(np.array(Y), dtype=torch.float32)


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, 2, 1, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, 1, 1, groups=o, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
        nn.Conv2d(o, o, 1),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        c = 2 if gap else 1
        s.enc = nn.Sequential(
            block(c, 16),
            block(16, 32),
            block(32, 64),
            block(64, 96),
            block(96, 96),
            nn.Conv2d(96, 32, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.LazyLinear(256),
            nn.SiLU(),
        )
        s.time = nn.Sequential(
            nn.Conv1d(256, 256, 3),
            nn.SiLU(),
            nn.Conv1d(256, 256, 3),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(s, x):
        b, t = x.shape[:2]
        return s.time(s.enc(x.flatten(0, 1)).view(b, t, -1).transpose(1, 2)).squeeze(-1) * 10 + 20


net = Net()
net(batch("train", 2, rng)[0])
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)


def evaluate():
    net.eval()
    r = np.random.default_rng(99)
    out = {}
    with torch.no_grad():
        for split in ("train", "val"):
            for k, seg in enumerate(data[split]):
                for rate in (0.5, 1.0, 1.5):
                    x, y = batch(split, 32, r, k, rate)
                    p = net(x)
                    out[f"{split} {seg[0][:11]} x{rate}"] = [
                        round(float(y.mean()), 1),
                        round(float(p.mean()), 1),
                        round(float((p - y).abs().mean()), 2),
                    ]
    net.train()
    return out


t0 = time.time()
run = []
for i in range(steps):
    x, y = batch("train", 16, rng)
    gain = 1 + 0.6 * (torch.rand(len(x), 1, 1, 1, 1) - 0.5)
    loss = nn.functional.smooth_l1_loss(net(x * gain), y, beta=1.0)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    run.append(loss.item())
    if (i + 1) % 50 == 0:
        print(arm, i + 1, "loss", round(np.mean(run[-50:]), 2), round(time.time() - t0), "s", flush=True)
e = evaluate()
json.dump(e, open(f"{arm}_s{seed}.json", "w"))
for k, v in e.items():
    print(arm, k, "true/pred/MAE", v)
for sp in ("train", "val"):
    print(arm, sp, "mean MAE", round(np.mean([v[2] for k, v in e.items() if k.startswith(sp)]), 2))
