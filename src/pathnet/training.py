"""Training loop: mixed precision, resumable, one JSON line of results per epoch."""

import copy
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pathnet.augment import strong
from pathnet.dataset import EpochSampler, PathDataset
from pathnet.loss import path_loss
from pathnet.metrics import MOVING, path_errors, pick
from pathnet.model import ModelConfig, PathNet

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    epochs: int = 20
    samples_per_epoch: int = 40_000
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    workers: int = 6
    val_every: int = 10  # validate on every 10th frame
    seed: int = 0
    flip: bool = False  # also train on mirrored examples
    augment: str = "light"  # "light": brightness and contrast; "strong": see augment.py
    average: float = 0.0  # e.g. 0.999: validate and keep a running average of the weights
    change_speed: float = 0.0  # share of training examples played at 0.5, 1.5 or 2 times the speed
    speed_weight: float = 0.3  # share of the speed estimate in the loss, if the model makes one
    anneal_from: float = 0.0  # metres; > 0 turns on the annealed loss, cooling over the first half of training


def temperature_at(progress: float, start: float, end: float = 0.1) -> float:
    """Annealing temperature: falls from `start` to `end` metres by half way, then 0 (plain loss)."""
    if start <= 0 or progress >= 0.5:
        return 0.0
    return start * (end / start) ** (progress / 0.5)


def changed_settings(saved: dict, config: TrainConfig) -> list[str]:
    """Names of settings that differ. An option added after the run began counts as its default."""
    now, default = asdict(config), asdict(TrainConfig())
    saved = default | saved | {"model": default["model"] | saved["model"]}
    return [k for k in now if saved[k] != now[k]]


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset, batch_size, workers, sampler=None) -> DataLoader:
    return DataLoader(
        dataset, batch_size, sampler=sampler, num_workers=workers, drop_last=sampler is not None,
        pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
        prefetch_factor=4 if workers else None,
        # Its own random stream: starting a loader draws a number, and a resumed run starts them again.
        generator=torch.Generator().manual_seed(0),
    )


def jitter(frames: torch.Tensor) -> torch.Tensor:
    """Random brightness and contrast, the same for all five frames of an example."""
    b = len(frames)
    shape = (b, 1, 1, 1, 1)
    gain = torch.empty(shape, device=frames.device).uniform_(0.7, 1.3)
    shift = torch.empty(shape, device=frames.device).uniform_(-20, 20)
    return (frames.float() * gain + shift).clamp_(0, 255)


def mirror_half(frames: torch.Tensor, path: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror a random half of the examples left to right, image and path together.

    The camera is centred on the crop, so a mirrored picture is exactly what a camera turned
    the same angle the other way would record on a mirrored road, and negating "right" in the
    path is the right answer for it. The mounting angle needs no separate fix: it is part of
    both. What does change is the angle's sign, which neither real car has, plus things like
    driving on the left. That is why this is an option to test and not the default.
    """
    chosen = torch.rand(len(path), device=path.device) < 0.5
    frames = torch.where(chosen.view(-1, 1, 1, 1, 1), frames.flip(3), frames)
    return frames, torch.where(chosen.view(-1, 1, 1), path * path.new_tensor([1.0, -1.0]), path)


def autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def step(model, scaler, batch, device, micro_batch: int, augment: bool = True,
         temperature: float = 0.0, flip: bool = False, speed_weight: float = 0.3,
         strong_augment: bool = False) -> dict[str, torch.Tensor]:
    """Forward and backward for one batch, in pieces of `micro_batch` if it does not fit at once."""
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    total, n = {}, len(batch["path"])
    for i in range(0, n, micro_batch):
        part = {k: v[i:i + micro_batch] for k, v in batch.items()}
        frames, truth = part["frames"], part["path"]
        if flip:
            frames, truth = mirror_half(frames, truth)
        if augment and strong_augment:
            frames, truth = strong(frames, truth)
        elif augment:
            frames = jitter(frames)
        with autocast(device):
            paths, scores, speed = model.forward_with_speed(frames, part["speed"] if model.config.use_speed else None)
        loss, parts = path_loss(paths, scores, truth, model.head.path_std, temperature=temperature)
        if speed is not None:  # recorded speed is an answer to learn from here, never an input
            error = F.smooth_l1_loss(speed, part["speed"], beta=1.0)
            loss, parts["speed"] = loss + speed_weight * error, error.detach()
        share = len(part["path"]) / n
        scaler.scale(loss * share).backward()
        total["wins"] = total.get("wins", 0) + parts.pop("wins")
        for k, v in ({"loss": loss.detach()} | parts).items():
            total[k] = total.get(k, 0.0) + v * share
    return total


class SpeedWatch:
    """Warns when training suddenly runs much slower than it has been.

    On Windows with WSL2, filling the GPU's memory does not raise an error. The driver quietly
    moves the overflow into system RAM and training slows to a crawl.
    """

    def __init__(self, drop: float = 0.5):
        self.best, self.drop = 0.0, drop

    def update(self, rate: float) -> bool:
        slow = rate < self.drop * self.best
        self.best = max(self.best, rate)
        return slow


class RunningAverage:
    """A smoothed copy of the model. Its weights follow the trained ones slowly.

    Single steps jump around, and validation jumps with them. The average is steadier and
    usually does better on new data. Early on it follows faster, so the untrained start is forgotten.
    """

    def __init__(self, model: PathNet, decay: float):
        self.decay, self.steps = decay, 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: PathNet) -> None:
        self.steps += 1
        decay = min(self.decay, self.steps / (self.steps + 10))
        for mine, new in zip(self.model.state_dict().values(), model.state_dict().values(), strict=True):
            if mine.is_floating_point():
                mine.lerp_(new, 1 - decay)
            else:
                mine.copy_(new)


def random_state(device: torch.device) -> dict[str, torch.Tensor]:
    state = {"cpu": torch.get_rng_state()}
    return state | ({"cuda": torch.cuda.get_rng_state()} if device.type == "cuda" else {})


def restore_random_state(state: dict[str, torch.Tensor]) -> None:
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])


def step_options(config: TrainConfig) -> dict:
    """How this run treats every batch. The memory trial must use the same, or it measures a lighter job."""
    return {"flip": config.flip, "speed_weight": config.speed_weight, "strong_augment": config.augment == "strong"}


def fit_micro_batch(model, scaler, batch, device, **options) -> int:
    """Largest piece of a batch that fits in GPU memory, found by trying a real step.

    Leaves no trace: random state and BatchNorm averages are put back, so a resumed run (which
    tries again) stays identical to one that never stopped.
    """
    before = random_state(device), {k: v.clone() for k, v in model.named_buffers()}
    size = _try_sizes(model, scaler, batch, device, options)
    restore_random_state(before[0])
    for k, v in model.named_buffers():
        v.copy_(before[1][k])
    return size


def _try_sizes(model, scaler, batch, device, options) -> int:
    size = len(batch["path"])
    while True:
        try:
            step(model, scaler, batch, device, size, **options)
            break
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            size //= 2
            log.warning("out of GPU memory, trying pieces of %d", size)
        finally:
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return size


@torch.inference_mode()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    paths, scores = [], []
    for batch in loader:
        with autocast(device):
            p, s = model(batch["frames"].to(device, non_blocking=True),
                         batch["speed"].to(device) if model.config.use_speed else None)
        paths.append(p.float().cpu().numpy())
        scores.append(s.float().softmax(-1).cpu().numpy())
    return np.concatenate(paths), np.concatenate(scores)


def validate(model, dataset, loader, device) -> dict[str, float]:
    paths, scores = predict(model, loader, device)
    truth, moving = dataset.columns["path"], dataset.columns["speed"] >= MOVING
    chosen = pick(paths, scores, truth)
    out = {}
    for name, p in chosen.items():
        errors = path_errors(p, truth)
        out |= {f"{name}/{k}": round(float(errors[k][moving].mean()), 4) for k in ("ade", "along", "sideways", "at_3s", "sideways_3s")}
        out[f"{name}/score"] = round(math.sqrt(out[f"{name}/along"] * out[f"{name}/sideways"]), 4)  # docs/experiments.md
        # Speed the path implies over its first 0.5 s, against the car's speed (m/s).
        implied = np.linalg.norm(p[moving, 4], axis=-1) / 0.5
        out[f"{name}/speed"] = round(float(np.abs(implied - dataset.columns["speed"][moving]).mean()), 3)
    # How often each path is the closest one and the chosen one. One path near 1.0 = collapse.
    k, n = scores.shape[1], len(scores)
    closest = np.linalg.norm(paths - truth[:, None], axis=-1).mean(-1).argmin(1)
    out["closest_share"] = (np.bincount(closest, minlength=k) / n).round(3).tolist()
    out["chosen_share"] = (np.bincount(scores.argmax(1), minlength=k) / n).round(3).tolist()
    return out


def save_checkpoint(path: Path, **state) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # a crash while saving never destroys the previous checkpoint


def load_model(path: Path, device="cpu") -> PathNet:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PathNet(ModelConfig(**state["model_config"]), pretrained=False)
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def train(config: TrainConfig, data_root: Path, split: dict, out_dir: Path) -> Path:
    """Train, or continue from out_dir/last.pt. Returns the path of the best checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    seed_everything(config.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    last, best = out_dir / "last.pt", out_dir / "best.pt"

    gap = config.model.pair_gap
    train_set = PathDataset.from_split(data_root, split, "train", pair_gap=gap, change_speed=config.change_speed,
                                       seed=config.seed)
    val_set = PathDataset.from_split(data_root, split, "val", every=config.val_every, pair_gap=gap)
    log.info("train: %d examples from %d segments; val: %d from %d", len(train_set),
             len(train_set.segments), len(val_set), len(val_set.segments))
    sampler = EpochSampler(len(train_set), config.samples_per_epoch, config.seed)
    loader = make_loader(train_set, config.batch_size, config.workers, sampler)
    val_loader = make_loader(val_set, config.batch_size * 2, min(config.workers, 2))
    if len(loader) == 0:
        raise ValueError("fewer training examples than one batch")

    resume = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    model = PathNet(config.model, pretrained=resume is None)
    if resume is None:
        model.set_path_stats(torch.from_numpy(train_set.columns["path"]))
    model.to(device, memory_format=torch.channels_last)
    plain = [p for p in model.parameters() if p.ndim <= 1]  # no weight decay on biases and norms
    decayed = [p for p in model.parameters() if p.ndim > 1]
    optimizer = torch.optim.AdamW(
        [{"params": decayed, "weight_decay": config.weight_decay}, {"params": plain, "weight_decay": 0.0}], lr=config.lr)
    total_steps, warmup = config.epochs * len(loader), min(config.warmup_steps, len(loader))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * (
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s / total_steps, 1.0)))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    average = RunningAverage(model, config.average) if config.average else None

    first_epoch, best_score = 0, math.inf
    if resume is not None:
        if changed := changed_settings(json.loads(resume["train_config"]), config):
            raise ValueError(f"{last} was trained with other settings ({changed}); use a new --run name")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        schedule.load_state_dict(resume["schedule"])
        scaler.load_state_dict(resume["scaler"])
        if "random_state" in resume:  # older checkpoints do not have it
            restore_random_state(resume["random_state"])
        if average:
            average.model.load_state_dict(resume["average"])
            average.steps = resume["average_steps"]
        first_epoch, best_score = resume["epoch"] + 1, resume.get("best_score")

    if first_epoch >= config.epochs:
        return best
    if resume is not None:
        if best_score is None:
            raise ValueError(f"{last} was choosing its best epoch by another rule, so continuing would mix the two. "
                             "Start again under a new --run name")
        log.info("resuming at epoch %d (best score so far %.3f)", first_epoch, best_score)
        # A crash after logging an epoch but before saving it leaves a row that is about to be repeated.
        rows = (out_dir / "log.jsonl").read_text().splitlines()
        (out_dir / "log.jsonl").write_text("".join(r + "\n" for r in rows if json.loads(r)["epoch"] < first_epoch))
    (out_dir / "epochs").mkdir(exist_ok=True)
    log_file = (out_dir / "log.jsonl").open("a")
    micro_batch, watch = None, SpeedWatch()
    for epoch in range(first_epoch, config.epochs):
        sampler.set_epoch(epoch)
        train_set.set_epoch(epoch)
        model.train()
        sums, waited, start, tick = {}, 0.0, time.time(), time.time()
        lap, lap_steps = start, 0
        for i, batch in enumerate(loader):
            waited += time.time() - tick
            if micro_batch is None:
                micro_batch = fit_micro_batch(model, scaler, batch, device, **step_options(config))
                log.info("batch of %d in pieces of %d", config.batch_size, micro_batch)
            temperature = temperature_at((epoch * len(loader) + i) / total_steps, config.anneal_from)
            parts = step(model, scaler, batch, device, micro_batch, temperature=temperature, **step_options(config))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            if average:
                average.update(model)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            if (i + 1) % 100 == 0 or i + 1 == len(loader):
                mean_loss = float(sums["loss"]) / (i + 1)
                if not math.isfinite(mean_loss):
                    raise FloatingPointError(f"loss became {mean_loss} in epoch {epoch}")
                took = time.time() - start
                rate = (i + 1) * config.batch_size / took
                left = (total_steps - epoch * len(loader) - i - 1) * config.batch_size / rate / 3600
                recent = (i + 1 - lap_steps) * config.batch_size / max(time.time() - lap, 1e-9)
                lap, lap_steps = time.time(), i + 1
                if watch.update(recent):
                    log.warning("SLOW: %.0f examples/s, down from %.0f. On WSL2 this usually means GPU memory is "
                                "full and spilling into RAM: check nvidia-smi for another job", recent, watch.best)
                log.info("epoch %d step %d/%d loss %.4f | %.0f examples/s, %.0f%% waiting for data, %.1f h left",
                         epoch, i + 1, len(loader), mean_loss, rate, 100 * waited / took, left)
            tick = time.time()
        row = {"epoch": epoch, "minutes": round((time.time() - start) / 60, 2),
               "examples_per_s": round(len(loader) * config.batch_size / (time.time() - start), 1),
               "waiting_for_data": round(waited / (time.time() - start), 3)}
        wins = sums.pop("wins")
        row["train_win_share"] = (wins / wins.sum()).double().cpu().numpy().round(3).tolist()
        row |= {k: round(float(v) / len(loader), 4) for k, v in sums.items()}
        judged = average.model if average else model
        row |= validate(judged, val_set, val_loader, device)
        if device.type == "cuda":
            row["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        log.info("epoch %d: %s", epoch, row)
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()

        score = row["most_confident/score"]
        is_best, best_score = score < best_score, min(score, best_score)
        about = {"model_config": asdict(config.model), "epoch": epoch, "val": row}
        # Every epoch is kept (weights only, about 20 MB), so another way of choosing can be tried later.
        save_checkpoint(out_dir / "epochs" / f"epoch-{epoch:02d}.pt", model=judged.state_dict(), **about)
        if is_best:
            save_checkpoint(best, model=judged.state_dict(), **about)
        extra = {"average": average.model.state_dict(), "average_steps": average.steps} if average else {}
        save_checkpoint(last, model=model.state_dict(), **about, **extra, optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        scaler=scaler.state_dict(), best_score=best_score, train_config=json.dumps(asdict(config)),
                        random_state=random_state(device))
    return best
