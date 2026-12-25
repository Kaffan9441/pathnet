"""Step 9: export the model, check that every engine gives the same paths, and time them.

Usage:
    uv sync --group deploy
    uv run python scripts/export.py --run v1

All engines are timed the same way on the same video: decode, crop, encode, decide, draw, one
frame at a time. PyTorch comes first, because if plain PyTorch already fits in 50 ms per frame,
TensorRT was not needed and the README should say so.
Writes runs/<run>/export/ (ONNX and TensorRT files) and runs/<run>/timing.json and .md.
"""

import argparse
import json
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pathnet.draw import draw_map, draw_paths
from pathnet.live import (
    ENGINES, LivePredictor, TorchEngine, build_tensorrt, engine_precision, export_onnx, make_engine, onnx_precision,
    pair_gap_of, precision_text,
)
from pathnet.metrics import safest_choice
from pathnet.preprocess import crop_resize, decode_frames
from pathnet.samples import find_segments
from pathnet.splits import car_of, load_manifest
from pathnet.training import load_model

REPO = Path(__file__).resolve().parents[1]
BUDGET_MS = 50.0  # 20 frames per second
WARM_UP = 40  # frames; the first ones include one-time set-up
STAGES = ("decode", "crop", "encode", "decide", "draw")


def run_engine(engine, pair_gap: int, video: Path, n_frames: int, pitch: float) -> tuple[dict[str, list], np.ndarray]:
    """Process the video frame by frame. Returns (milliseconds per stage, predicted paths)."""
    live, times, answers = LivePredictor(engine, pair_gap), {s: [] for s in STAGES}, []
    source = decode_frames(video)
    for n in range(WARM_UP + n_frames):
        marks = [time.perf_counter()]
        image = next(source, None)
        if image is None:
            break
        marks.append(time.perf_counter())
        crop = crop_resize(image)
        marks.append(time.perf_counter())
        live.push(crop)
        engine.wait()
        marks.append(time.perf_counter())
        out = live.predict(speed=20.0)
        marks.append(time.perf_counter())
        if out is not None:
            chosen = int(safest_choice(out[0][None], out[1][None])[0])
            draw_map(draw_paths(image, *out, chosen, pitch_deg=pitch), *out, chosen)
        marks.append(time.perf_counter())
        if n >= WARM_UP:
            answers.append(out[0])
            for stage, a, b in zip(STAGES, marks, marks[1:]):
                times[stage].append((b - a) * 1000)
    return times, np.array(answers)


def computes_in(kind: str, engine, folder: Path, precision: str) -> str:
    """Checked after the fact, so that a row called fp16 cannot quietly be fp32."""
    parts = ("encoder", "head")
    if kind == "pytorch":
        layers = [m for part in (engine.encoder, engine.head) for m in part.modules()
                  if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear))]
        found = Counter("fp16" if m.weight.dtype == torch.float16 else "fp32" for m in layers)
    elif kind == "onnxruntime":
        found = onnx_precision([folder / f"{p}_{precision}.onnx" for p in parts])
    else:
        try:
            found = engine_precision([folder / f"{p}_{precision}.engine" for p in parts])
        except Exception as error:  # the timing is still valid; only the label is in doubt
            return f"not verified ({type(error).__name__})"
    return precision_text(found, precision)


def summary(times: dict[str, list]) -> dict:
    total = np.sum([times[s] for s in STAGES], axis=0)
    out = {s: round(float(np.median(times[s])), 2) for s in STAGES}
    model = np.array(times["encode"]) + times["decide"]
    return out | {"model_only": round(float(np.median(model)), 2), "total_median": round(float(np.median(total)), 2),
                  "total_p99": round(float(np.percentile(total, 99)), 2), "fps_median": round(1000 / float(np.median(total)), 1),
                  "frames_over_50ms": round(float((total > BUDGET_MS).mean()), 4), "frames": len(total)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v1")
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=REPO / "splits/chunks1-3.json")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    parser.add_argument("--allow-cpu", action="store_true", help="for testing on a machine without a GPU")
    args = parser.parse_args()
    cuda = torch.cuda.is_available()
    if not cuda and not args.allow_cpu:
        raise SystemExit("no GPU found")

    run, device = REPO / "runs" / args.run, "cuda" if cuda else "cpu"
    folder = run / "export"
    split = load_manifest(args.split)
    segment = next(s for s in find_segments(args.data) if s.parent.name in split["drives"]["val"])
    video, pitch = segment / "video.hevc", split["cars"][car_of(segment.parent.name)]["travel_pitch_deg"]
    model = load_model(run / "best.pt", device)
    gap = pair_gap_of(model.config)
    if any(e != "pytorch" for e in args.engines):
        for name, path in export_onnx(model, folder).items():
            print(f"exported {name}: {path.stat().st_size / 1e6:.1f} MB", flush=True)

    _, reference = run_engine(TorchEngine(load_model(run / "best.pt", device), half=False), gap, video, args.frames, pitch)
    results, failed = {}, {}
    for kind in args.engines:
        for precision in ("fp32", "fp16"):
            if kind == "pytorch" and precision == "fp16" and not cuda:
                continue
            label = f"{kind} {precision}"
            try:
                if kind == "tensorrt":
                    for part in ("encoder", "head"):
                        build_tensorrt(folder / f"{part}_{precision}.onnx", folder / f"{part}_{precision}.engine")
                engine = make_engine(kind, load_model(run / "best.pt", device), folder, precision, args.allow_cpu)
                times, paths = run_engine(engine, gap, video, args.frames, pitch)
                row = summary(times) | {"engine": engine.name, "computes_in": computes_in(kind, engine, folder, precision)}
                row["furthest_from_pytorch_fp32_m"] = round(float(np.abs(paths - reference).max()), 4)
                results[label] = row
                print(f"{label}: {row}", flush=True)
            except Exception as error:  # one engine failing must not hide the others' results
                failed[label] = f"{type(error).__name__}: {error}"
                traceback.print_exc()

    gpu = torch.cuda.get_device_name(0) if cuda else "none (CPU test, not a result)"
    report = {"gpu": gpu, "video": f"{video.parts[-3]}/{video.parts[-2]}", "budget_ms": BUDGET_MS,
              "engines": results, "failed": failed}
    (run / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    columns = [*STAGES, "model_only", "total_median", "total_p99", "fps_median", "furthest_from_pytorch_fp32_m", "computes_in"]
    lines = [f"GPU: {gpu}. Milliseconds per frame (median unless p99), one frame at a time.", "",
             "| engine | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(str(r[c]) for c in columns) + " |" for k, r in results.items()]
    lines += [f"\n{k} failed: {v}" for k, v in failed.items()]
    plain = results.get("pytorch fp32")
    if plain and cuda:
        fits = plain["total_p99"] <= BUDGET_MS
        lines.append(f"\nPlain PyTorch {'fits' if fits else 'does NOT fit'} in {BUDGET_MS:.0f} ms per frame "
                     f"(p99 {plain['total_p99']} ms), so another engine "
                     f"{'is not needed for real time; it only leaves more room' if fits else 'is needed for real time'}.")
    (run / "timing.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
