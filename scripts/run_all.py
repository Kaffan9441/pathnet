"""Everything, unattended: preprocess, sanity check, train, evaluate, mine, export, demo.

Usage (keeps going after you disconnect; run the same line again to continue):
    tmux new -d -s pathnet "uv run --group deploy python scripts/run_all.py --run v1"
    tail -f runs/v1/logs/train.log

Options for training go after "--":
    uv run --group deploy python scripts/run_all.py --run v2-newroads --split splits/geographic.json -- --epochs 20

Finished stages are skipped. Stages after training run again if best.pt has changed. A stage that
fails is reported at the end and does not stop the ones that can still run. The test drives are
never scored here: that is a separate, deliberate step (scripts/evaluate.py --final-test).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from pathnet.evaluation import file_hash

REPO = Path(__file__).resolve().parents[1]
BUSY_MB = 1500  # more GPU memory than this in use means another job is running
QUIET_MB, QUIET_PERCENT = 1000, 15  # for timing. The Windows desktop alone was seen using about 300 MB


def gpu_memory_used() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def wait_for_gpu(limit_hours: float) -> None:
    """Two jobs on an 8 GB card do not fail under WSL2, they both crawl. So wait for our turn."""
    start = time.time()
    while (used := gpu_memory_used()) is not None and used > BUSY_MB:
        if time.time() - start > limit_hours * 3600:
            raise SystemExit(f"the GPU was still busy ({used} MB) after {limit_hours} h")
        print(f"{time.strftime('%H:%M')} GPU busy ({used} MB used), waiting", flush=True)
        time.sleep(120)


def gpu_load() -> tuple[int, int] | None:
    """(memory in MB, percent busy)"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        memory, percent = out.splitlines()[0].split(",")
        return int(memory), int(percent)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def wait_for_quiet_gpu(limit_hours: float, readings: int = 3) -> bool:
    """Timing next to another job measures the other job. Wait for several quiet readings in a row."""
    start, quiet = time.time(), 0
    while quiet < readings:
        load = gpu_load()
        if load is None:
            return True  # no nvidia-smi: nothing to wait for
        quiet = quiet + 1 if load[0] <= QUIET_MB and load[1] <= QUIET_PERCENT else 0
        if quiet == 0:
            if time.time() - start > limit_hours * 3600:
                print(f"the GPU never became quiet (last: {load[0]} MB, {load[1]}% busy); not timing", flush=True)
                return False
            print(f"{time.strftime('%H:%M')} waiting for a quiet GPU to time on ({load[0]} MB, {load[1]}% busy)", flush=True)
        time.sleep(10 if quiet else 60)
    return True


def stage_key(name: str, command: list[str], checkpoint: Path) -> dict:
    """What a finished stage was made from. If any of it changes, the stage runs again."""
    after_training = name not in ("preprocess", "sanity", "train")
    return {"command": [str(c) for c in command[1:]],
            "checkpoint": file_hash(checkpoint) if after_training and checkpoint.exists() else None}


def run_stage(name: str, commands: list[list[str]], run: Path, attempts: int = 1) -> bool:
    done, log = run / "stages" / f"{name}.json", run / "logs" / f"{name}.log"
    key = stage_key(name, [str(c) for command in commands for c in command], run / "best.pt")
    if done.exists() and json.loads(done.read_text()) == key:
        print(f"{name}: already done", flush=True)
        return True
    for attempt in range(1, attempts + 1):
        start = time.time()
        print(f"{time.strftime('%H:%M')} {name}: started" + (f" (attempt {attempt})" if attempt > 1 else ""), flush=True)
        with log.open("a") as file:
            ok = all(subprocess.run([str(c) for c in command], cwd=REPO, stdout=file, stderr=subprocess.STDOUT).returncode
                     == 0 for command in commands)
        print(f"{time.strftime('%H:%M')} {name}: {'done' if ok else 'FAILED'} after "
              f"{(time.time() - start) / 60:.1f} min, log in {log}", flush=True)
        if ok:
            done.write_text(json.dumps(key) + "\n")
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v1")
    parser.add_argument("--data", type=Path, default=Path.home() / "data/comma2k19")
    parser.add_argument("--split", type=Path, default=REPO / "splits/chunks1-3.json")
    parser.add_argument("--wait-hours", type=float, default=12.0, help="how long to wait for a busy GPU")
    parser.add_argument("train_options", nargs="*", help='options for scripts/train.py, after "--"')
    args = parser.parse_args()

    run, data, split = REPO / "runs" / args.run, args.data.expanduser().resolve(), args.split.resolve()
    chunks = sorted(p for p in data.glob("Chunk_*") if p.is_dir())
    if not chunks:
        raise SystemExit(f"no Chunk_* folders under {data}")
    for folder in ("stages", "logs"):
        (run / folder).mkdir(parents=True, exist_ok=True)

    def script(name: str, *options) -> list:
        return [sys.executable, REPO / "scripts" / f"{name}.py", *options]

    where = ["--data", data, "--split", split]
    named = ["--run", args.run]
    if not run_stage("preprocess", [script("preprocess_chunk", c) for c in chunks], run, attempts=2):
        raise SystemExit("preprocessing failed")
    wait_for_gpu(args.wait_hours)
    if not run_stage("sanity", [script("overfit", *where)], run):
        raise SystemExit("the model cannot memorise 16 examples, so a long run would be wasted")
    # Training continues from its last finished epoch, so trying again after a crash is cheap.
    if not run_stage("train", [script("train", *named, *where, *args.train_options)], run, attempts=4):
        raise SystemExit("training failed")
    results = {"evaluate": run_stage("evaluate", [script("evaluate", *named, *where)], run)}
    results["mine"] = results["evaluate"] and run_stage("mine", [script("mine_failures", *named, "--split", split)], run)
    results["export"] = wait_for_quiet_gpu(args.wait_hours) and run_stage("export", [script("export", *named, *where)], run)
    results["demo"] = run_stage("demo", [script("make_demo", *named, *where)], run)
    failed = [name for name, ok in results.items() if not ok]
    print(f"finished; results are in {run}" + (f"; FAILED: {failed}" if failed else ""), flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
