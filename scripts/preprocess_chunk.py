"""Step 3A: build the preprocessing cache for every segment of a chunk.

Usage:
    uv run python scripts/preprocess_chunk.py [CHUNK_DIR] [--workers 6] [--limit N]

Resumable: segments with a valid cache are skipped, so just rerun after an
interruption. Skipped segments (frame-count mismatch, decode errors) are listed
at the end and in CHUNK_DIR/preprocess.log.
"""

import argparse
import logging
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pathnet.preprocess import CACHE_NAME, preprocess_segment

DEFAULT_CHUNK = Path.home() / "data/comma2k19/Chunk_1"


def run_one(segment: Path) -> tuple[Path, str, float, float]:
    """Process one segment in a worker; return (segment, status, seconds, peak RAM in MB)."""
    start = time.time()
    try:
        status = preprocess_segment(segment)
    except Exception as e:  # a broken video must not stop the whole run
        status = f"skipped: error: {type(e).__name__}: {e}"
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return segment, status, time.time() - start, peak_mb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chunk", nargs="?", type=Path, default=DEFAULT_CHUNK)
    parser.add_argument("--workers", type=int, default=6, help="segments decoded at once")
    parser.add_argument("--limit", type=int, help="only the first N segments")
    args = parser.parse_args()

    log_path = args.chunk / "preprocess.log"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
    )
    log = logging.getLogger("preprocess")

    segments = sorted(p.parent for p in args.chunk.glob("*/*/global_pose"))[: args.limit]
    log.info("%d segments, %d workers", len(segments), args.workers)

    start = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, s) for s in segments]
        for i, fut in enumerate(as_completed(futures), 1):
            seg, status, secs, peak_mb = fut.result()
            results.append((seg, status, secs))
            log.info("[%3d/%d] %-8s %5.1fs  peak %4.0f MB  %s/%s",
                     i, len(segments), status.split(":")[0], secs, peak_mb, seg.parent.name, seg.name)
            if status.startswith("skipped"):
                log.warning("    %s", status)

    total_bytes = sum((s / CACHE_NAME).stat().st_size for s in segments if (s / CACHE_NAME).exists())
    built = [secs for _, st, secs in results if st == "done"]
    skipped = [(s, st) for s, st, _ in results if st.startswith("skipped")]
    log.info("finished in %.1f min: %d built, %d already cached, %d skipped",
             (time.time() - start) / 60, len(built),
             sum(st == "exists" for _, st, _ in results), len(skipped))
    if built:
        log.info("time per built segment (one worker): %.1fs average", sum(built) / len(built))
    log.info("cache on disk for these segments: %.2f GB", total_bytes / 1e9)
    for seg, st in skipped:
        log.info("SKIPPED %s/%s: %s", seg.parent.name, seg.name, st)


if __name__ == "__main__":
    main()
