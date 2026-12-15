"""Prompt pass: peak memory, speed and swap at long prompt lengths.

The prompt is the frozen evaluation text repeated to each length (only the length
matters here). --chunk sets how many tokens go through forward() per call
(breakaway.engine.prefill); 0 sends the whole prompt in one call. Peak growth is
the high-water mark above the memory in use before the prompt (weights, already
made resident by a short warm-up, and the empty cache). Stops after the first length that swaps: past that point it
measures the disk.

Warm-up runs 2,048 tokens first. A cold first run is slow in both engines (ours
1,024 tokens: 155-206 tok/s vs ~1,270 warm; the reference 634 vs ~1,290), and one
512-token warm-up chunk was not enough, so it looks like the GPU clocking up rather
than compilation. Track 8K and 16K as the headline numbers.
--engine reference runs mlx-lm on the same prompts, in chunks of --chunk tokens
(mlx-lm's own generate uses 2,048).

usage: python bench/prefill.py MODEL_DIR [--engine ours|reference] [--lengths 8192 16384] [--chunk 2048]
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from breakaway.engine import PREFILL_CHUNK, prefill  # noqa: E402
from breakaway.load import load  # noqa: E402
from tests.reference import DATA  # noqa: E402


def swapped_out_bytes():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    return int(re.search(r"Swapouts:\s+(\d+)", out).group(1)) * page


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384])
    p.add_argument("--chunk", type=int, default=PREFILL_CHUNK, help="tokens per forward call; 0 = whole prompt")
    p.add_argument("--max-len", type=int, default=32768)
    p.add_argument("--engine", default="ours", choices=["ours", "reference"])
    args = p.parse_args()
    text = json.loads((DATA / "eval_ids.json").read_text())
    if args.engine == "ours":
        model = load(Path(args.model_dir))
        make_cache = lambda n: model.make_cache(max(args.max_len, n))
        run = lambda ids, cache, chunk: prefill(model, ids, cache, chunk)
    else:
        from mlx_lm import load as load_reference

        from tests.reference import set_reference_kernels

        model = load_reference(args.model_dir)[0]
        set_reference_kernels(model, True)
        make_cache = lambda n: model.make_cache()

        def run(ids, cache, chunk):
            for start in range(0, ids.shape[1], chunk):
                mx.eval(model(ids[:, start : start + chunk], cache=cache)[:, -1:])

    # Weights load lazily, and a cold GPU runs slow at first: 2,048 tokens before measuring.
    warm = 2048
    run(mx.array((text * (warm // len(text) + 1))[:warm])[None], make_cache(warm), args.chunk or warm)
    mx.clear_cache()
    for n in args.lengths:
        ids = mx.array((text * (n // len(text) + 1))[:n])[None]
        cache = make_cache(n)
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        swap0 = swapped_out_bytes()
        t = time.perf_counter()
        run(ids, cache, args.chunk or n)
        mx.synchronize()
        seconds = time.perf_counter() - t
        swap = (swapped_out_bytes() - swap0) / 1e6
        print(
            json.dumps(
                {
                    "engine": args.engine,
                    "prompt": n,
                    "chunk": args.chunk or n,
                    "tok_s": round(n / seconds),
                    "peak_growth_gb": round((mx.get_peak_memory() - base) / 1e9, 2),
                    "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
                    "swapped_out_mb_during_run": round(swap, 1),
                }
            ),
            flush=True,
        )
        del cache
        mx.clear_cache()
        if swap > 0:
            print("stopping: this length swapped", flush=True)
            break


if __name__ == "__main__":
    main()
