"""Prompt pass: peak memory, speed and swap at long prompt lengths.

The prompt is the frozen evaluation text repeated to each length (only the length
matters here). --chunk sets how many tokens go through forward() per call
(breakaway.engine.prefill); 0 sends the whole prompt in one call. Peak growth is
the high-water mark above the memory in use before the prompt (weights, already
made resident by a short warm-up, and the empty cache). Stops after the first length that swaps: past that point it
measures the disk.

usage: python bench/prefill.py MODEL_DIR [--lengths 8192 16384] [--chunk 512]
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

from breakaway.engine import prefill  # noqa: E402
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
    p.add_argument("--chunk", type=int, default=512, help="tokens per forward call; 0 = whole prompt")
    p.add_argument("--max-len", type=int, default=32768)
    args = p.parse_args()
    model = load(Path(args.model_dir))
    text = json.loads((DATA / "eval_ids.json").read_text())
    # Weights load lazily: run a short prompt first so they are resident before measuring.
    mx.eval(model.forward(mx.array(text[:64])[None], model.make_cache(64)))
    mx.clear_cache()
    for n in args.lengths:
        ids = mx.array((text * (n // len(text) + 1))[:n])[None]
        cache = model.make_cache(max(args.max_len, n))
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        swap0 = swapped_out_bytes()
        t = time.perf_counter()
        prefill(model, ids, cache, args.chunk or n)
        mx.synchronize()
        seconds = time.perf_counter() - t
        swap = (swapped_out_bytes() - swap0) / 1e6
        print(json.dumps({"prompt": n, "chunk": args.chunk or n, "tok_s": round(n / seconds),
                          "peak_growth_gb": round((mx.get_peak_memory() - base) / 1e9, 2),
                          "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
                          "swapped_out_mb_during_run": round(swap, 1)}), flush=True)
        del cache
        mx.clear_cache()
        if swap > 0:
            print("stopping: this length swapped", flush=True)
            break


if __name__ == "__main__":
    main()
