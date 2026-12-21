"""Long context: decode speed, memory and swap as one sequence grows.

One cache (capped at the model's max context, buffers growing per band) is filled
with the evaluation text repeated, in 512-token chunks, up to each of --lengths;
at each length it greedy-decodes --warmup tokens untimed (the first step at a new
buffer size grows the cache and traces the compiled step; reported separately as
warmup_s), then --tokens tokens with the pipelined loop, timed. Per
length it reports decode tok/s, prompt tok/s for the stretch since the previous
length, the cache's capacity and size, MLX's active and cache memory, the OS's
available memory, how much of the host tables is in RAM (mincore), and what the
system swapped out during that stretch (must be 0 for the speed to count).

--pressure-gb N starts a second process that holds N GB (every page written)
for the whole run, to see how the engine behaves when another program needs the
memory: whether file-backed host tables get evicted instead of the system
swapping.

--kv-bits 8 keeps the attention cache at 8 bits (Options(kv_bits=8)).

usage: python bench/long_context.py MODEL_DIR [--lengths 32768 65536 131072] [--tokens 200] [--warmup 4] [--pressure-gb 0]
                                    [--kv-bits 0]
"""

import argparse
import ctypes
import json
import mmap
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bench.decode import swapped_out_bytes  # noqa: E402
from breakaway.engine import prefill  # noqa: E402
from breakaway.load import load  # noqa: E402
from breakaway.models import package_for  # noqa: E402
from breakaway.runtime import available_memory  # noqa: E402
from breakaway.tables import safetensors_index  # noqa: E402
from tests.reference import DATA  # noqa: E402

HOLDER = """
import sys, time, numpy as np
held = [np.ones(1 << 27) for _ in range(int(float(sys.argv[1]) * 8))]  # 1 GiB each, written
print("holding", flush=True)
time.sleep(1e6)
"""


def resident_bytes(entries) -> int:
    """Bytes of these checkpoint tensors currently in RAM (mincore over a fresh map)."""
    libc, page, total = ctypes.CDLL(None), mmap.PAGESIZE, 0
    for e in entries:
        size = int(np.prod(e["shape"])) * {"U32": 4, "I32": 4, "BF16": 2, "F16": 2, "F32": 4, "U8": 1}[e["dtype"]]
        mm = np.memmap(e["file"], dtype=np.uint8, mode="r", offset=e["offset"], shape=(size,))
        start = mm.ctypes.data - mm.ctypes.data % page
        n = (mm.ctypes.data + size - start + page - 1) // page
        vec = (ctypes.c_char * n)()
        libc.mincore(ctypes.c_void_p(start), ctypes.c_size_t(n * page), vec)
        total += sum(b[0] & 1 for b in vec) * page
        del mm
    return total


def decode(model, cache, y, n):
    t0 = time.perf_counter()
    nxt = mx.argmax(model.forward(y, cache), -1)
    mx.async_eval(nxt)
    for _ in range(n - 1):
        y = nxt
        nxt = mx.argmax(model.forward(y, cache), -1)
        mx.async_eval(nxt)
        y.item()
    nxt.item()
    return n / (time.perf_counter() - t0), nxt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536, 131072])
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--warmup", type=int, default=4, help="untimed decode steps before the timed ones")
    p.add_argument("--pressure-gb", type=float, default=0)
    p.add_argument("--kv-bits", type=int, choices=(0, 8), default=0)
    args = p.parse_args()

    ids = json.loads((DATA / "eval_ids.json").read_text())
    text = (ids * (max(args.lengths) // len(ids) + 1))[: max(args.lengths)]
    package = package_for(Path(args.model_dir))
    model = load(Path(args.model_dir), options=package.Options(kv_bits=args.kv_bits))
    is_host = getattr(package, "is_host_tensor", lambda name: False)
    host = [e for name, e in safetensors_index(Path(args.model_dir)).items() if is_host(name)]

    holder = None
    if args.pressure_gb:
        holder = subprocess.Popen(
            [sys.executable, "-c", HOLDER, str(args.pressure_gb)], stdout=subprocess.PIPE, text=True
        )
        holder.stdout.readline()
    try:
        cache = model.make_cache(model.max_context)
        done = 0
        for length in args.lengths:
            swap0 = swapped_out_bytes()
            todo = length - cache.position
            t = time.perf_counter()
            logits = prefill(model, mx.array(text[done : done + todo])[None], cache)
            mx.eval(logits)
            prompt_tps = todo / (time.perf_counter() - t)
            done += todo
            mx.clear_cache()
            y = mx.argmax(logits, -1)
            t = time.perf_counter()
            if args.warmup:
                _, y = decode(model, cache, y, args.warmup)
            warmup_s = time.perf_counter() - t
            tps, _ = decode(model, cache, y, args.tokens)
            print(
                json.dumps(
                    {
                        "context": length,
                        "decode_tok_s": round(tps, 1),
                        "prompt_tok_s": round(prompt_tps),
                        "warmup_s": round(warmup_s, 3),
                        "capacity": cache.capacity,
                        "cache_gb": round(cache.nbytes / 1e9, 2),
                        "mlx_active_gb": round(mx.get_active_memory() / 1e9, 1),
                        "mlx_cache_gb": round(mx.get_cache_memory() / 1e9, 2),
                        "available_gb": round(available_memory() / 1e9, 1),
                        "host_tables_resident_gb": round(resident_bytes(host) / 1e9, 2),
                        "pressure_gb": args.pressure_gb,
                        "swapped_out_mb": round((swapped_out_bytes() - swap0) / 1e6),
                    }
                ),
                flush=True,
            )
    finally:
        if holder:
            holder.kill()


if __name__ == "__main__":
    main()
