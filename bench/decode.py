"""Decode speed and per-step cost: our engine and the reference (mlx-lm) on the
same prompt and the same loop.

Per engine: prompt the first --prompt tokens of tests/data/eval_ids.json, then
greedy-decode --tokens tokens. Reports medians over --runs warm runs:
- tok/s with a pipelined loop (next step queued before waiting, as mlx-lm does)
- tok/s with a synchronous loop (each step finished before the next is built)
- one step: kernel-type graph ops, Python build time, GPU time

Only the engine being measured is loaded. "swapped_out_mb_during_run" is what
the system swapped out while this engine ran (growth, not the system total). It
must be 0 for the numbers to count: a run that swaps measures the disk.

usage: python bench/decode.py MODEL_DIR [--engine ours|reference|both]
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.reference import DATA, our_step, reference_step, set_reference_kernels  # noqa: E402

VIEW = {
    "Broadcast",
    "Reshape",
    "ExpandDims",
    "Squeeze",
    "Slice",
    "Transpose",
    "StopGradient",
    "AsStrided",
    "Flatten",
    "Unflatten",
}


def greedy(logits):
    return mx.argmax(logits[:, -1, :], axis=-1)[:, None]


def swapped_out_bytes():
    """Bytes the system has swapped out since boot (vm_stat pages x page size)."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    return int(re.search(r"Swapouts:\s+(\d+)", out).group(1)) * page


def prompt_then(step, prompt):
    y = greedy(step(prompt))
    mx.eval(y)
    mx.clear_cache()  # the prompt pass leaves large buffers cached; decode does not need them
    return y


def decode_tps(step, prompt, n):
    y = prompt_then(step, prompt)
    t0 = time.perf_counter()
    nxt = greedy(step(y))
    mx.async_eval(nxt)
    for _ in range(n - 1):
        y = nxt
        nxt = greedy(step(y))
        mx.async_eval(nxt)
        y.item()  # wait for the previous token, as a streaming server would
    nxt.item()
    return n / (time.perf_counter() - t0)


def decode_tps_sync(step, prompt, n):
    y = prompt_then(step, prompt)
    t0 = time.perf_counter()
    for _ in range(n):
        y = greedy(step(y))
        mx.eval(y)
    return n / (time.perf_counter() - t0)


def step_profile(step, prompt, steps=60):
    y = prompt_then(step, prompt)
    build, gpu, ops = [], [], None
    for i in range(steps):
        t0 = time.perf_counter()
        nxt = greedy(step(y))
        t1 = time.perf_counter()
        if ops is None:
            dot = Path(tempfile.mkdtemp()) / "step.dot"
            mx.export_to_dot(str(dot), nxt)
            names = [o for o in re.findall(r'label\s*=\s*"([A-Za-z_]+)', dot.read_text()) if o[0].isupper()]
            ops = {"total": len(names), "kernel_type": sum(o not in VIEW for o in names)}
            hist = {}
            for o in names:
                if o not in VIEW:
                    hist[o] = hist.get(o, 0) + 1
            ops["top"] = sorted(hist.items(), key=lambda kv: -kv[1])[:12]
        mx.eval(nxt)
        t2 = time.perf_counter()
        if i >= 10:
            build.append(t1 - t0)
            gpu.append(t2 - t1)
        y = nxt
    return {
        "build_ms": round(statistics.median(build) * 1e3, 2),
        "gpu_ms": round(statistics.median(gpu) * 1e3, 2),
        "ops": ops,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--engine", default="both", choices=["ours", "reference", "both"])
    p.add_argument("--prompt", type=int, default=2016)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-len", type=int, default=32768, help="our cache size, in tokens")
    args = p.parse_args()
    prompt = mx.array(json.loads((DATA / "eval_ids.json").read_text())[: args.prompt])[None]
    names = ["reference", "ours"] if args.engine == "both" else [args.engine]
    for name in names:
        if name == "reference":
            from mlx_lm import load as load_reference

            model = load_reference(args.model_dir)[0]
            set_reference_kernels(model, True)
            make = partial(reference_step, model)
        else:
            from breakaway.load import load

            model = load(Path(args.model_dir))
            make = partial(our_step, model, args.max_len)
        mx.reset_peak_memory()
        swap0 = swapped_out_bytes()
        t = time.perf_counter()
        decode_tps(make(), prompt, 8)  # warm-up (and compile, if any)
        warm_s = time.perf_counter() - t
        tps = [decode_tps(make(), prompt, args.tokens) for _ in range(args.runs)]
        sync = [decode_tps_sync(make(), prompt, args.tokens) for _ in range(args.runs)]
        prof = step_profile(make(), prompt)
        print(
            json.dumps(
                {
                    "engine": name,
                    "prompt": args.prompt,
                    "decode_tok_s": round(statistics.median(tps), 1),
                    "runs": [round(x, 1) for x in tps],
                    "decode_tok_s_sync": round(statistics.median(sync), 1),
                    "runs_sync": [round(x, 1) for x in sync],
                    "warmup_s": round(warm_s, 1),
                    **prof,
                    "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
                    "swapped_out_mb_during_run": round((swapped_out_bytes() - swap0) / 1e6, 1),
                }
            ),
            flush=True,
        )
        del model, make
        mx.clear_cache()


if __name__ == "__main__":
    main()
