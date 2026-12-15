"""Measure the packed delta-rule kernel's threads per row (LANES) at a shape.

The best LANES depends on the head sizes and the chip; the kernel reads it from
breakaway.kernels.delta_rule.PACKED_LANES, keyed by (Dk, Dv). This times one
prompt pass's worth of the kernel (--layers calls of --tokens tokens) at every
LANES that fits, interleaved over --rounds, and prints the medians and the best.
Defaults are Qwen4's linear-attention shape.
usage: python bench/delta_lanes.py [--hk 16 --hv 32 --dk 128 --dv 128] [--layers 30] [--tokens 2304] [--rounds 9]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from breakaway.kernels.delta_rule import PACKED_LANES, delta_rule_kernel, lanes_fit  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    for name, default in (
        ("hk", 16),
        ("hv", 32),
        ("dk", 128),
        ("dv", 128),
        ("layers", 30),
        ("tokens", 2304),
        ("rounds", 9),
    ):
        p.add_argument(f"--{name}", type=int, default=default)
    a = p.parse_args()
    mx.random.seed(0)
    T = a.tokens
    q = (mx.random.normal((1, T, a.hk, a.dk)) * 0.01).astype(mx.bfloat16)
    k = (mx.random.normal((1, T, a.hk, a.dk)) / a.dk).astype(mx.bfloat16)
    v = mx.random.normal((1, T, a.hv, a.dv)).astype(mx.bfloat16)
    decay = mx.random.uniform(0.9, 1.0, (1, T, a.hv))
    beta = mx.random.uniform(0, 1, (1, T, a.hv)).astype(mx.bfloat16)
    state = mx.zeros((1, a.hv, a.dv, a.dk))
    mx.eval(q, k, v, decay, beta, state)
    options = [n for n in (1, 2, 4, 8, 16, 32) if lanes_fit(n, a.dk, a.dv)]

    def run(lanes):
        out = [delta_rule_kernel(q, k, v, decay, beta, state, lanes=lanes) for _ in range(a.layers)]
        t = time.perf_counter()
        mx.eval(out)
        return time.perf_counter() - t

    for n in options:
        run(n)  # compile
    times = {n: [] for n in options}
    for r in range(a.rounds):
        for n in options[r % len(options) :] + options[: r % len(options)]:
            times[n].append(run(n))
    ms = {n: round(statistics.median(t) * 1e3, 1) for n, t in times.items()}
    print(
        json.dumps(
            {
                "shape": {"hk": a.hk, "hv": a.hv, "dk": a.dk, "dv": a.dv},
                "layers": a.layers,
                "tokens": T,
                "median_ms": ms,
                "best": min(ms, key=ms.get),
                "stored": PACKED_LANES.get((a.dk, a.dv)),
                "device": mx.device_info().get("device_name", ""),
            }
        )
    )


if __name__ == "__main__":
    main()
