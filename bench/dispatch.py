"""Measure the fixed cost of one GPU job, split into host build time and GPU time.

A chain of tiny element-wise ops on a small array: almost no memory traffic, so
the cost is per-job overhead.

- build: Python time to record the ops into MLX's lazy graph (no GPU work)
- gpu:   time for mx.eval on the already-built graph (encode + run + one wait)
- synced: one wait after every op (worst case)

Each loop step is one multiply-add written as two ops. All results are medians.
"""

import argparse
import statistics
import time

import mlx.core as mx


def build(x: mx.array, steps: int) -> mx.array:
    for _ in range(steps):
        x = x * 1.0001 + 0.0001
    return x


def run(steps: int, runs: int, size: int):
    x = mx.ones((size,), dtype=mx.float32)
    mx.eval(x)
    mx.eval(build(x, steps))

    build_t, gpu_t, synced_t = [], [], []
    for _ in range(runs):
        start = time.perf_counter()
        y = build(x, steps)
        mid = time.perf_counter()
        mx.eval(y)
        end = time.perf_counter()
        build_t.append(mid - start)
        gpu_t.append(end - mid)

        y = x
        start = time.perf_counter()
        for _ in range(steps):
            y = y * 1.0001 + 0.0001
            mx.eval(y)
        synced_t.append(time.perf_counter() - start)

    med = statistics.median
    return med(build_t), med(gpu_t), med(synced_t)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--size", type=int, default=2048, help="elements per array")
    args = parser.parse_args()

    ops = 2 * args.steps
    b, g, s = run(args.steps, args.runs, args.size)
    print(f"ops: {ops}, array: {args.size} float32, median of {args.runs}")
    print(f"build:  {b * 1e3:7.2f} ms  {b / ops * 1e6:6.2f} us/op")
    print(f"gpu:    {g * 1e3:7.2f} ms  {g / ops * 1e6:6.2f} us/op")
    print(f"synced: {s * 1e3:7.2f} ms  {s / args.steps * 1e6:6.2f} us/wait (one wait per 2 ops)")


if __name__ == "__main__":
    main()
