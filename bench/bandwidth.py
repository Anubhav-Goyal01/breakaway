"""Measure GPU memory read bandwidth.

Decode speed for a memory-bound model is roughly bandwidth divided by the bytes
read per token, so this is the first number to know on a new machine.

Method: allocate an array larger than the chip's caches, reduce it on the GPU
(every byte is read once), and report the best of several runs.
"""

import argparse
import time

import mlx.core as mx


def measure(size_gb: float, runs: int) -> float:
    n = int(size_gb * 1e9 / 4)
    x = mx.random.uniform(shape=(n,), dtype=mx.float32)
    mx.eval(x)
    mx.eval(x.sum())

    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        mx.eval(x.sum())
        best = min(best, time.perf_counter() - start)
    return size_gb / best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size-gb", type=float, default=4.0)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument(
        "--gb-per-token",
        type=float,
        help="bytes read per decoded token, to print tokens/s at one token per read",
    )
    args = parser.parse_args()

    bandwidth = measure(args.size_gb, args.runs)
    print(f"bandwidth: {bandwidth:.0f} GB/s")
    if args.gb_per_token:
        print(f"tokens/s at one token per read: {bandwidth / args.gb_per_token:.0f}")


if __name__ == "__main__":
    main()
