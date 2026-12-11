# breakaway

A small, fast inference engine for local LLMs on Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx).

First supported model: Qwen4-35B-A3B. Early development; not usable yet.

## Setup

```sh
uv sync
```

## Tests

```sh
BREAKAWAY_QWEN4=/path/to/Qwen4-35B-A3B-4bit-text uv run pytest
```

Tests that need the model are skipped when `BREAKAWAY_QWEN4` is not set.

## Benchmarks

- `bench/bandwidth.py`: GPU memory read bandwidth.
- `bench/dispatch.py`: fixed cost of one GPU job, host build time vs GPU time.
- `bench/expert_matmul.py`: 4-bit expert matmuls at MoE sizes, one job per expert vs one grouped job.

```sh
uv run python bench/bandwidth.py
```
