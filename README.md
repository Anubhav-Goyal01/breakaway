# breakaway

A small, fast inference engine for local LLMs on Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx).

First supported model: Qwen4-35B-A3B. Early development; not usable yet.

## Setup

```sh
uv sync
```

## Benchmarks

`bench/bandwidth.py` measures GPU memory read bandwidth, the main input to decode speed for a memory-bound model.

```sh
uv run python bench/bandwidth.py
```
