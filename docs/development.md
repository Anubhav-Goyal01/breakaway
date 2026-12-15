# Development

## Tests

```sh
uv sync --extra server
BREAKAWAY_QWEN4=models/qwen4 BREAKAWAY_QWEN4_MTP=models/mtp_bf16.safetensors uv run pytest
```

Tests that need the model or the draft head are skipped when these variables are not set. Set
`BREAKAWAY_DEVICE=cpu` to run the rest on a machine without a GPU. The tests compare breakaway
against [mlx-lm](https://github.com/ml-explore/mlx-lm) at the commit pinned in `pyproject.toml`.

- `test_quality.py` is the main correctness check. It runs a fixed text through both engines and
  compares the chosen tokens, perplexity and KL divergence at every position. The allowed limits are
  in `tests/data/noise_floor.json`. They come from how much mlx-lm differs from itself when its fast
  kernels are switched off.
- `test_parity.py` runs each part of the model on inputs recorded from mlx-lm and compares the
  outputs. Record the inputs with `tools/capture_reference.py` and point `BREAKAWAY_CAPTURE` at the
  file.
- `test_twin.py` checks that breakaway gives exactly mlx-lm's output when both use the same operations.
- `test_kernels.py` checks each custom GPU kernel against the MLX operations it replaces.
- `test_engine.py` checks that the compiled decode step matches the uncompiled one, and that
  restoring a snapshot puts the cache back exactly.
- `test_speculative.py` checks speculative decoding against plain decoding.
- `test_server.py` checks the server with the official `anthropic` client.

## Benchmarks

```sh
uv run python bench/decode.py models/qwen4
uv run python bench/prefill.py models/qwen4
```

`bench/` also has scripts that measure GPU memory bandwidth, the fixed cost of starting a GPU job,
and the speed of the expert matrix multiplies.

## Using the engine API

```python
from breakaway.load import load

model = load(model_dir)
cache = model.make_cache(max_len=32768)
logits = model.forward(prompt_ids, cache)
snap = model.snapshot(cache)  # save the cache's position and state
logits = model.forward(next_ids, cache)
model.restore(cache, snap)  # go back, for example after rejected guesses
```

## Adding a model

Create a package under `breakaway/models/` that provides `Config` (with `from_file`),
`build(config, options)` and, if you want, `check_layout`. Then add its `model_type` to `REGISTRY`
in `breakaway/models/__init__.py`. `load` picks the package from `model_type` in the checkpoint's
`config.json`.

The shared code in `breakaway/runtime.py` gives every model the cache, `forward`, the compiled
one-token step, snapshot and restore. The model provides its layers and says which parts of its
state grow with each token, like the attention cache, and which are carried forward, like a
recurrent state.
