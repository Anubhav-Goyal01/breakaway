# Development

To work on breakaway, clone it and run everything through uv, so it uses your checkout:

```sh
git clone https://github.com/Anubhav-Goyal01/breakaway && cd breakaway
uv sync --group dev
uv run breakaway setup
```

## Tests

```sh
uv sync --group dev
export BREAKAWAY_QWEN4=~/.breakaway/qwen4
export BREAKAWAY_QWEN4_MTP=~/.breakaway/qwen4/model-mtp.safetensors
uv run pytest tests/test_twin.py
uv run pytest tests/test_host_gather.py
uv run pytest tests/test_kernels.py
uv run pytest tests/test_load.py
uv run pytest tests/test_quality.py
uv run pytest --ignore=tests/test_kernels.py --ignore=tests/test_twin.py \
  --ignore=tests/test_host_gather.py --ignore=tests/test_load.py --ignore=tests/test_quality.py
```

Tests that need the model or the MTP head are skipped when these variables are not set. The tests
compare breakaway against [mlx-lm](https://github.com/ml-explore/mlx-lm) at the commit pinned in
`pyproject.toml`. They were run on a 48 GB Mac.

The tests take six runs because of memory. Each of the first four files loads mlx-lm and breakaway on
one copy of the weights. The two models need about 34 GB and the tests need more on top, so each file
gets its own process. The last run loads breakaway alone, as the server does, with the n-gram tables
read from the file. `test_quality.py` also loads breakaway alone if `~/.cache/breakaway/reference`
holds mlx-lm's outputs for your model file, about 4 GB written by `tools/freeze_reference.py`.
Otherwise it loads both and computes those outputs again.

CI runs eight test files on Linux with `BREAKAWAY_DEVICE=cpu` (see `.github/workflows/ci.yml`).
Seven need no model. The eighth, `test_server.py`, runs with only the model's tokenizer and config,
and its tests that need the weights are skipped. Run the other files on a Mac.

- `test_quality.py` is the main correctness check. It runs a fixed text through both engines and
  compares the chosen tokens, perplexity and KL divergence at every position. The limits come from
  how much mlx-lm differs from itself when its fast kernels are switched off. Each file has its own,
  under `tests/data/floors/`, and the uniform 4-bit file's are in `tests/data/noise_floor.json`.
- `test_parity.py` runs each part of the model on inputs recorded from mlx-lm and compares the
  outputs. Record the inputs with `tools/capture_reference.py` and point `BREAKAWAY_CAPTURE` at the
  file.
- `test_twin.py` checks that breakaway gives exactly mlx-lm's output when both use the same operations.
- `test_kernels.py` checks each custom GPU kernel against the MLX operations it replaces.
- `test_engine.py` checks that the compiled decode step matches the uncompiled one, and that
  restoring a snapshot puts the cache back exactly.
- `test_speculative.py` checks speculative decoding, with guesses from the draft head and copied from the context.
- `test_server.py` checks the server with the official `anthropic` client.
- `test_pool.py` checks the 16 GB setup, where routed experts are read from the file, against the
  whole model held in memory, on a small generated model. It needs no weights but it needs a Mac:
  MLX on Linux can't wrap host memory without copying it, so CI doesn't run this file.

## Benchmarks

```sh
uv run python bench/decode.py ~/.breakaway/qwen4
uv run python bench/prefill.py ~/.breakaway/qwen4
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
