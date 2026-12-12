# breakaway

A small, fast inference engine for local LLMs on Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx).

First supported model: Qwen4-35B-A3B. Early development: the forward pass is complete and checked against the reference, not yet fast or served.

## Using a model

Every model provides the interface in `breakaway/engine.py`. The implementation is
shared (`breakaway/runtime.py`): forward, the compiled one-token step, snapshots and
the cache. A model supplies only its layers, its state layout (fields marked
positional or recurrent) and what its compiled step specializes on.

```python
from breakaway.load import load

model = load(model_dir)
cache = model.make_cache(max_len=32768)  # every buffer allocated once
logits = model.forward(prompt_ids, cache)  # runs at cache.position, advances it
snap = model.snapshot(cache)
logits = model.forward(next_ids, cache)  # one token: a compiled step
model.restore(cache, snap)  # back to the snapshot
```

Qwen4's cache costs 25.6 KB per token plus 64.5 MB (0.90 GB at 32,768 tokens, 1.74 GB at 65,536).

`load` picks the model from `model_type` in the checkpoint's `config.json` (registry in
`breakaway/models/__init__.py`). Long prompts go through `breakaway.engine.prefill`,
which feeds `forward` in chunks (2,048 tokens by default) so prompt memory stays flat
with length.

## Serving

`breakaway.server` speaks the Anthropic Messages API (`POST /v1/messages`, streamed
or not, and `POST /v1/messages/count_tokens`) for one model, with text and
thinking blocks and custom tools (`tool_choice` auto or none). With the model's draft head it
decodes speculatively. Prompts that extend an earlier one reuse its cache (a
snapshot holds 64.6 MB for Qwen4).

```sh
uv sync --extra server
uv run python -m breakaway.server MODEL_DIR --mtp MTP_FILE --port 8080
```

## Setup

```sh
uv sync
```

## Tests

```sh
BREAKAWAY_QWEN4=/path/to/Qwen4-35B-A3B-4bit-text uv run pytest
```

Tests that need the model are skipped when `BREAKAWAY_QWEN4` is not set. The reference
is [mlx-lm](https://github.com/ml-explore/mlx-lm) at the commit pinned in `pyproject.toml`.

- `test_parity.py`: each part on real inputs recorded from the reference; set
  `BREAKAWAY_CAPTURE` to a file from `tools/capture_reference.py`. Limits in `tests/tolerance.py`.
- `test_quality.py`: the correctness bar. Teacher-forced on a frozen text
  (`tests/data/eval_ids.json`), top-1 agreement, perplexity and per-position KL against the
  reference as it normally runs must be within the noise floor in `tests/data/noise_floor.json`
  (the reference's plain path against its own fast kernels).
- `test_twin.py`: exact match against the reference's plain path, while our engine uses the same ops.
- `test_engine.py`: the interface: compiled decode against the uncompiled path, snapshot and restore.
- `test_ngram.py`: n-gram hash constants and row ids against Qwen's original checkpoint and code.

## Tools

- `tools/capture_reference.py`: record reference inputs and outputs for the part tests.
- `tools/make_eval_text.py`, `tools/measure_noise_floor.py`: build the frozen text and the floor (run once).
- `tools/drift.py`: per-layer difference from the reference, logged, not tested.

## Benchmarks

- `bench/bandwidth.py`: GPU memory read bandwidth.
- `bench/decode.py`: decode tok/s (pipelined and synchronous), per-step build and GPU time.
- `bench/prefill.py`: prompt pass peak memory, tok/s and swap at long lengths.
- `bench/dispatch.py`: fixed cost of one GPU job, host build time vs GPU time.
- `bench/expert_matmul.py`: 4-bit expert matmuls at MoE sizes, one job per expert vs one grouped job.

```sh
uv run python bench/bandwidth.py
```
