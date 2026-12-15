# breakaway

A small, fast inference engine for local LLMs on Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx).

First supported model: Qwen4-35B-A3B (4-bit). breakaway serves it over the Anthropic Messages API, so
Claude Code and the official SDKs can use it as a local backend. It decodes speculatively with
the model's own draft head and reuses cached prompts across requests.

Status: early. Outputs are checked against [mlx-lm](https://github.com/ml-explore/mlx-lm) by the test suite (see Tests).
Tested on one machine, an M5 Pro with 48 GB.

## Quickstart

```sh
git clone https://github.com/Anubhav-Goyal01/breakaway && cd breakaway
uv sync --extra server

# the 4-bit weights (about 20 GB)
uvx --from huggingface_hub hf download mlx-community/Qwen4-35B-A3B-4bit-text --local-dir models/qwen4
# the draft head for speculative decoding (1.72 GB, byte ranges of Qwen's original checkpoint)
uv run python tools/fetch_mtp.py models/mtp_bf16.safetensors

uv run python -m breakaway.server models/qwen4 --mtp models/mtp_bf16.safetensors --port 8080
```

Without `--mtp` the server decodes one token per step, without speculation.

### With Claude Code

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_MODEL=qwen4 ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 claude
```

The server serves one model whatever the request names. Its context is `--max-len` tokens
(65,536 by default); keep `CLAUDE_CODE_MAX_CONTEXT_TOKENS` at or under it.

## Speed

M5 Pro 48 GB, MLX 0.32.5, greedy, 4,096-token prompt:

| | prompt (4,096 tokens) | decode |
|---|---|---|
| mlx-lm (reference) | 2.50 s | 60.5 tok/s |
| breakaway, plain | 2.09 s | 77.1 tok/s |
| breakaway, speculative | | 91.9 tok/s (0.82 of drafts accepted) |

In Claude Code sessions (prompts of 20K to 90K tokens, sampled), decode ran at a median
86 tok/s over 194 requests.

## Known issues

- Long thinking. The model can think for 10,000+ tokens on agentic requests. The server closes
  thinking after `--think-budget` tokens (6,144 by default; a request's `thinking.budget_tokens`
  overrides it, 0 turns it off) and the model answers. Where the long thinking comes from is being measured.
- At 32K tokens of context, speculative greedy output can differ from plain greedy output
  after some tokens (each step is checked against the model, so this is a numerics question, not
  lost quality); under investigation.
- Three of the quality tests in `tests/test_quality.py` fail on this release, by small margins:
  a long text read in 512-token pieces, a short text, and checking drafted tokens at 8K tokens of
  context. In all three, agreement with mlx-lm on the chosen tokens is within the limit. Only
  perplexity is over it. The cause is being tracked down.
- `--fallback` is experimental.
- Memory: the model, its draft head, the n-gram tables (memory-mapped) and two 64K cache slots fit in
  48 GB. Smaller machines are untested.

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

- `tools/fetch_mtp.py`: download Qwen4's draft head (`--plan-only` lists it without downloading).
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

## How it was built

Most of this code was written with Claude Code. I set the direction and made the decisions.
Each release runs the full test suite first, and tests that still fail are listed under Known
issues. The tests compare each part of the model with mlx-lm, and most of the custom GPU kernels
must give exactly the same numbers as MLX's own operations. The
scripts in `bench/` let you measure the speed on your own Mac.

## Credits

breakaway stands on other people's work. What came from where, file by file, is in `NOTICE`.

- [MLX](https://github.com/ml-explore/mlx) (MIT): the framework. Several kernels reproduce MLX's own Metal
  kernels so their results are bit for bit the same (`NOTICE` lists each one).
- [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT): the sparse-attention and gated delta rule kernels are
  ported from it, and it is the reference the tests check against.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0): the model, its n-gram hash
  constants, its chat template and its MTP head.
- [oMLX](https://github.com/jundot/omlx) (Apache-2.0): ideas, credited where used (the q/k norm and rope fusion,
  grouping a checking call's expert rows). No oMLX code is included.
- Papers: speculative sampling (Leviathan et al., [arXiv:2211.17192](https://arxiv.org/abs/2211.17192);
  Chen et al., [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)); multi-token prediction (Gloeckle et al.,
  [arXiv:2404.19737](https://arxiv.org/abs/2404.19737)); gated delta networks (Yang et al.,
  [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)); hyper-connections (Zhu et al.,
  [arXiv:2409.19606](https://arxiv.org/abs/2409.19606)).

## License

MIT, see `LICENSE`.
