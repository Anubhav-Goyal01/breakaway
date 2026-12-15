# breakaway

An inference engine for running Qwen4-35B-A3B on a Mac, built on [MLX](https://github.com/ml-explore/mlx).
It serves the model over the Anthropic Messages API, so Claude Code can use it as a local backend.

Qwen4-35B-A3B is a mixture-of-experts model: 35B parameters in all, but only about 3B are used for
each token, which is why it runs well on a laptop.

breakaway is faster than mlx-lm on this model. Its own GPU kernels make each decoding step cheaper.
It also uses speculative decoding: the model ships with a small extra layer, its MTP (multi-token
prediction) head, which guesses the next token. We call it the draft head. The main model checks
the guess in the same step as its own token, so a right guess gives two tokens for one step. Recent
prompts stay cached, so a follow-up request only processes the new part.

This is an early release. It has been tested on one Mac, an M5 Pro with 48 GB of memory.

## Install

You need an Apple Silicon Mac, Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/Anubhav-Goyal01/breakaway && cd breakaway
uv sync --extra server --no-dev
```

Download the model (about 20 GB) and its draft head (1.7 GB):

```sh
uvx --from huggingface_hub hf download mlx-community/Qwen4-35B-A3B-4bit-text --local-dir models/qwen4
uv run python tools/fetch_mtp.py models/mtp_bf16.safetensors
```

The 4-bit checkpoint leaves out the draft head, so `fetch_mtp.py` downloads just those weights from
Qwen's original checkpoint.

## Run

```sh
uv run python -m breakaway.server models/qwen4 --mtp models/mtp_bf16.safetensors --port 8080
```

It prints `breakaway: serving ... on http://127.0.0.1:8080` when it's ready. Ctrl-C stops it. Leave
out `--mtp` to run without speculative decoding.

To check that it works:

```sh
curl -s localhost:8080/v1/messages -H 'content-type: application/json' \
  -d '{"model": "qwen4", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}'
```

The server handles `POST /v1/messages`, streamed or not, and `POST /v1/messages/count_tokens`, with
text, thinking and tool use. The model reads text only: an image in a request is replaced with a
note saying so. The model name in a request is ignored, and every request goes to Qwen4.

## Use it with Claude Code

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_MODEL=qwen4 ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 claude
```

The server's context length is 65,536 tokens by default (`--max-len`). Keep
`CLAUDE_CODE_MAX_CONTEXT_TOKENS` at or below it.

## Speed

M5 Pro, 48 GB, MLX 0.32.5, 4-bit weights. Each run reads a 4,096-token prompt and then generates
500 tokens greedily; the numbers are the median of 3 runs.

| | decode |
|---|---|
| mlx-lm | 60.5 tok/s |
| breakaway | 77.1 tok/s |
| breakaway with `--mtp` | 91.9 tok/s |

With `--mtp`, 82% of the guesses were accepted. mlx-lm can't use this model's draft head, so it has
no row for that. Reading the prompt took 2.09 s, against 2.50 s with mlx-lm.

## Known issues

- On agent tasks the model sometimes thinks for 10,000 tokens or more. By default the server ends
  thinking after 6,144 tokens. Change that with `--think-budget` (0 turns the limit off).
- With long contexts, greedy output with `--mtp` can drift from greedy output without it. The two
  paths round differently, so a near tie between two tokens can go either way.
- Three tests in `tests/test_quality.py` fail on this release. The tokens the model picks match
  mlx-lm, but perplexity differs from mlx-lm by more than the allowed limit, by up to about 13 times
  the limit in one test.
- With `--mtp` and the default context length, the server used up to about 37 GB of memory in
  Claude Code sessions. Macs with less than 48 GB are untested.

## Development

Tests, benchmarks and how to add a model are in [docs/development.md](docs/development.md).

## How it was built

I built breakaway with Claude Code.

## Credits

- [MLX](https://github.com/ml-explore/mlx) (MIT) is the framework. Several kernels reproduce MLX's own GPU
  kernels exactly; `NOTICE` lists each one.
- [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT): the sparse attention and gated delta rule kernels are
  ported from it, and the tests compare against it.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0): the model, its draft head and its chat
  template.
- [oMLX](https://github.com/jundot/omlx) (Apache-2.0): two ideas, running the query and key norms together with
  rope in one kernel, and grouping expert rows when checking guesses. No oMLX code is included.
- Papers: speculative sampling ([Leviathan et al.](https://arxiv.org/abs/2211.17192),
  [Chen et al.](https://arxiv.org/abs/2302.01318)), multi-token prediction
  ([Gloeckle et al.](https://arxiv.org/abs/2404.19737)), gated delta networks
  ([Yang et al.](https://arxiv.org/abs/2412.06464)) and hyper-connections
  ([Zhu et al.](https://arxiv.org/abs/2409.19606)).

## License

MIT. See `LICENSE`, and `NOTICE` for the code this project reproduces from others.
