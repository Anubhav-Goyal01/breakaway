# breakaway

breakaway runs Qwen4-35B-A3B on Apple Silicon Macs and serves it over the Anthropic Messages API,
so Claude Code can use it as a local backend. It is built on [MLX](https://github.com/ml-explore/mlx)
and written for this one model.

This is an early release. It has been tested on one Mac, an M5 Pro with 48 GB of memory, on macOS
27.2. [RAM tiers: the smallest Mac expected to work, from the release run.] Setting it up needs
about 70 GB of free disk space, and about 34 GB stays in use afterwards.

Qwen4-35B-A3B is a mixture-of-experts model. All 35B parameters must fit in memory, but each token
uses only about 3B of them, so it decodes fast for its size. breakaway has its own GPU kernels for
the model's layers. With `--mtp`, it also uses the model's MTP (multi-token prediction) head for
speculative decoding: the head drafts the next token, and the main model verifies the draft in the
same forward pass as its own token. The server keeps the prompt cache of two conversations, so a
follow-up request only processes its new tokens.

[One decode number against oMLX and mlx-lm on the same weights, from the release run, linked to
Speed. If oMLX is faster, say so here.]

## Install

You need [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/Anubhav-Goyal01/breakaway && cd breakaway
uv sync --extra server
uv run python tools/prepare_qwen4.py models/qwen4 --delete-source
```

`prepare_qwen4.py` downloads [unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
(34.5 GB, at a pinned revision) and writes a copy in the layout breakaway loads, into `models/qwen4`.
It needs the download and the copy on disk at once. `--delete-source` removes the download once the
copy loads. Leave it out to keep the download in the Hugging Face cache.

## Run

```sh
uv run python -m breakaway.server models/qwen4 --mtp models/qwen4/model-mtp.safetensors
```

The first start reads the weights from disk and takes about [N] seconds. When it is ready it prints
`breakaway: serving ... on http://127.0.0.1:8080`. Ctrl-C stops it. Leave out `--mtp` to run
without speculative decoding.

To check that it works:

```sh
curl -s 127.0.0.1:8080/v1/messages -H 'content-type: application/json' -d '{
  "model": "qwen4", "max_tokens": 64, "thinking": {"type": "disabled"},
  "messages": [{"role": "user", "content": "Say hi."}]}'
```

The reply should hold one text block. Thinking is on unless a request turns it off, as this one does.

The server handles `POST /v1/messages`, streamed or not, and `POST /v1/messages/count_tokens`, with
text, thinking and tool use. The model name in a request is ignored, and every request goes to
Qwen4. The model reads text only, so images and PDFs in a request are replaced with a short note.

The server runs one request at a time, and others wait in a queue. It has no authentication and
listens on 127.0.0.1. Don't use `--host` to put it on a network you don't trust.

## Use it with Claude Code

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_MODEL=qwen4 ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4 \
ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4 ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000 \
CLAUDE_CODE_EFFORT_LEVEL=low CLAUDE_CODE_SUBAGENT_EFFORT=low \
CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

Point every model alias at qwen4. Otherwise a subagent that asks for sonnet or opus sends a Claude
model name, and Claude Code sizes its context for that model instead of for this server.
`CLAUDE_CODE_MAX_CONTEXT_TOKENS` must not be larger than the server's `--max-len`, which is 65,536
by default.

Claude Code sends an effort level with every request, high unless you set it. At low effort the
model thinks less, and that is how my Claude Code sessions were run. Claude Code also puts a header
at the start of the prompt that changes with every request. That defeats the server's prompt cache,
so `CLAUDE_CODE_ATTRIBUTION_HEADER=0` turns it off.

## Speed

[Same-sitting table on the shipped file, from the release run: mlx-lm, oMLX, Ollama, Strata,
breakaway, breakaway with `--mtp`. Date, commit, Mac, macOS, weights and revision, method, and the
command that reproduces it. Ollama runs a different 4-bit format, so its row compares the engine and
the quantization together. Where breakaway is slower, say so.]

## Known issues

- On agent tasks the model sometimes thinks for 10,000 tokens or more. By default the server ends
  thinking after 6,144 tokens. Change that with `--think-budget` (0 turns the limit off).
- At 32K tokens of context, greedy output with `--mtp` can differ from greedy output without it.
  The two paths round differently, so a near tie between two tokens can go either way.
- Three tests in `tests/test_quality.py` fail on this release. In all three, top-1 agreement with
  mlx-lm and KL divergence are within their limits, and perplexity is not. Each limit is twice the
  gap between mlx-lm with and without its fast kernels. The perplexity gap is about 3 times its
  limit with the prompt fed in 512-token chunks, slightly over it on positions 100 to 399, and about
  13 times it when drafts are verified at 8K of context (about 1.6 times at 64K). The cause is not
  known yet.
- Loading peaks at 34.3 GB. [Peak while serving with `--mtp` at the default settings, from the
  release run.] In Claude Code sessions with `--max-len 98304`, the peak was 37.1 GB and macOS
  swapped about 3 GB.

## Uninstall

Stop the server and delete the `breakaway` folder. The prepared weights are inside it, in `models/`.
If you prepared without `--delete-source`, also delete
`~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-MLX-4bit`.

## Problems

Open an issue at https://github.com/Anubhav-Goyal01/breakaway/issues. Include the server command and
its output, and your Mac's chip, memory and macOS version.

## Development

Tests, benchmarks and how to add a model are in [docs/development.md](docs/development.md).

## Credits

I built breakaway with Claude Code.

- [MLX](https://github.com/ml-explore/mlx) (MIT) is the framework. Several kernels reproduce MLX's
  own GPU kernels exactly; `NOTICE` lists each one.
- [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT): the sparse attention and gated delta rule
  kernels are ported from it, the checkpoint preparation follows its loader, and the tests compare
  against it.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0): the model, its MTP head
  and its chat template. [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit) made the
  4-bit MLX file.
- [oMLX](https://github.com/jundot/omlx) (Apache-2.0): two ideas, credited in the files that use
  them. One is fusing the query and key norms with RoPE in a single kernel. The other is grouping
  expert rows in the verify pass. No oMLX code is included.
- Papers: speculative sampling ([Leviathan et al.](https://arxiv.org/abs/2211.17192),
  [Chen et al.](https://arxiv.org/abs/2302.01318)), multi-token prediction
  ([Gloeckle et al.](https://arxiv.org/abs/2404.19737)), gated delta networks
  ([Yang et al.](https://arxiv.org/abs/2412.06464)) and hyper-connections
  ([Zhu et al.](https://arxiv.org/abs/2409.19606)).

## License

MIT, see `LICENSE`. `NOTICE` lists the code this project reproduces from others.

The model weights are not part of this repository and are under their own license (Apache-2.0).
breakaway is an independent project and is not affiliated with Apple, Anthropic, Qwen or Unsloth.
