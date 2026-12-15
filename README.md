# breakaway

breakaway runs Qwen4-35B-A3B on Apple Silicon Macs and serves it over the Anthropic Messages API,
so Claude Code can use it as a local backend. It is built on [MLX](https://github.com/ml-explore/mlx)
and written for this one model.

This is an early release. It has been tested on one Mac, an M5 Pro with 48 GB of memory, on macOS
27.2. [RAM tiers: the smallest Mac expected to work, from the release run.] Setting it up needs
about 70 GB of free disk space, and about 34 GB stays in use afterwards.

Qwen4-35B-A3B is large, but for each token (a word or part of one) it uses only about 3B of its 35B
parameters, so it runs fast for its size. breakaway adds its own GPU code for the model's layers.
With `--mtp` it also uses a small extra layer that ships with the model, the MTP head, to guess the
next token. The full model checks the guess while it works on its own token, so a right guess comes
almost free. This is called speculative decoding. The server also remembers the last two
conversations, so a follow-up request only processes what is new.

[One decode number against oMLX and mlx-lm on the same weights, from the release run, linked to
Speed. If oMLX is faster, say so here.]

## How it was built

I built breakaway with Claude Code. The ideas and the direction were mine, and so were the rules for
how it's tested.

With breakaway's own GPU kernels turned off, its output matches mlx-lm's reference implementation
bit for bit. With them on, it has to stay within twice the difference between mlx-lm's own fast and
plain modes, and that limit is never moved to make a test pass. Where it misses today is listed
under Known issues. The tests are in `tests/` and the benchmarks in `bench/`, so you can check both
yourself.

If you'd rather not use AI-written code, breakaway is not for you.

## Install

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/) (or pipx).

```sh
uv tool install breakaway
breakaway setup
```

`breakaway setup` downloads [unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
(34.5 GB, at a pinned revision) and writes a copy in the layout breakaway loads, into
`~/.breakaway/qwen4`. It needs the download and the copy on disk at once, then deletes the download.
`--keep-download` keeps it in the Hugging Face cache. `--model-dir`, before the command, puts the
model somewhere else.

## Use it with Claude Code

```sh
breakaway claude
```

This starts the server if it isn't running, waits for the model to load, and opens Claude Code
pointed at it. The first start reads the weights from disk and takes about [N] seconds. Several
Claude Code sessions can share the server, and it stops when the last one exits; `breakaway stop`
stops it sooner. Options it doesn't know, like `--resume`, go to Claude Code. If another program
already uses port 8080, pass `--port`.

It sets these for Claude Code, unless you have set them yourself:

- Every model alias (`ANTHROPIC_MODEL` and the opus, sonnet and haiku defaults) to qwen4. Otherwise
  a subagent that asks for sonnet or opus sends a Claude model name, and Claude Code sizes its
  context for that model instead of for this server.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536`, the server's context length, and
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000`.
- `CLAUDE_CODE_EFFORT_LEVEL=low` and `CLAUDE_CODE_SUBAGENT_EFFORT=low`. Claude Code asks for high
  effort unless you set it. At higher effort the model thinks longer, so each turn takes longer. My
  Claude Code sessions ran at low effort.

## Run the server on its own

```sh
breakaway serve
```

When it is ready it prints `breakaway: serving ... on http://127.0.0.1:8080`. Ctrl-C stops it.
`--no-mtp` runs it without speculative decoding, and `breakaway serve --help` lists the rest.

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

The server runs one request at a time, and others wait in a queue. It listens on 127.0.0.1 and only
answers clients on this Mac. To reach it from another machine, set a key with `BREAKAWAY_API_KEY`
and pass `--host`; clients then send the key as their API key. See [SECURITY.md](SECURITY.md).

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

```sh
uv tool uninstall breakaway
rm -rf ~/.breakaway
```

If you used `--keep-download`, also delete `~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-MLX-4bit`.

## Problems

Run `breakaway doctor`. It prints your Mac, the versions and the model's state, and a link that
opens an issue with them filled in. Add the command you ran and its output.

## Development

Tests, benchmarks and how to add a model are in [docs/development.md](docs/development.md).

## Credits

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
