# breakaway

Run Qwen4-35B-A3B on your Mac as Claude Code's model. breakaway is built on
[MLX](https://github.com/ml-explore/mlx), with its own GPU kernels and speculative decoding, and
serves the Anthropic Messages API.

<img src="https://raw.githubusercontent.com/Anubhav-Goyal01/breakaway/main/docs/images/demo.gif" alt="Claude Code on breakaway fixing a failing test" width="100%">

Recorded at real speed, with the server already running.

```sh
uv tool install breakaway
breakaway setup     # downloads the model, 34.5 GB
breakaway claude    # opens Claude Code on it
```

It needs an Apple Silicon Mac with at least 48 GB of memory. Support for 32 GB Macs is under
development. This is an early release, tested on one Mac: an M5 Pro with 48 GB, on macOS 27.2.
Chips before the M5 haven't been tested on real hardware (see Known issues).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Anubhav-Goyal01/breakaway/main/docs/images/speed-dark.png">
  <img src="https://raw.githubusercontent.com/Anubhav-Goyal01/breakaway/main/docs/images/speed-light.png" alt="Tokens per second with sampling: breakaway against oMLX, mlx-lm, Strata and Ollama" width="100%">
</picture>

breakaway generates 17 to 22% faster than Ollama and reaches the first token of a long prompt in
about half the time. On the same model file it is about 65% faster than mlx-lm and within about 4%
of oMLX with greedy decoding. oMLX is faster with sampling, which is what Claude Code uses: 14% on
short prompts. All the numbers are under [Speed](https://github.com/Anubhav-Goyal01/breakaway#speed).

## How it works

Qwen4-35B-A3B has 35B parameters but uses only about 3B of them for each token, so it runs fast for
its size. breakaway has its own GPU kernels for the model's layers. By default it also uses the
model's MTP head, a small extra layer that ships with the model, to guess the next token. The full
model checks the guess in the same pass as its own next token, so each right guess adds a token for
part of the cost of a step. This is speculative decoding. The server also keeps the last two
conversations cached, so a follow-up request only processes what is new.

The model takes about 34 GB of disk. About 11.5 GB of that is the model's n-gram tables, which stay
on disk and are read as needed, so about 24 GB is loaded into memory.

## Install

You need [uv](https://docs.astral.sh/uv/), which installs a suitable Python for breakaway if you
don't have one, and [Claude Code](https://code.claude.com) for `breakaway claude`. `pipx install
breakaway` works too, with Python 3.12 or newer. Setting it up needs about 70 GB of free disk space.

<details>
<summary>What setup does, and where the model goes</summary>

`breakaway setup` downloads [unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
(34.5 GB, at a pinned revision) and writes a copy in the layout breakaway loads, into
`~/.breakaway/qwen4`. It needs the download and the copy on disk at once, then deletes the download.
If the model was already in your Hugging Face cache, setup uses that copy and leaves it there.
`--keep-download` keeps a new download too. Setup uses about 6 GB of memory while it runs. If you
have a Hugging Face account, setting `HF_TOKEN` can make the download faster.

To put the model somewhere else, set `BREAKAWAY_MODEL_DIR` and keep it set for every command
(`--model-dir` before the command does the same for one run). The download still lands in the
Hugging Face cache in your home folder first, so that disk needs the 34.5 GB too.

MLX needs an Apple Silicon Mac with macOS 14 or later, so on an Intel Mac or an older macOS the
install itself fails. breakaway has only been tested on macOS 27.2. On any other machine, or a Mac
with less than 32 GB, `setup`, `serve` and `claude` stop with a message before anything is
downloaded. Between 32 and 48 GB they run with a warning, and may swap and run slowly until 32 GB
support is ready.

</details>

## Use it with Claude Code

```sh
breakaway claude
```

This starts the server if it isn't running, waits for the model to load, and opens Claude Code
pointed at it. Loading takes about 4 seconds when the model files are already in memory, and longer
after a restart. Options it doesn't know, like `--resume`, go to Claude Code. If another program
already uses port 8080, pass `--port`.

Several Claude Code sessions can share the server. If `breakaway claude` started it, it stops when
the last session exits, and `breakaway stop` stops it sooner.

`breakaway claude` starts the server with its default settings. To change them, start it yourself
with `breakaway serve` and your options, then run `breakaway claude` in another terminal, and it uses
the server that's running. If you raise `--max-len`, also set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to
match.

<details>
<summary>What <code>breakaway claude</code> sets for Claude Code</summary>

Unless you have set them yourself:

- Every model alias (`ANTHROPIC_MODEL` and the opus, sonnet and haiku defaults) to qwen4. Otherwise
  a subagent that asks for sonnet or opus sends a Claude model name, and Claude Code sizes its
  context for that model instead of for this server.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536`, the server's context length, and
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000`.
- `CLAUDE_CODE_EFFORT_LEVEL=low` and `CLAUDE_CODE_SUBAGENT_EFFORT=low`. Claude Code asks for high
  effort unless you set it. At higher effort the model thinks longer, so each turn takes longer. My
  Claude Code sessions ran at low effort.

Claude Code shows "API Usage Billing" under the model name because it is talking to an API server.
Every request goes to breakaway on your Mac, so nothing is billed.

In `claude -p` mode, Claude Code prints `[claude-code:unrecognized_model] {"model":"qwen4"}` once per
run, because it doesn't know the model's name. You can ignore it.

</details>

## Run the server on its own

```sh
breakaway serve
```

When it is ready it prints `breakaway: serving ... on http://127.0.0.1:8080`. Ctrl-C stops it.

To check that it works:

```sh
curl -s 127.0.0.1:8080/v1/messages -H 'content-type: application/json' -d '{
  "model": "qwen4", "max_tokens": 64, "thinking": {"type": "disabled"},
  "messages": [{"role": "user", "content": "Say hi."}]}'
```

The reply should hold one text block. Thinking is on unless a request turns it off, as this one does.

<details>
<summary>What the server supports, and its options</summary>

The server handles `POST /v1/messages`, streamed or not, and `POST /v1/messages/count_tokens`, with
text, thinking and tool use. The model name in a request is ignored, and every request goes to
Qwen4. The model reads text only. Image and document blocks (PDFs included) are replaced with a short
note.

The server runs one request at a time, and others wait in a queue. It listens on 127.0.0.1 and only
answers clients on this Mac. To reach it from another machine, set a key with `BREAKAWAY_API_KEY`
and pass `--host`; clients then send the key as their API key. See [SECURITY.md](https://github.com/Anubhav-Goyal01/breakaway/blob/main/SECURITY.md).

The options you are most likely to change (`breakaway serve --help` lists all of them):

- `--no-mtp` runs without speculative decoding.
- `--max-len` sets the context length in tokens (default 65,536). A longer context uses more memory,
  and on a 48 GB Mac it can make macOS swap.
- `--tables auto|file|resident` sets where the n-gram tables live. `file`, which `auto` picks on a
  48 GB Mac, reads them from disk as needed. `resident` keeps them in GPU memory, about 11.5 GB
  more, and was 3 to 13% faster in my tests where it fit. `auto` picks `resident` only when the
  model, its caches and a 4 GB margin fit in GPU memory, which should mean 64 GB of RAM or more.
  That hasn't been tested on a 64 GB Mac yet.

</details>

## Speed

<details>
<summary>All the numbers, and how they were measured</summary>

Measured on 16 December 2026 on an M5 Pro with 48 GB, macOS 27.2. Each engine ran through its own
server with thinking off, on prompts of about 2,650 and 32,560 tokens, writing up to 500 tokens.
The engines took turns, with a 20-second rest before each request. Each number is the median of
several requests, after a warm-up round that isn't counted. The two tables come from two separate
runs.

**On the same weights file**
([unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit), revision
ee9d210). Tokens per second while generating, then seconds to the first token with greedy decoding:

| | 2.6K, greedy | 2.6K, sampled | 32K, greedy | 32K, sampled | First token, 2.6K | First token, 32K |
|---|---|---|---|---|---|---|
| breakaway | 82.4 | 80.7 | 75.6 | 76.8 | 1.28 | 16.2 |
| breakaway `--no-mtp` | 58.1 | 60.0 | 59.1 | 58.8 | 1.27 | 15.5 |
| oMLX 0.8.5, MTP on | 85.9 | 91.8 | 75.3 | 79.5 | 1.22 | 14.3 |
| oMLX 0.8.5, MTP off | 67.2 | 67.4 | 63.0 | 63.0 | 1.20 | 13.7 |
| mlx-lm 7b35ab5 | 49.5 | 49.5 | ran out of memory | ran out of memory | 2.11 | ran out of memory |

**Against GGUF engines, each on its own 4-bit file** of the same model (Ollama:
`qwen4:35b-a3b-q4_K_M`; Strata: Unsloth's UD-Q4_K_XL). This compares the file and the engine
together. Same columns:

| | 2.6K, greedy | 2.6K, sampled | 32K, greedy | 32K, sampled | First token, 2.6K | First token, 32K |
|---|---|---|---|---|---|---|
| breakaway | 78.8 | 78.8 | 70.8 | 73.9 | 1.29 | 19.9 |
| Ollama 0.40.21 | 56.3 | 56.0 | 47.7 | 47.7 | 3.03 | 44.8 |
| Ollama 0.40.21, draft off | 64.5 | 65.1 | 60.6 | 60.4 | 2.79 | 38.0 |
| Strata 0.2.29, MTP on | 86.6 | 77.7 | 82.1 | 77.5 | 1.90 | 23.9 |

- Sampled requests set temperature 1.0, top-p 0.95 and top-k 20; greedy ones set temperature 0.
  Claude Code's requests are sampled.
- mlx-lm ran out of GPU memory on 32K prompts.
- oMLX read the n-gram tables from SSD, as breakaway does on a 48 GB Mac.
- Ollama drafts with the model's MTP head by default. It was faster with drafting off.
- Peak memory while serving, as macOS's `footprint` counts it: breakaway 34.0 GB, oMLX about 28 GB,
  mlx-lm about 41 GB, Ollama 36.5 GB, Strata 34.0 GB.

To run it yourself, clone the repo, start the server you want to test, and run:

```sh
python3 bench/served.py breakaway http://127.0.0.1:8080 qwen4 --idle 20
```

Add `--sampled` for sampled requests and `--chars 100000` for the 32K prompt. For oMLX and mlx-lm
add `--api openai`, and for Ollama `--api ollama`.

</details>

## Known issues

- On agent tasks the model sometimes thinks for 10,000 tokens or more. By default the server ends
  thinking after 6,144 tokens. Change that with `--think-budget` (0 turns the limit off).
- At 32K tokens of context, greedy output with speculative decoding can differ from greedy output
  without it. The two paths round differently, so a near tie between two tokens can go either way.
- Four quality tests in `tests/test_quality.py` are marked as expected failures. In each, the
  output agrees closely with mlx-lm's, but the perplexity gap is over its limit.
- If macOS drops the n-gram tables from memory during a session, the next long request can take
  about 3 seconds longer while they are read back from disk.
- Chips before the M5 (M1 to M4) haven't been tested on real hardware. They take a different path
  in a few kernels, the same switch mlx-lm makes for its attention kernel. Forced on the M5, that
  path passes its kernel tests, and its long-prompt output matches mlx-lm's on the same path bit for
  bit.

## Uninstall

```sh
uv tool uninstall breakaway
rm -rf ~/.breakaway
```

If you used `--keep-download`, or setup stopped before it finished, also delete
`~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-MLX-4bit`. If you set
`BREAKAWAY_MODEL_DIR`, delete that folder too.

## Problems

Run `breakaway doctor`. It prints your Mac, the versions and the model's state, and a link that
opens an issue with your breakaway version and Mac filled in. Paste the rest of its output, the
command you ran and what it printed.

If you use Claude Code, you can ask it to file the issue for you. It can run `breakaway doctor` and,
if the GitHub CLI (`gh`) is signed in, open the issue with everything filled in.

## Development

Tests, benchmarks and how to add a model are in [docs/development.md](https://github.com/Anubhav-Goyal01/breakaway/blob/main/docs/development.md).

## Credits

- [MLX](https://github.com/ml-explore/mlx) (MIT) is the framework. Several kernels reproduce MLX's
  own GPU kernels exactly; `NOTICE` lists each one.
- [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT): the sparse attention and gated delta rule
  kernels are ported from it, the checkpoint preparation follows its loader, and the tests compare
  against it.
- [oMLX](https://github.com/jundot/omlx) (Apache-2.0): the expert layers' prompt kernel on M5 chips
  is ported from oMLX's sorted matmul and keeps its Apache-2.0 license. Much of the other kernel work
  started from reading oMLX's Qwen4 code, and `NOTICE` names each idea taken from it. Apart from that
  one kernel, no oMLX code is included.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0): the model, its MTP head
  and its chat template. [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit) made the
  4-bit MLX file.
- [transformers](https://github.com/huggingface/transformers) (Apache-2.0): the chat template is
  rendered in the same Jinja environment transformers uses.
- [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang)
  (Apache-2.0): the MTP head is wired the way their Qwen4 implementations wire it, and tool calls are
  read in the format vLLM's qwen3_coder parser reads. No code from either is included.
- Papers: speculative sampling ([Leviathan et al.](https://arxiv.org/abs/2211.17192),
  [Chen et al.](https://arxiv.org/abs/2302.01318)), multi-token prediction
  ([Gloeckle et al.](https://arxiv.org/abs/2404.19737)), gated delta networks
  ([Yang et al.](https://arxiv.org/abs/2412.06464)) and hyper-connections
  ([Zhu et al.](https://arxiv.org/abs/2409.19606)).

## License

MIT, see `LICENSE`, except `breakaway/kernels/moe_sorted.py`, which is Apache-2.0 (see `NOTICE` and
`LICENSES/Apache-2.0.txt`). `NOTICE` lists the code this project reproduces from others.

The model weights are not part of this repository and are under their own license (Apache-2.0).
breakaway is an independent project and is not affiliated with Apple, Anthropic, Qwen or Unsloth.

## How it was built

I built breakaway with Claude Code. The direction and the decisions were mine, and so were the rules
for how it's tested.

With breakaway's own kernels and compiled decode step turned off, its output matches mlx-lm's plain
path bit for bit. With them on, it has to stay within twice the difference between mlx-lm's own fast and
plain modes. Where it misses today is listed under Known issues. The tests are in `tests/` and the
benchmarks in `bench/`, so you can check both yourself.

If you'd rather not use AI-written code, breakaway is not for you.
