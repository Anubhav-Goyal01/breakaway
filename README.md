# breakaway

Run Qwen4-35B-A3B on your Mac as Claude Code's model. breakaway is built on
[MLX](https://github.com/ml-explore/mlx), with its own GPU kernels and speculative decoding, and
serves the Anthropic Messages API.

<img src="https://raw.githubusercontent.com/Anubhav-Goyal01/breakaway/main/docs/images/demo.gif" alt="Claude Code on breakaway fixing a failing test" width="100%">

Recorded at real speed, with the server already running.

```sh
uv tool install breakaway
breakaway setup     # downloads the model, 25 to 34.5 GB by Mac size
breakaway claude    # opens Claude Code on it
```

It needs an Apple Silicon Mac with at least 16 GB of memory. `setup` picks the model for your Mac,
and `serve` and `claude` pick its settings:

| Mac memory | Model | Download | Free disk for setup | Memory it uses | Context length | Thinking limit |
|---|---|---|---|---|---|---|
| 48 GB and up | 4-bit | 34.5 GB | 70 GB | about 30 GB | 128K tokens | 6,144 tokens |
| 36 GB | 4-bit | 34.5 GB | 70 GB | about 28 GB | 64K tokens | 6,144 tokens |
| 32 GB | 3-bit | about 29 GB | 60 GB | about 20 GB | 64K tokens | 6,144 tokens |
| 24 GB | 2-bit | about 25 GB | 52 GB | about 16 GB | 64K tokens | 2,048 tokens |
| 16 GB | 2-bit, partly read from the SSD | about 25 GB | 52 GB | about 10 GB | 64K tokens | 2,048 tokens |

**16 GB support is new. It is slow and hasn't been tested much yet.**

We have never run it on a real 16 GB Mac. We tested it on a 48 GB M5 Pro with the 16 GB settings. In one
short Claude Code turn there it wrote 30 to 36 tokens per second. A base M4 will be much slower, because
its GPU and its SSD are slower.

Claude Code sometimes starts subagents to help with a task. These can take more than 20 minutes on
this setup and may not finish. With an earlier version we stopped one after 20 minutes, and we haven't
completed a full coding session yet.

The 2-bit model is too big for a 16 GB Mac's GPU memory, so breakaway reads part of it from the SSD
while it runs. We expect the first reply of a session to take about a minute on a base M4. Later
replies also start more slowly than on bigger Macs. The model uses up to about 10 GB of GPU memory, so
close your other apps first.

The memory column comes from the 48 GB Mac, and not the same way for every row. For 48 GB it is what
macOS counts for the server on a 32K-token prompt. For 24 and 32 GB it is the GPU memory in use at
its peak on a prompt that fills the context. For 16 GB it is that peak on a 63,529-token prompt in an earlier
version, plus what this version added in a second test. For 36 GB it is an estimate from an earlier
session.

The setups below 48 GB were tested on a 48 GB Mac. For 24 and 32 GB, the memory was measured against
what a Mac of that size lets the GPU use, and each was run in a Claude Code session. For 16 GB, an
earlier version ran with only the GPU memory limited, not the rest of the Mac's memory. In a 32-minute
Claude Code session it finished two coding steps.

On a 24 GB Mac the 2-bit model is slower and writes longer replies, so turns that use subagents take
a while. This is an early release, tested on one Mac: an M5 Pro with 48 GB, on macOS 27.2.
Chips before the M5 haven't been tested on real hardware (see Known issues).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Anubhav-Goyal01/breakaway/main/docs/images/speed-dark.png">
  <img src="https://raw.githubusercontent.com/Anubhav-Goyal01/breakaway/main/docs/images/speed-light.png" alt="Tokens per second with sampling, in three separate runs: breakaway against oMLX and mlx-lm on the same file, against Ollama, and against Strata" width="100%">
</picture>

breakaway generates 8 to 18% faster than Ollama's `qwen4` and reaches the first token 9 to 15%
sooner. On the same model file it is about 65% faster than mlx-lm, whose Qwen4 port can't use the
model's MTP head yet. With speculative decoding off in breakaway too, the gap is 17 to 21%.

oMLX is faster on the same file with sampling, which is what Claude Code sends: 14% on short
prompts. It also reaches the first token of a long prompt about 12% sooner. Strata, on its own
file, generates 5 to 16% faster on three of four tests, and breakaway reaches the first token
sooner. All the numbers are under [Speed](https://github.com/Anubhav-Goyal01/breakaway#speed).

## How it works

Qwen4-35B-A3B has 35B parameters but uses only about 3B of them for each token, so it runs fast for
its size. breakaway has its own GPU kernels for the model's layers. By default it also uses the
model's MTP head, a small extra layer that ships with the model, to guess the next token. The full
model checks the guess in the same pass as its own next token, so each right guess adds a token for
part of the cost of a step. This is speculative decoding. When the model repeats text that is already in
the conversation, such as code it is editing, breakaway guesses the next tokens by copying them from there
instead. It doesn't do this on 16 GB Macs.

The server also keeps the last two conversations cached, so a follow-up request only processes what is
new. On 16, 24 and 32 GB Macs there is memory for one. When a subagent takes its place, breakaway saves
the first conversation to disk and reads it back when it continues. See
[What it saves on disk](https://github.com/Anubhav-Goyal01/breakaway#what-it-saves-on-disk).

The 4-bit model takes about 34 GB of disk. About 11.5 GB of that is the model's n-gram tables, which
stay on disk and are read as needed, so about 24 GB is loaded into memory. With the context cache and
working memory, macOS counts about 30 GB for the server while it serves a 32K-token prompt.

On a 16 GB Mac, macOS gives the GPU less memory than the 2-bit model needs. Most of the model is its
expert layers, about 10 GB in the 2-bit file, and each token uses only a few of them. breakaway
keeps a fixed share of them in memory and reads the others from the SSD when a token needs them. It
is the same model and the same weights. A long prompt uses nearly all of them, so each one reads through
the expert layers on the SSD, a layer at a time.

## Install

You need [uv](https://docs.astral.sh/uv/), which installs a suitable Python for breakaway if you
don't have one, and [Claude Code](https://code.claude.com) for `breakaway claude`. `pipx install
breakaway` works too, with Python 3.12 or newer. Setting it up needs about 70 GB of free disk on a Mac
with 36 GB of memory or more, 60 GB on 32 GB and 52 GB on 16 or 24 GB, or half that if the model is
already in your Hugging Face cache. If a download stopped, the files it finished count, so running
setup again needs less.

<details>
<summary>What setup does, and where the model goes</summary>

`breakaway setup` downloads [unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
(34.5 GB, at a pinned revision) and writes a copy in the layout breakaway loads, into
`~/.breakaway/qwen4`. It needs the download and the copy on disk at once, then deletes the download.
On a 32 GB Mac it downloads [Thuul's 3-bit](https://huggingface.co/Thuul/Qwen4-35B-A3B-mlx-3bit-dwq)
instead (about 29 GB), and on a 16 or 24 GB Mac
[Thuul's 2-bit](https://huggingface.co/Thuul/Qwen4-35B-A3B-mlx-2bit-dwq) (about 25 GB), each with the
MTP head from Unsloth's file.
If the model was already in your Hugging Face cache, setup uses that copy and leaves it there.
`--keep-download` keeps a new download too. Setup uses about 6 GB of memory while it runs. If it
stops partway, run it again. Files that finished downloading are kept. A file that was cut off is
downloaded again from the start. Once the model is set up, running it again does nothing; `--force`
prepares it again. If you have a Hugging Face account, setting `HF_TOKEN` can make the download
faster.

Setup stops, and changes nothing, if the folder already holds model files that breakaway can't tell
are its own, with or without `--force`. Choose an empty folder. If the files are from an earlier
breakaway setup that stopped, delete them and run setup again.

To put the model somewhere else, set `BREAKAWAY_MODEL_DIR` and keep it set for every command
(`--model-dir` before the command does the same for one run). Choose a folder that doesn't hold
another model. The download still lands in the Hugging Face cache in your home folder first, so that
disk needs room for the download, about half the space above, and the other disk needs the same for
the model. Setup checks both.

MLX needs an Apple Silicon Mac with macOS 14 or later, so on an Intel Mac or an older macOS the
install itself fails. breakaway has only been tested on macOS 27.2. On any other machine, or a Mac
with less than 16 GB, `setup`, `serve` and `claude` stop with a message before anything is
downloaded. Under 48 GB they run with a warning: they may run slower, and the first reply can take
a minute or more to start.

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

Unless you set them in your shell, or with your own `--settings` for `breakaway claude`:

- Every model alias (`ANTHROPIC_MODEL` and the opus, sonnet and haiku defaults) to qwen4. Otherwise
  a subagent that asks for sonnet or opus sends a Claude model name, and Claude Code sizes its
  context for that model instead of for this server.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, the server's context length: 128K tokens on 48 GB and up, and
  64K from 16 to 36 GB, or 48K when macOS gives the GPU less memory than 24 to 36 GB Macs usually
  get.
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS` is 16000 with 128K and 8000 below that, so Claude Code
  doesn't compact too early.
- `CLAUDE_CODE_EFFORT_LEVEL=low` and `CLAUDE_CODE_SUBAGENT_EFFORT=low`. At higher effort the model
  thinks longer, so each turn takes longer. My Claude Code sessions ran at low effort.
- `ENABLE_TOOL_SEARCH=false`. The server reads every tool's description up front, so Claude Code's
  tool search would only cost extra requests.

Where Claude Code connects is passed with `--settings`, so a provider or address in Claude Code's
own settings files doesn't send the session elsewhere.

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

The reply should hold one text block. As with Anthropic's API, a request thinks only when it asks to, with
`"thinking": {"type": "adaptive"}` or `"enabled"`; this one turns it off explicitly.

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

- `--no-mtp` runs without speculative decoding. It turns off all guessing, so replies are slower.
- `--max-len` sets the context length in tokens (default 65,536). A longer context uses more memory,
  and on a 48 GB Mac it can make macOS swap.
- `--tables auto|file|resident` sets where the n-gram tables live. `file`, which `auto` picks on a
  48 GB Mac, reads them from disk as needed. `resident` keeps them in GPU memory, about 11.5 GB
  more. It was 3 to 13% faster in engine tests with memory to spare, and slower on a 48 GB Mac at
  the server's defaults, where memory ran short. `auto` picks `resident` only when the
  model, its caches and a 4 GB margin fit in GPU memory, which should mean 64 GB of RAM or more.
  That hasn't been tested on a 64 GB Mac yet.
- `--expert-slots` sets how many experts each layer keeps in memory. The rest are read from the
  model file as tokens need them. The default, 0, keeps them all in memory. `breakaway serve` sets it
  on 16 GB Macs.

</details>

## What it saves on disk

breakaway keeps two kinds of data on disk, besides the model, so that it reads less text again.

**Claude Code's tools.** Every session starts with the descriptions of the tools Claude Code can use. After
reading them once, breakaway saves the result in `~/.breakaway/tools.cache`, so the first request after a
restart starts sooner. The file includes the descriptions of any MCP servers you have connected. It was
about 450 MB in our test and can't grow past about 1.1 GB. It stays there until breakaway replaces it or
you delete it.

**Paused conversations, on 16, 24 and 32 GB Macs.** These go in `~/.breakaway/park` and take up to about
8.6 GB in total. A server you start with `--slots 1` does this on any Mac. You won't see any files in that
folder, because breakaway creates them without a name. macOS deletes them when breakaway stops, even if
it crashes.

Neither is encrypted. Other normal user accounts on the Mac can't open them. breakaway stops saving when
less than about 5.4 GB of disk is free.

To turn them off, set `BREAKAWAY_OFF` when you start breakaway. The first line turns off both, and the
other two turn off one each:

```sh
BREAKAWAY_OFF=park,tools-on-disk breakaway claude
BREAKAWAY_OFF=park breakaway claude
BREAKAWAY_OFF=tools-on-disk breakaway claude
```

It works with `breakaway serve` too. If the server is already running, run `breakaway stop` first. A saved
tools file stays on disk until you delete it:

```sh
rm ~/.breakaway/tools.cache
```

## Speed

<details>
<summary>All the numbers, and how they were measured</summary>

Measured on 16 December 2026 with breakaway 0.1.0, on an M5 Pro with 48 GB, macOS 27.2. These numbers
haven't been measured again for 0.1.8. Each engine ran through its own server with thinking off, on a
prompt that asks for a summary of a long text, about 2,650 and 32,560 tokens long, writing up to 500
tokens. Agent work with thinking on wasn't timed this way. The engines took turns, with a 20-second rest
before each request, after a warm-up round that isn't counted.

Each table comes from its own run, with its own breakaway row. Each number is the median of 6
requests in the first table and 3 in the others. breakaway's own numbers moved by up to 8% (tokens
per second) and 23% (first token at 32K) from one run to another, so compare engines only within a
table, and treat gaps under about 5% as ties.

**On the same weights file**
([unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit), revision
ee9d210). Tokens per second while generating, then seconds to the first token with greedy decoding:

| | 2.6K, greedy | 2.6K, sampled | 32K, greedy | 32K, sampled | First token, 2.6K | First token, 32K |
|---|---|---|---|---|---|---|
| breakaway | 82.4 | 80.7 | 75.6 | 76.8 | 1.28 | 16.2 |
| breakaway `--no-mtp` | 58.1 | 60.0 | 59.1 | 58.8 | 1.27 | 15.5 |
| oMLX 0.8.5, MTP on | 85.9 | 91.8 | 75.3 | 79.5 | 1.22 | 14.3 |
| oMLX 0.8.5, MTP off | 67.2 | 67.4 | 63.0 | 63.0 | 1.20 | 13.7 |
| mlx-lm, Qwen4 pull request | 49.5 | 49.5 | out of memory | out of memory | 2.11 | out of memory |

**Against Ollama, each on its own 4-bit file** of the same model (Ollama 0.40.21, the `qwen4` tag,
which runs an NVFP4 file on Ollama's MLX engine). This compares the file and the engine together.
Same columns:

| | 2.6K, greedy | 2.6K, sampled | 32K, greedy | 32K, sampled | First token, 2.6K | First token, 32K |
|---|---|---|---|---|---|---|
| breakaway | 78.3 | 74.1 | 70.4 | 70.9 | 1.33 | 19.6 |
| Ollama 0.40.21 | 66.1 | 63.4 | 62.4 | 65.4 | 1.57 | 21.5 |

**Against Strata, each on its own 4-bit file** (Strata 0.2.29 with its Mac engine 0.1.77, on
Unsloth's UD-Q4_K_XL GGUF, MTP on). Same columns:

| | 2.6K, greedy | 2.6K, sampled | 32K, greedy | 32K, sampled | First token, 2.6K | First token, 32K |
|---|---|---|---|---|---|---|
| breakaway | 78.8 | 78.8 | 70.8 | 73.9 | 1.29 | 19.9 |
| Strata 0.2.29 | 86.6 | 77.7 | 82.1 | 77.5 | 1.90 | 23.9 |

- Sampled requests set temperature 1.0, top-p 0.95 and top-k 20; greedy ones set temperature 0.
  Claude Code's requests are sampled.
- mlx-lm runs Qwen4 through an open pull request ([#2140](https://github.com/ml-explore/mlx-lm/pull/2140),
  commit 7b35ab5), which can't use the MTP head yet. It finished one 32K request per run (about 21.5
  seconds to the first token, 37 to 46 tokens per second), then ran out of GPU memory on the next,
  with its default prompt cache holding 3.7 GB of earlier prompts.
- oMLX was set to read the n-gram tables from SSD, as breakaway does on a 48 GB Mac. With them in
  memory, it answered two requests on this Mac and then refused the rest for lack of memory.
- Ollama ran at its default settings. Its MLX engine drafts ahead by default too.
- Strata ran with a 128K context (breakaway: 64K) and its tuning step skipped. Its log
  reported no free GPU memory on this Mac, and macOS swapped about 20 GB while it ran, so its
  numbers may be low.
- Newer versions came out before these runs and weren't tested: Ollama 0.40.22 (5 December), and
  Strata 0.2.31 and 0.2.32 (14 and 15 December), which bring new Mac engines.
- Peak memory while serving, as macOS's `footprint` counts it, which leaves out files read through
  memory mapping, such as breakaway's n-gram tables. On the same file: breakaway about 34 GB, oMLX
  about 28 GB, mlx-lm about 41 GB with its prompt cache. Against Ollama: breakaway 33.9 GB, Ollama
  32.9 GB. Strata reads its experts from its file through memory mapping, so its number isn't
  comparable.
  breakaway 0.1.1 brings its own peak on the 32K prompt down to about 30 GB. The other engines
  weren't measured again.

To run it yourself, clone the repo, start the server you want to test, and run:

```sh
python3 bench/served.py breakaway http://127.0.0.1:8080 qwen4 --idle 20
```

Add `--sampled` for sampled requests and `--chars 100000` for the 32K prompt. For oMLX and mlx-lm
add `--api openai`, and for Ollama `--api ollama`. The other engines were started like this:

```sh
omlx-cli serve --model-dir <model folder> --headless --paged-ssd-cache-dir <empty folder>
python -m mlx_lm server --model <model folder> --chat-template-args '{"enable_thinking": false}'
ollama serve    # then requests to the qwen4 tag
strata launch --model-path <GGUF folder> --model ud-q4_k_xl --family qwen4-35b-a3b --context 128k --vision off --tune skip --mtp on
```

oMLX ran on a copy of the model folder without the vision weights, with MTP and SSD tables turned
on in its model settings.

</details>

## Known issues

- On agent tasks the model sometimes thinks for 10,000 tokens or more. By default the server ends
  thinking after 6,144 tokens, or 2,048 on 16 and 24 GB Macs. Change that with `--think-budget`
  (0 turns the limit off).
- Greedy output with speculative decoding can differ from greedy output without it. The two paths round
  differently, so a near tie between two tokens can go either way. We have seen this at 32K tokens of
  context, and with the 16 GB settings.
- After a paused conversation is read back from disk, the next reply can differ from the one you'd get if
  breakaway read the conversation again. We have seen this with the 16 and 24 GB settings.
- Five quality tests in `tests/test_quality.py` are marked as expected failures. In each, the
  output agrees closely with mlx-lm's, but the perplexity gap is over its limit. They cover prompts
  read in pieces, short context, and speculative decoding at 8K and 64K tokens.
- When a tool call's value contains the model's own tool-call tags (`<function=`, `<parameter=`,
  `</parameter>` or `</tool_call>`), for example an edit to a file that documents the format, the
  value can be cut short or merged with the next one. The format has no escaping, so mlx-lm cuts
  such values too.
- Two tests in `tests/test_server.py` are marked as expected failures for this: a quoted call start
  that takes in the next value, and a quoted `</tool_call>` that ends the value early.
- If macOS drops the n-gram tables from memory during a session, the next long request can take
  about 3 seconds longer while they are read back from disk.
- 16 GB support hasn't been tested on a real 16 GB Mac. It is slow, and tasks that use subagents may
  not finish. If you try it, please open an issue with the speed you see and the output of
  `breakaway doctor`.
- Chips before the M5 (M1 to M4) haven't been tested on real hardware. They take a different path
  in a few kernels, the same switch mlx-lm makes for its attention kernel. Forced on the M5, that
  path passes its kernel tests, and its long-prompt output matches mlx-lm's on the same path bit for
  bit.

## Uninstall

```sh
uv tool uninstall breakaway
rm -rf ~/.breakaway
```

If you used `--keep-download`, or setup stopped before it finished, also delete the model's folders
in the Hugging Face cache. The first is Unsloth's file, the second is there on 32 GB Macs, and the
third on 16 and 24 GB Macs.

First remove the finished files. This lists what it will delete and asks before it does. A "could
not find" warning for the models your Mac didn't download is fine:

```sh
uvx --from huggingface_hub hf cache rm model/unsloth/Qwen4-35B-A3B-MLX-4bit \
  model/Thuul/Qwen4-35B-A3B-mlx-3bit-dwq model/Thuul/Qwen4-35B-A3B-mlx-2bit-dwq
```

Then remove what a stopped download may have left:

```sh
rm -rf ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-MLX-4bit
rm -rf ~/.cache/huggingface/hub/models--Thuul--Qwen4-35B-A3B-mlx-3bit-dwq
rm -rf ~/.cache/huggingface/hub/models--Thuul--Qwen4-35B-A3B-mlx-2bit-dwq
```

If you set `BREAKAWAY_MODEL_DIR`, delete that folder too.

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
  is ported from oMLX's sorted matmul, and copying guesses from the conversation is ported from its
  `context_copy.py`. Both keep its Apache-2.0 license. Much of the other kernel work started from reading
  oMLX's Qwen4 code, and `NOTICE` names each idea taken from it. No other oMLX code is included.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0): the model, its MTP head
  and its chat template. [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit) made the
  4-bit MLX file, and [Thuul](https://huggingface.co/Thuul) the 3-bit and 2-bit files that smaller
  Macs use.
- [oMLX](https://github.com/jundot/omlx) and [llama.cpp](https://github.com/ggml-org/llama.cpp):
  keeping only some expert layers in memory and reading the rest from the SSD, as breakaway does on
  16 GB Macs, follows oMLX's MoE expert offload (its `omlx/patches/moe_expert_offload.py`) and
  llama.cpp's MoE cache. No code from either is included for it.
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

MIT, see `LICENSE`, except for code that comes from Apache-2.0 projects:

- `breakaway/kernels/moe_sorted.py`, `breakaway/kernels/moe_a8.py`, `breakaway/kernels/dense_a8.py` and
  `breakaway/copy_drafts.py` are ported from oMLX and are under Apache-2.0.
- `breakaway/chat.py` and `breakaway/models/qwen4/ngram.py` contain code adapted from Qwen's, and `chat.py`
  also from transformers. Those parts are under Apache-2.0.

The license text is in `LICENSES/Apache-2.0.txt`. `NOTICE` lists all the code this project reproduces from
others.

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
