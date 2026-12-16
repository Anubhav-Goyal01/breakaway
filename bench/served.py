"""Served speed: time to first token and decode speed of any running server, breakaway or not.

Sends the same request to an Anthropic /v1/messages, OpenAI /v1/chat/completions or Ollama /api/chat endpoint: the
first --chars characters of tests/data/long_eval_text.txt, a fresh first line so no prompt cache
helps, up to --max-tokens out, greedy or sampled, thinking set explicitly. One JSON line per run,
then medians. usage: python bench/served.py LABEL BASE_URL MODEL [--api openai|ollama] [--options JSON] [--sampled] [--thinking on] [--idle 20]
"""

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

TEXT = Path(__file__).resolve().parent.parent / "tests" / "data" / "long_eval_text.txt"


def run(args) -> dict:
    """One streamed request: prompt and output tokens, seconds to the first token, decode tok/s."""
    prompt = (
        f"Request {time.time_ns()}. Here is part of a project's history.\n\n"
        + TEXT.read_text()[: args.chars]
        + "\n\nSummarize what changed, in about 400 words."
    )
    sampling = {"temperature": 1.0, "top_k": 20, "top_p": 0.95} if args.sampled else {"temperature": 0}
    body = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "stream": True,
        **sampling,
        "messages": [{"role": "user", "content": prompt}],
    }
    think = args.thinking == "on"
    if args.api == "ollama":
        body = {
            "model": args.model,
            "stream": True,
            "think": think,
            "messages": body["messages"],
            "options": {**sampling, "num_predict": args.max_tokens, **json.loads(args.options)},
        }
        path, headers = "/api/chat", {}
    elif args.api == "openai":
        body["stream_options"] = {"include_usage": True}
        body["chat_template_kwargs"] = {"enable_thinking": think}
        path, headers = "/v1/chat/completions", {"authorization": "Bearer local"}
    else:
        body["thinking"] = {"type": "enabled", "budget_tokens": args.max_tokens - 1} if think else {"type": "disabled"}
        path, headers = "/v1/messages", {"x-api-key": "local", "anthropic-version": "2023-06-01"}
    req = urllib.request.Request(
        args.base_url.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **headers},
    )
    t0 = time.perf_counter()
    first, prompt_tokens, out_tokens, deltas = None, None, None, 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if args.api != "ollama":
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                line = line[5:]
            elif not line:
                continue
            event = json.loads(line)
            if args.api == "ollama":
                if event.get("done"):
                    prompt_tokens, out_tokens = event.get("prompt_eval_count"), event.get("eval_count")
                message = event.get("message") or {}
                got = bool(message.get("content") or message.get("thinking"))
            elif args.api == "openai":
                usage = event.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                out_tokens = usage.get("completion_tokens", out_tokens)
                got = any(
                    (c.get("delta") or {}).get(k)
                    for c in event.get("choices") or []
                    for k in ("content", "reasoning_content", "reasoning")
                )
            else:
                kind = event.get("type")
                if kind == "message_start":
                    prompt_tokens = event["message"].get("usage", {}).get("input_tokens")
                elif kind == "message_delta":
                    out_tokens = event.get("usage", {}).get("output_tokens", out_tokens)
                    prompt_tokens = event.get("usage", {}).get("input_tokens") or prompt_tokens
                got = kind == "content_block_delta"
            if got:
                deltas += 1
                first = first or time.perf_counter()
    end = time.perf_counter()
    if out_tokens is None:
        print(
            "warning: no usage in the stream; output tokens counted from chunks, which undercounts "
            "servers that send several tokens per chunk",
            file=sys.stderr,
        )
    out = out_tokens or deltas
    ttft, gen = (first or end) - t0, end - (first or end)
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": out,
        "tokens_from_usage": out_tokens is not None,
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round(prompt_tokens / ttft, 1) if prompt_tokens and ttft else None,
        "decode_tok_s": round((out - 1) / gen, 1) if gen > 0 and out > 1 else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("label")
    p.add_argument("base_url")
    p.add_argument("model")
    p.add_argument("--api", choices=["anthropic", "openai", "ollama"], default="anthropic")
    p.add_argument("--options", default="{}", help="with --api ollama: JSON merged into the request's options")
    p.add_argument("--chars", type=int, default=7600, help="prompt length: 7,600 is about 2K tokens, 100,000 about 32K")
    p.add_argument("--max-tokens", type=int, default=500)
    p.add_argument("--sampled", action="store_true", help="temperature 1.0, top_k 20, top_p 0.95 instead of greedy")
    p.add_argument(
        "--thinking", choices=["off", "on"], default="off", help="sent explicitly, so every server does the same"
    )
    p.add_argument("--runs", type=int, default=3, help="timed runs, after one warm-up run")
    p.add_argument(
        "--idle", type=float, default=0, help="seconds to wait before each timed run, so every server starts it as cool"
    )
    args = p.parse_args()
    runs = []
    for i in range(args.runs + 1):
        if i:
            time.sleep(args.idle)
        r = {
            "label": args.label,
            "run": i,
            "warmup": i == 0,
            "sampled": args.sampled,
            "thinking": args.thinking,
            **run(args),
        }
        print(json.dumps(r), flush=True)
        if i:
            runs.append(r)
    median = {
        k: statistics.median(r[k] for r in runs) if all(r[k] is not None for r in runs) else None
        for k in ("ttft_s", "prefill_tok_s", "decode_tok_s")
    }
    print(
        json.dumps(
            {
                "label": args.label,
                "summary": True,
                "chars": args.chars,
                "sampled": args.sampled,
                "thinking": args.thinking,
                **median,
                "decode_tok_s_runs": [r["decode_tok_s"] for r in runs],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
