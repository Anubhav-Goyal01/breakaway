"""An HTTP server for one model, speaking the Anthropic Messages API:

    POST /v1/messages                  text and thinking blocks, streamed (SSE) or not
    POST /v1/messages/count_tokens

    python -m breakaway.server MODEL_DIR [--mtp MTP_FILE] [--port 8080] [--max-len 32768]

Requests queue and run one at a time on a single worker thread that owns the
model: MLX evaluates an array only on the thread whose stream built it (0.32.5:
"There is no Stream(gpu, 0) in current thread"), so loading and every forward
call happen there. The HTTP threads turn tokens into content blocks.

Prompts end in "<think>" unless thinking is off, so output starts as a thinking
block; "</think>" ends it and the rest is a text block; "<|im_end|>" ends the
turn. Custom tools (tool_choice auto or none): each <tool_call>...</tool_call>
the model writes becomes a tool_use block, and the turn stops with "tool_use";
tool_result blocks go back to the template as tool messages.

Prefix cache: while feeding a prompt (all but its last token), the worker keeps a
snapshot of both caches (and the head's pending row) at every multiple of 2,048
tokens and at the end. A later prompt that starts with a kept one restores the
longest and feeds only the rest. A follow-up turn hits at
the previous prompt, not after the reply: the template re-renders assistant turns
(trimmed), so the reply's tokens need not match what was generated. There is one
cache, so a snapshot is lost once its tokens are rewritten (a request that hits
an earlier one, or none).
"""

import argparse
import json
import queue
import re
import secrets
import statistics
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from breakaway.chat import ChatFormat

EFFORTS = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}  # API -> template


class RequestError(Exception):
    def __init__(self, message, status=400, kind="invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


# ---- requests -> chat messages ---------------------------------------------------------


def _text(content, where) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError(f"{where}: expected a string or a list of content blocks")
    out = []
    for i, b in enumerate(content):
        if not isinstance(b, dict) or b.get("type") != "text":
            raise RequestError(f"{where}.{i}: only text blocks are supported here")
        out.append(b.get("text", ""))
    return "".join(out)


def _tools(body: dict) -> list | None:
    """The request's tools as the template's function specs (None: no tools)."""
    tools = body.get("tools")
    if not tools:
        return None
    if not isinstance(tools, list):
        raise RequestError("tools: expected a list")
    choice = body.get("tool_choice") or {"type": "auto"}
    kind = choice.get("type") if isinstance(choice, dict) else None
    if kind == "none":
        return None
    if kind != "auto":
        raise RequestError(f"tool_choice: only auto and none are supported, not {kind}")
    out = []
    for i, t in enumerate(tools):
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not isinstance(t.get("input_schema"), dict):
            raise RequestError(f"tools.{i}: expected a custom tool with name and input_schema")
        spec = {"name": t["name"], "parameters": t["input_schema"]}
        if t.get("description"):
            spec = {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}
        out.append({"type": "function", "function": spec})
    return out


def _tool_result_text(b: dict, where: str) -> str:
    content = b.get("content", "")
    text = _text(content, where + ".content") if content else ""
    return ("Error: " + text) if b.get("is_error") else text


def to_chat(body: dict) -> tuple[list[dict], dict]:
    """The request's conversation as chat-template messages, and template options
    (the tools among them)."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages: expected a non-empty list")
    chat = []
    if body.get("system"):
        chat.append({"role": "system", "content": _text(body["system"], "system")})
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise RequestError(f"messages.{i}: expected an object")
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant"):
            raise RequestError(f"messages.{i}.role: expected user or assistant")
        if isinstance(content, str):
            chat.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise RequestError(f"messages.{i}.content: expected a string or a list of content blocks")
        text, reasoning, calls, results = [], [], [], []
        for j, b in enumerate(content):
            kind, where = b.get("type") if isinstance(b, dict) else None, f"messages.{i}.content.{j}"
            if kind == "text":
                text.append(b.get("text", ""))
            elif kind == "thinking" and role == "assistant":
                reasoning.append(b.get("thinking", ""))
            elif kind == "redacted_thinking" and role == "assistant":
                pass
            elif kind == "tool_use" and role == "assistant":
                if not isinstance(b.get("input"), dict):
                    raise RequestError(f"{where}.input: expected an object")
                calls.append({"id": b.get("id"), "type": "function", "function": {"name": b.get("name", ""), "arguments": b["input"]}})
            elif kind == "tool_result" and role == "user":
                results.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": _tool_result_text(b, where)})
            else:
                raise RequestError(f"{where}: block type {kind} is not supported in a {role} message")
        if role == "user":
            chat += results  # results answer the calls just before; text the user adds comes after
            if text or not results:
                chat.append({"role": "user", "content": "".join(text)})
            continue
        msg = {"role": "assistant", "content": "".join(text)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if calls:
            msg["tool_calls"] = calls
        chat.append(msg)
    if chat[-1]["role"] not in ("user", "tool"):
        raise RequestError("the last message must be a user message (prefilling the assistant is not supported)")
    tools = _tools(body)
    options = {}
    thinking = body.get("thinking") or {}
    if not isinstance(thinking, dict):
        raise RequestError("thinking: expected an object")
    if thinking.get("type") == "disabled":
        options["enable_thinking"] = False
    else:
        config = body.get("output_config") or {}
        effort = config.get("effort") if isinstance(config, dict) else None
        if effort is not None:
            if effort not in EFFORTS:
                raise RequestError(f"output_config.effort: expected one of {', '.join(EFFORTS)}")
            options["reasoning_effort"] = EFFORTS[effort]
    if tools:
        options["tools"] = tools
    return chat, options


# ---- tokens -> content blocks ------------------------------------------------------------


class Detokenizer:
    """Text for a growing list of ids, a piece at a time. A piece that would end in
    an incomplete UTF-8 character is held until the character is complete."""

    def __init__(self, tokenizer):
        self.tok, self.ids, self.prefix, self.read = tokenizer, [], 0, 0

    def add(self, token: int) -> str:
        self.ids.append(token)
        before = self.tok.decode(self.ids[self.prefix : self.read], skip_special_tokens=False)
        now = self.tok.decode(self.ids[self.prefix :], skip_special_tokens=False)
        if now.endswith("�"):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return now[len(before) :]


class Assembler:
    """Tokens in, Messages API stream events out: (event name, data). Leading and
    trailing whitespace of each block is dropped (the template trims both when it
    renders the turn back). Stop sequences end the text block before them; text
    that could be the start of one is held until it cannot."""

    def __init__(self, chat: ChatFormat, thinking: bool, stop_sequences=(), tools=None):
        self.chat, self.stops = chat, [s for s in stop_sequences if s]
        self.think_end = chat.special.get("</think>")
        self.call_open, self.call_close = chat.special.get("<tool_call>"), chat.special.get("</tool_call>")
        # name -> {parameter: JSON schema type}; None: the request has no tools
        self.tools = None if not tools else {
            t["function"]["name"]: {k: v.get("type") for k, v in (t["function"]["parameters"].get("properties") or {}).items() if isinstance(v, dict)}
            for t in tools
        }
        self.call = None  # ids of a tool call being read
        self.tool_uses = 0
        self.kind = "thinking" if thinking else "text"
        self.content, self.index = [], None  # finished blocks; index of the open one
        self.stop_sequence = None
        self._new_block_text()

    def _new_block_text(self):
        self.detok, self.pending, self.started = Detokenizer(self.chat.tokenizer), "", False

    def token(self, t: int) -> list:
        if self.call is not None:  # inside <tool_call> ... </tool_call>
            if t != self.call_close:
                self.call.append(t)
                return []
            ids, self.call = self.call, None
            self._new_block_text()
            return self._tool_use(self.chat.decode(ids))
        if self.tools is not None and self.kind == "text" and t == self.call_open and not self.stop_sequence:
            ev = self._emit(self.pending.rstrip()) + self._close()
            self.call = []
            return ev
        if self.kind == "thinking" and t == self.think_end:
            ev = self._close()
            self.kind = "text"
            self._new_block_text()
            return ev
        return self._add(self.detok.add(t))

    def _add(self, text: str) -> list:
        buf = self.pending + text
        if not self.started:
            buf = buf.lstrip()
        hold = 0
        if self.kind == "text" and self.stops:
            hits = [(buf.find(s), s) for s in self.stops if s in buf]
            if hits:
                i, s = min(hits)
                self.stop_sequence, self.pending = s, ""
                return self._emit(buf[:i])
            hold = max((k for s in self.stops for k in range(1, len(s)) if buf.endswith(s[:k])), default=0)
        body = buf[: len(buf) - hold]
        out = body.rstrip()
        self.pending = buf[len(out) :]
        return self._emit(out)

    def _emit(self, text: str) -> list:
        if not text:
            return []
        ev = []
        if self.index is None:
            self.index = len(self.content)
            block = {"type": "thinking", "thinking": "", "signature": ""} if self.kind == "thinking" else {"type": "text", "text": ""}
            self.content.append(block)
            ev.append(("content_block_start", {"type": "content_block_start", "index": self.index, "content_block": dict(block)}))
        self.started = True
        block = self.content[self.index]
        if self.kind == "thinking":
            block["thinking"] += text
            delta = {"type": "thinking_delta", "thinking": text}
        else:
            block["text"] += text
            delta = {"type": "text_delta", "text": text}
        ev.append(("content_block_delta", {"type": "content_block_delta", "index": self.index, "delta": delta}))
        return ev

    def _tool_use(self, text: str) -> list:
        """A tool_use block from the text between <tool_call> and </tool_call>; text
        that does not parse as a call to one of the request's tools stays text."""
        call = parse_tool_call(text, self.tools)
        if call is None:
            return self._emit("<tool_call>" + text + "</tool_call>") + self._close()
        name, args = call
        i = len(self.content)
        block = {"type": "tool_use", "id": "toolu_" + secrets.token_hex(12), "name": name, "input": args}
        self.content.append(block)
        self.tool_uses += 1
        return [
            ("content_block_start", {"type": "content_block_start", "index": i, "content_block": {**block, "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": i,
                                     "delta": {"type": "input_json_delta", "partial_json": json.dumps(args, ensure_ascii=False)}}),
            ("content_block_stop", {"type": "content_block_stop", "index": i}),
        ]

    def _close(self) -> list:
        if self.index is None:
            return []
        i, self.index = self.index, None
        return [("content_block_stop", {"type": "content_block_stop", "index": i})]

    def finish(self) -> list:
        """Close the open block; held text that turned out not to start a stop
        sequence is emitted (its trailing whitespace dropped). A tool call cut off
        before </tool_call> is dropped."""
        self.call = None
        ev = [] if self.stop_sequence else self._emit(self.pending.rstrip())
        self.pending = ""
        return ev + self._close()


_FUNCTION = re.compile(r"\s*<function=(.*?)>\r?\n(.*?)</function>\s*", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>", re.DOTALL)


def parse_tool_call(text: str, tools: dict):
    """(name, input) from a call as the template asks for it:

        <function=NAME>
        <parameter=KEY>
        VALUE
        </parameter>
        </function>

    (tokenizer_config.json's response_template, xml-inline). Values are text; one
    whose schema type is not string is read as JSON when it parses. None if the
    text is not a call to one of `tools`."""
    m = _FUNCTION.fullmatch(text)
    if m is None or m.group(1) not in tools:
        return None
    types, args = tools[m.group(1)], {}
    for key, value in _PARAMETER.findall(m.group(2)):
        if types.get(key) not in (None, "string"):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        args[key] = value
    return m.group(1), args


# ---- the worker ---------------------------------------------------------------------------


@dataclass
class Job:
    ids: list
    n: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    events: queue.Queue = field(default_factory=queue.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)


@dataclass
class _Entry:
    ids: tuple
    main: object
    head: object
    pending: object


class Engine:
    """The model, its caches and the prefix cache. Used only from the worker thread."""

    def __init__(self, model, head=None, max_len=32768, snapshots=16, chunk=None):
        import mlx.core as mx

        from breakaway.engine import PREFILL_CHUNK

        self.mx, self.model, self.head = mx, model, head
        self.max_len, self.keep, self.chunk = max_len, snapshots, chunk or PREFILL_CHUNK
        self.cache = self.model.make_cache(max_len)
        self.head_cache = self.head.make_cache(max_len) if self.head else None
        self.empty = _Entry((), self.model.snapshot(self.cache), self._head_snapshot(), None)
        self.entries: list[_Entry] = []
        inf = [(0, float("inf"))]  # speculation never loses until calibrate()
        self.plain_points = {"greedy": inf, "sample": inf}

    def _evict(self) -> None:
        """Down to `keep` snapshots: first the ends of earlier prompts (a later
        prompt extends them, and its end is kept), oldest first, then the shortest.
        Snapshots at chunk multiples outlive turn ends: they are what a new
        conversation with the same system prompt or document reuses."""
        while len(self.entries) > max(self.keep, 0):
            ends = [e for e in self.entries[:-1] if len(e.ids) % self.chunk]
            self.entries.remove(ends[0] if ends else self.entries[0])

    def _head_snapshot(self):
        return self.head.snapshot(self.head_cache) if self.head else None

    def _restore(self, e: _Entry) -> None:
        self.model.restore(self.cache, e.main)
        if self.head:
            self.head.restore(self.head_cache, e.head)

    def start(self, ids: list, n: int, temperature: float, top_k: int, top_p: float, seed: int):
        """A token stream for the reply to ids, and how many prompt tokens came from
        the prefix cache."""
        from breakaway import speculative as sp
        from breakaway.engine import prefill

        mx, P = self.mx, len(ids)
        x = mx.array(ids)[None]
        start = self.empty
        for e in sorted(self.entries, key=lambda e: -len(e.ids)):
            if len(e.ids) <= P - 1 and tuple(ids[: len(e.ids)]) == e.ids:
                try:
                    self._restore(e)
                except ValueError:  # its tokens were rewritten since
                    self.entries.remove(e)
                    continue
                start = e
                break
        if start is self.empty:
            self._restore(self.empty)
        hit, pending = len(start.ids), start.pending
        # Rows from `hit` on are about to be rewritten, and rows before it hold this
        # prompt: only snapshots of a start of it stay valid (snapshots copy no
        # rows, so the kept ones are always one path, shortest first).
        path = tuple(ids[:hit])
        self.entries = [e for e in self.entries if len(e.ids) <= hit and path[: len(e.ids)] == e.ids]
        # Feed up to the last token in pieces ending at multiples of the chunk, and
        # keep a snapshot after each: prompts sharing a long start (a system prompt,
        # a document) reuse it even when they differ before the end.
        ends = list(range((hit // self.chunk + 1) * self.chunk, P - 1, self.chunk)) + [P - 1]
        a = hit
        for b in ends if hit < P - 1 else []:
            if self.head:
                _, pending = sp.feed(self.model, self.head, x[:, a:b], self.cache, self.head_cache, pending, self.chunk)
            else:
                prefill(self.model, x[:, a:b], self.cache, self.chunk)
            self.entries.append(_Entry(tuple(ids[:b]), self.model.snapshot(self.cache), self._head_snapshot(), pending))
            a = b
        self._evict()
        last = x[:, P - 1 :]
        sampling = sp.Sampling(temperature, top_k, top_p) if temperature > 0 else None

        def plain(prompt, n, seed):
            if sampling:
                return sp.sample_stream(self.model, prompt, sampling, self.cache, seed=seed, n=n)
            return sp.greedy_stream(self.model, prompt, self.cache, n=n)

        if not self.head:
            return plain(last, n, seed), hit
        self.stats = stats = sp.Stats()
        if sampling:
            spec = sp.speculative_sample_stream(
                self.model, self.head, last, sampling, self.cache, self.head_cache, seed=seed, stats=stats, n=n, pending=pending
            )
        else:
            spec = sp.speculative_greedy_stream(self.model, self.head, last, self.cache, self.head_cache, stats=stats, n=n, pending=pending)
        rest = lambda t, done: plain(mx.array([[t]]), n - done, seed + 1)
        return sp.with_fallback(spec, rest, self._losing(P, "sample" if sampling else "greedy"), stats), hit

    def _losing(self, P: int, mode: str, window: int = 64, every: int = 16, slack: float = 1.0, checks: int = 1):
        """losing() for with_fallback: whether the last `window` tokens took longer
        than `slack` times a plain step at this position (plain_ms), at `checks`
        checks in a row. Two in a row cut wrong fallbacks on winning text but let a
        losing prompt lose ~10 rounds longer (fallback-ab-checks2.log). Where
        speculation loses it loses by ~13% (short-context-ab.log), where it wins it
        wins by 10% or more."""
        times, count, slow = [], 0, 0

        def losing() -> bool:
            nonlocal count, slow
            times.append(time.perf_counter())
            del times[: -window - 1]
            count += 1
            if len(times) <= window or count % every:
                return False
            per_token = (times[-1] - times[0]) / window
            slow = slow + 1 if per_token > slack * self.plain_ms(P + count, mode) / 1e3 else 0
            return slow >= checks

        return losing

    def calibrate(self, positions=(64, 2048, 8192, 16384), steps=24, reps=3) -> None:
        """Time plain one-token steps (pipelined, as greedy_stream and sample_stream
        run them) at a few positions up to max_len, for plain_ms: the median of
        `reps` runs, greedy and sampled alternating. The ids are arbitrary: arange and real text give the
        same step times (within 0.03 ms at 2K-16K)."""
        from breakaway import speculative as sp
        from breakaway.engine import prefill

        # 8 warm-up steps, the timed ones, then 8 more the stream must still queue:
        # a pipelined stream's last steps come free (nothing is queued after them),
        # and timing them read plain steps ~3% fast (stream-drift.log).
        mx, n = self.mx, steps + 16
        positions = [p for p in positions if p + n < self.max_len]
        self.plain_points = {"greedy": [], "sample": []}
        cache = self.model.make_cache(max(positions) + n + 1)
        ids = mx.arange(1000, 1000 + max(positions))[None] % self.model.vocab_size
        a = 0
        for p in positions:  # one cache: feed up to p, measure from a snapshot there, go on feeding
            prefill(self.model, ids[:, a:p], cache)
            snap, a = self.model.snapshot(cache), p
            times = {"greedy": [], "sample": []}
            for _ in range(reps):
                for mode in times:
                    self.model.restore(cache, snap)
                    one = mx.array([[1000]])
                    stream = sp.sample_stream(self.model, one, sp.Sampling(), cache, n=n) if mode == "sample" else (
                        sp.greedy_stream(self.model, one, cache, n=n))
                    for _ in range(8):  # warm up
                        next(stream)
                    t0 = time.perf_counter()
                    for _ in range(steps):
                        next(stream)
                    times[mode].append((time.perf_counter() - t0) / steps * 1e3)
                    stream.close()
            for mode, ts in times.items():
                self.plain_points[mode].append((p, statistics.median(ts)))
            self.model.restore(cache, snap)
        del cache
        mx.clear_cache()

    def plain_ms(self, position: int, mode: str = "greedy") -> float:
        """A plain step's time at `position`, interpolated between calibrated points;
        held flat past the last one (beyond the indexer budget, attention reads a
        fixed number of rows)."""
        pts = self.plain_points[mode]
        if position <= pts[0][0]:
            return pts[0][1]
        for (p0, m0), (p1, m1) in zip(pts, pts[1:]):
            if position <= p1:
                return m0 + (m1 - m0) * (position - p0) / (p1 - p0)
        return pts[-1][1]


def load_engine(args) -> Engine:
    import mlx.core as mx

    from breakaway.load import load

    # Freed buffers MLX keeps for reuse; unlimited, one 16K-token prompt leaves 5.4 GB
    # of them (cache-mem.log), memory the rest of the machine cannot use.
    mx.set_cache_limit(int(args.cache_limit_gb * (1 << 30)))
    model = load(Path(args.model_dir))
    head = None
    if args.mtp:
        from breakaway.models.qwen4.mtp import load_mtp

        head = load_mtp(model, Path(args.mtp), bits=4)
    engine = Engine(model, head, args.max_len, args.snapshots)
    if head:
        engine.calibrate()
    return engine


def worker(make_engine, jobs: queue.Queue, ready: dict, eos: set) -> None:
    """Runs jobs one at a time; make_engine() is called here, on this thread."""
    try:
        engine = make_engine()
    except Exception as e:  # noqa: BLE001 - reported to the main thread
        ready["error"] = e
        ready["event"].set()
        return
    ready["event"].set()
    while True:
        job = jobs.get()
        stream = None
        try:
            stream, hit = engine.start(job.ids, job.n, job.temperature, job.top_k, job.top_p, job.seed)
            job.events.put(("start", hit))
            for t in stream:
                job.events.put(("token", t))
                if t in eos or job.cancel.is_set():
                    break
        except Exception as e:  # noqa: BLE001 - reported to the request
            job.events.put(("error", e))
        finally:
            if stream is not None:
                stream.close()  # rolls back rounds queued past the last token
            job.events.put(("end", None))


# ---- HTTP ---------------------------------------------------------------------------------


def _sse(name: str, data: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "breakaway"

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)

    def _json(self, status: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.wrote_headers = True
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.send_header("request-id", self.request_id)
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, kind: str, message: str) -> None:
        self._json(status, {"type": "error", "error": {"type": kind, "message": message}, "request_id": self.request_id})

    def do_POST(self):
        self.request_id, self.wrote_headers = "req_" + secrets.token_hex(12), False
        path = self.path.split("?")[0].rstrip("/")
        try:
            length = int(self.headers.get("content-length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except json.JSONDecodeError as e:
                raise RequestError(f"invalid JSON: {e}") from None
            if not isinstance(body, dict):
                raise RequestError("expected a JSON object")
            if path == "/v1/messages/count_tokens":
                chat, options = to_chat(body)
                self._json(200, {"input_tokens": len(self._encode(chat, options))})
            elif path == "/v1/messages":
                self._messages(body)
            else:
                raise RequestError(f"no route for POST {path}", 404, "not_found_error")
        except RequestError as e:
            self._error(e.status, e.kind, str(e))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001 - a bug of ours: still answer in the API's error shape
            if self.wrote_headers:
                return
            self._error(500, "api_error", f"{type(e).__name__}: {e}")

    def _encode(self, chat, options) -> list:
        import jinja2

        try:
            return self.server.chat.encode(chat, **options)
        except jinja2.TemplateError as e:  # the template's raise_exception: a request it cannot render
            raise RequestError(f"chat template: {e}") from None

    def _messages(self, body: dict) -> None:
        chat_format = self.server.chat
        chat, options = to_chat(body)
        max_tokens = body.get("max_tokens")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise RequestError("max_tokens: expected a positive integer")
        stops = body.get("stop_sequences") or []
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise RequestError("stop_sequences: expected a list of strings")
        d = chat_format.defaults
        try:
            temperature = float(body.get("temperature", d.get("temperature", 1.0)))
            top_k = int(body.get("top_k", d.get("top_k", 0)))
            top_p = float(body.get("top_p", d.get("top_p", 1.0)))
        except (TypeError, ValueError):
            raise RequestError("temperature, top_k and top_p must be numbers") from None
        if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
            raise RequestError("expected temperature >= 0, top_k >= 0 and 0 < top_p <= 1")
        ids = self._encode(chat, options)
        room = self.server.max_len - len(ids) - 2  # a speculative round may feed two tokens past the last
        if room < 1:
            raise RequestError(f"prompt is too long: {len(ids)} tokens, the context holds {self.server.max_len}")
        n = min(max_tokens, room)
        job = Job(ids, n, temperature, top_k, top_p, secrets.randbits(31))
        self.server.jobs.put(job)
        thinking = ids[-1] == chat_format.special.get("<think>")
        asm = Assembler(chat_format, thinking, stops, options.get("tools"))
        message = {
            "id": "msg_" + secrets.token_hex(12), "type": "message", "role": "assistant", "content": [],
            "model": body.get("model", self.server.model_name), "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": len(ids), "cache_read_input_tokens": 0, "output_tokens": 0},
        }
        stream = bool(body.get("stream"))
        send = self._stream_start() if stream else (lambda name, data: None)
        try:
            stop_reason, out, started = None, 0, False
            while True:
                kind, value = job.events.get()
                if kind == "start":
                    message["usage"]["input_tokens"] = len(ids) - value
                    message["usage"]["cache_read_input_tokens"] = value
                    send("message_start", {"type": "message_start", "message": message})
                    started = True
                elif kind == "token":
                    if stop_reason:
                        continue
                    out += 1
                    if value in chat_format.eos:
                        stop_reason = "tool_use" if asm.tool_uses else "end_turn"
                        job.cancel.set()
                        continue
                    for ev in asm.token(value):
                        send(*ev)
                    if asm.stop_sequence:
                        stop_reason = "stop_sequence"
                        job.cancel.set()
                elif kind == "error":
                    if not (stream and started):
                        raise RequestError(f"{type(value).__name__}: {value}", 500, "api_error")
                    send("error", {"type": "error", "error": {"type": "api_error", "message": str(value)}})
                    return
                else:  # end
                    break
            stop_reason = stop_reason or ("max_tokens" if n == max_tokens else "model_context_window_exceeded")
            for ev in asm.finish():
                send(*ev)
            message.update(content=asm.content, stop_reason=stop_reason, stop_sequence=asm.stop_sequence)
            message["usage"]["output_tokens"] = out
            if stream:
                send("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": asm.stop_sequence},
                                       "usage": {"output_tokens": out}})
                send("message_stop", {"type": "message_stop"})
            else:
                self._json(200, message)
        finally:
            job.cancel.set()  # done, failed or the client went away: stop generating

    def _stream_start(self):
        """send(name, data) for an SSE response; the headers go out with the first
        event, so an error before it can still get its own status."""
        opened = False

        def send(name, data):
            nonlocal opened
            if not opened:
                self.wrote_headers = True
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("cache-control", "no-cache")
                self.send_header("connection", "close")
                self.send_header("request-id", self.request_id)
                self.end_headers()
                self.close_connection = True
                opened = True
            self.wfile.write(_sse(name, data))
            self.wfile.flush()

        return send


def serve(args, make_engine=None) -> ThreadingHTTPServer:
    """The server, its worker started (make_engine defaults to loading args.model_dir);
    call serve_forever() on it."""
    chat = ChatFormat(Path(args.model_dir))
    jobs: queue.Queue = queue.Queue()
    ready = {"event": threading.Event()}
    make_engine = make_engine or (lambda: load_engine(args))
    threading.Thread(target=worker, args=(make_engine, jobs, ready, chat.eos), daemon=True, name="mlx-worker").start()
    ready["event"].wait()
    if "error" in ready:
        raise ready["error"]
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.chat, server.jobs, server.max_len = chat, jobs, args.max_len
    server.model_name, server.verbose = Path(args.model_dir).name, args.verbose
    return server


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model_dir")
    p.add_argument("--mtp", help="the model's draft head (Qwen4: mtp.* tensors), for speculative decoding")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-len", type=int, default=32768, help="context length, in tokens")
    p.add_argument("--snapshots", type=int, default=16, help="prompt snapshots kept for the prefix cache (Qwen4: 64.6 MB each)")
    p.add_argument("--cache-limit-gb", type=float, default=4.0, help="freed GPU buffers MLX may keep for reuse")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    t0 = time.perf_counter()
    server = serve(args)
    print(f"breakaway: serving {args.model_dir} on http://{args.host}:{args.port} (ready in {time.perf_counter() - t0:.1f}s)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
