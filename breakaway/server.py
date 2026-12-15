"""An HTTP server for one model, speaking the Anthropic Messages API:

    POST /v1/messages                  text and thinking blocks, streamed (SSE) or not
    POST /v1/messages/count_tokens

    python -m breakaway.server MODEL_DIR [--mtp MTP_FILE] [--port 8080] [--max-len 65536]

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
(trimmed), so the reply's tokens need not match what was generated. There are
two cache slots (--slots): a request goes to the slot holding the longest start
of it, or with none, to the least recently used, so an unrelated request (a
client's side request) leaves the other slot's conversation warm. Within a slot a
snapshot is lost once its tokens are rewritten.

With --fallback (off by default), speculation is judged every 16 rounds from its
last 64: acceptance and the rounds' own times against a round's calibrated cost
in plain steps (speculative.round_gain). Below break-even it goes plain for 256
tokens, then tries again; each further fallback doubles the stretch, up to 1,024.

--log FILE appends one JSON line of numbers per request (prompt size, cache hit,
time to first token, tokens per second, acceptance, switches, tool calls that did
not parse, status); never bodies or headers.
"""

import argparse
import ast
import json
import queue
import re
import secrets
import select
import socket
import statistics
import sys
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


# What the model reads in place of an image or a document block (it reads text only): a
# client that sends a screenshot or a PDF goes on, and the model can say what it cannot see.
OMITTED = {"image": "[image omitted: this model reads text only]",
           "document": "[document omitted: this model reads text only]"}


def _text(content, where) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError(f"{where}: expected a string or a list of content blocks")
    out = []
    for i, b in enumerate(content):
        kind = b.get("type") if isinstance(b, dict) else None
        if kind in OMITTED:
            out.append(OMITTED[kind])
        elif kind == "text":
            out.append(b.get("text", ""))
        else:
            raise RequestError(f"{where}.{i}: only text, image and document blocks are supported here")
    return "".join(out)


def _tools(body: dict) -> tuple[list | None, str | None]:
    """The request's tools as the template's function specs (None: no tools), and for
    tool_choice any or tool the line asking the model to call one. The template has no
    forced calls: the model is asked in its last turn, which keeps the cached prompt."""
    tools = body.get("tools")
    if not tools:
        return None, None
    if not isinstance(tools, list):
        raise RequestError("tools: expected a list")
    choice = body.get("tool_choice") or {"type": "auto"}
    kind = choice.get("type") if isinstance(choice, dict) else None
    if kind == "none":
        return None, None
    if kind not in ("auto", "any", "tool"):
        raise RequestError(f"tool_choice: expected auto, any, tool or none, not {kind}")
    ask = None
    if kind == "any":
        ask = "Respond by calling one of the tools."
    elif kind == "tool":
        name = choice.get("name")
        if not any(isinstance(t, dict) and t.get("name") == name for t in tools):
            raise RequestError(f"tool_choice.name: {name!r} is not one of the request's tools")
        ask = f"Respond by calling the {name} tool."
    out = []
    for i, t in enumerate(tools):
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not isinstance(t.get("input_schema"), dict):
            raise RequestError(f"tools.{i}: expected a custom tool with name and input_schema")
        spec = {"name": t["name"], "parameters": t["input_schema"]}
        if t.get("description"):
            spec = {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}
        out.append({"type": "function", "function": spec})
    return out, ask


def _tool_result_text(b: dict, where: str) -> str:
    content = b.get("content", "")
    text = _text(content, where + ".content") if content else ""
    return ("Error: " + text) if b.get("is_error") else text


def to_chat(body: dict, default_effort: str | None = None) -> tuple[list[dict], dict]:
    """The request's conversation as chat-template messages, and template options
    (the tools among them). default_effort (an API effort): used when thinking is
    on and the request names no output_config.effort (Claude Code names none)."""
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
        if role == "system":
            # Mid-conversation operator instructions (Claude Code sends its environment
            # block as messages[1]): a system turn of its own where it sits, as Qwen's
            # encoder renders every system message (encoding_qwen4.py, the render loop)
            # and as Ollama does. Folding it into a user turn changed the prompt.
            chat.append({"role": "system", "content": _text(content, f"messages.{i}")})
            continue
        if role not in ("user", "assistant"):
            raise RequestError(f"messages.{i}.role: expected user, assistant or system")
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
            elif kind in OMITTED and role == "user":
                text.append(OMITTED[kind])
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
    if chat[-1]["role"] not in ("user", "tool", "system"):
        raise RequestError("the last message must be a user message (prefilling the assistant is not supported)")
    tools, ask = _tools(body)
    if ask:
        if chat[-1]["role"] == "user":
            chat[-1] = {**chat[-1], "content": chat[-1]["content"] + "\n\n" + ask}
        else:  # after tool results
            chat.append({"role": "user", "content": ask})
    options = {}
    thinking = body.get("thinking") or {}
    if not isinstance(thinking, dict):
        raise RequestError("thinking: expected an object")
    if thinking.get("type") == "disabled":
        options["enable_thinking"] = False
    else:
        budget = thinking.get("budget_tokens")
        if budget is not None:
            if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
                raise RequestError("thinking.budget_tokens: expected a positive integer")
            options["budget_tokens"] = budget
        config = body.get("output_config") or {}
        effort = config.get("effort") if isinstance(config, dict) else None
        effort = default_effort if effort is None else effort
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

    def flush(self) -> str:
        """The text held for an incomplete character, as it decodes (U+FFFD where it is
        cut): at the end of a block nothing more will complete it."""
        if self.read == len(self.ids):
            return ""
        before = self.tok.decode(self.ids[self.prefix : self.read], skip_special_tokens=False)
        now = self.tok.decode(self.ids[self.prefix :], skip_special_tokens=False)
        self.prefix = self.read = len(self.ids)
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
        # name -> {parameter: its JSON schema}; None: the request has no tools
        self.tools = None if not tools else {
            t["function"]["name"]: {k: v for k, v in (t["function"]["parameters"].get("properties") or {}).items() if isinstance(v, dict)}
            for t in tools
        }
        # name -> the parameters its schema requires; a call missing one is counted as bad
        self.required = {} if not tools else {
            t["function"]["name"]: [k for k in t["function"]["parameters"].get("required") or [] if isinstance(k, str)]
            for t in tools
        }
        self.call = None  # ids of a tool call being read
        self.tool_uses = 0
        self.bad_calls = 0  # tool calls that did not parse (left as text) or miss a required parameter
        self.missing_required = 0  # of those: calls sent on as tool_use with a required parameter missing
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
            ev = self._add(self.detok.flush())
            ev += self._emit(self.pending.rstrip()) + self._close()
            self.call = []
            return ev
        if self.kind == "thinking" and t == self.think_end:
            ev = self._add(self.detok.flush()) + self._close()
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
            self.bad_calls += 1
            return self._emit("<tool_call>" + text + "</tool_call>") + self._close()
        name, args = call
        if any(k not in args for k in self.required.get(name, ())):
            # Sent on all the same: the client answers with a tool error the model can act on,
            # which beats leaving the call as text. Counted, so --log shows it.
            self.bad_calls += 1
            self.missing_required += 1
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
        ev = [] if self.stop_sequence else self._add(self.detok.flush())
        ev += [] if self.stop_sequence else self._emit(self.pending.rstrip())
        self.pending = ""
        return ev + self._close()


# Newlines around names and values are optional (models drop them now and then); one
# leading and one trailing newline of a value are the format's, the rest is the value's
# (as vLLM's qwen3_coder parser reads it).
_FUNCTION = re.compile(r"\s*<function=([^>\n]*)>(.*?)</function>\s*", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\n]*)>(.*?)</parameter>", re.DOTALL)


def _strip_newline(v: str) -> str:
    v = v[2:] if v.startswith("\r\n") else v[1:] if v.startswith("\n") else v
    return v[:-2] if v.endswith("\r\n") else v[:-1] if v.endswith("\n") else v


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
    name = m.group(1).strip() if m else None
    if name not in (tools or {}):
        return None
    schemas, args = tools[name], {}
    for key, value in _PARAMETER.findall(m.group(2)):
        key = key.strip()
        args[key] = _coerce(_strip_newline(value), _types(schemas.get(key)))
    return name, args


def _types(schema) -> set:
    """The JSON types a parameter's schema allows: its "type" (a name or a list), those
    of anyOf/oneOf/allOf branches, and what enum/const values are. A type name instead
    of a schema is taken as {"type": name}; empty: nothing said."""
    if isinstance(schema, str):
        return {schema}
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    out = set(t if isinstance(t, list) else [t] if isinstance(t, str) else [])
    for k in ("anyOf", "oneOf", "allOf"):
        for branch in schema.get(k) or []:
            out |= _types(branch)
    for v in list(schema.get("enum") or []) + ([schema["const"]] if "const" in schema else []):
        out.add("string" if isinstance(v, str) else "null" if v is None else "other")
    return out


def _coerce(value: str, types: set):
    """A parameter's text as the value its schema wants. Strings stay text when the
    schema allows a string (or says nothing); otherwise the text is read as JSON, and an
    array or object that is not JSON (Python's quotes, True/None) as a Python literal.
    Text that reads as neither stays text, for the client to refuse."""
    if not types or "string" in types:
        return value
    try:
        return json.loads(value)
    except ValueError:
        pass
    if types & {"array", "object"}:
        try:
            v = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return value
        if isinstance(v, (list, tuple, dict)):
            return list(v) if isinstance(v, tuple) else v
    return value


# ---- the worker ---------------------------------------------------------------------------


@dataclass
class Job:
    ids: list
    n: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    # Thinking budget: after `think_budget` tokens with no "</think>" (think_end),
    # `think_close` (text ending in "</think>") is fed and the reply goes on from
    # there: Qwen's documented way to cap thinking. None: no budget.
    think_budget: int | None = None
    think_end: int | None = None
    think_close: tuple = ()
    pin: int | None = None  # Engine.start's pin: where the system prompt and tools end
    events: queue.Queue = field(default_factory=queue.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)


@dataclass
class _Entry:
    ids: tuple
    main: object
    head: object
    pending: object
    pinned: bool = False  # the end of the system prompt and tools: never evicted


@dataclass(eq=False)  # compared by identity (its fields hold arrays)
class _Slot:
    """One physical cache pair and the snapshots taken in it (snapshots copy no
    positional rows, so they restore only into the cache they were taken from)."""

    cache: object
    head_cache: object
    empty: _Entry
    entries: list = field(default_factory=list)
    used: int = 0  # when it last served a request (Engine.clock)
    max_len: int = 0  # positions its cache holds


class Engine:
    """The model, its cache slots and their prefix caches. Used only from the worker thread."""

    def __init__(self, model, head=None, max_len=65536, snapshots=8, chunk=None, slots=2, fallback=False, route_after=8192,
                 slot_lens=None, held_cap=None, depth=1):
        import mlx.core as mx

        from breakaway.engine import PREFILL_CHUNK

        self.mx, self.model, self.head = mx, model, head
        self.max_len, self.keep, self.chunk = max_len, snapshots, chunk or PREFILL_CHUNK
        # Off by default: judged by wall time, it misfired in all 13 Claude Code
        # requests where it fired (each switched back at its first check; each
        # request starts after the GPU idled while a tool ran) and stuck in plain
        # for 3,680 tokens of one reply (requests-session.jsonl).
        self.fallback, self.route_after = fallback, route_after
        # Guesses the head chains a round, 1 or 2. The fallback's verdict (round_gain) reads
        # depth-1 rounds only.
        if depth not in (1, 2):
            raise ValueError(f"depth: 1 or 2, not {depth!r}")
        if depth != 1 and fallback:
            raise ValueError("fallback judges depth-1 rounds only: use depth 1 with it")
        self.depth = depth
        self.keep_windows = False  # _divergence: keep the tokens around the split (--log-divergence)
        # slot_lens: each slot's length, for slots of different sizes (one long for the
        # conversation, a short one for side requests and subagents); else `slots`
        # slots of max_len. max_len becomes the longest.
        lens = list(slot_lens) if slot_lens else [max_len] * max(slots, 1)
        self.max_len = max(lens)
        self.slots = [self._new_slot(n) for n in lens]
        # held_cap: cache rows allocated across all slots (memory follows rows, ~34 KB
        # each with the head's; slot lengths cost nothing up front). A request reserves
        # its prompt and `reserve` reply rows; past the cap, the other slots give back
        # rows, least recently used first, down to their longest snapshot that fits.
        self.held_cap = held_cap
        self.slot, self.clock, self.last = self.slots[0], 0, {}
        # Until calibrate(): a round costs one plain step, so speculation never loses.
        self.plain_points = {"greedy": [(0, float("nan"))], "sample": [(0, float("nan"))]}
        self.r0_points = {"greedy": [(0, 1.0)], "sample": [(0, 1.0)]}

    def _new_slot(self, n: int) -> _Slot:
        cache = self.model.make_cache(n)
        head_cache = self.head.make_cache(n) if self.head else None
        empty = _Entry((), self.model.snapshot(cache), self.head.snapshot(head_cache) if self.head else None, None)
        return _Slot(cache, head_cache, empty, max_len=n)

    # The slot serving the current request.
    cache = property(lambda self: self.slot.cache)
    head_cache = property(lambda self: self.slot.head_cache)
    empty = property(lambda self: self.slot.empty)
    entries = property(lambda self: self.slot.entries)

    def _choose(self, ids: list, need: int = 0) -> _Slot:
        """The slot whose snapshots hold the longest start of ids; on a tie, the one
        that loses fewest cached tokens to it, then the most recently used. With no
        start held anywhere, the least recently used slot: an unrelated request (a
        client's side request) leaves the other slot's conversation warm. The same
        when the best slot would lose more than route_after cached tokens past the
        match: a Claude Code subagent shares the conversation's system prompt (4K
        tokens) and then diverges, and in the conversation's slot it rewrote 16K
        of it, so the conversation's next turn started cold (requests-long.jsonl).
        Only slots of at least `need` positions (prompt and reply) are considered:
        with slots of different lengths a request goes to a short one only if it
        fits; the longest always fits (the request was checked against it).
        In the other slot it rereads the shared start instead. Only when that
        costs little: the other slot's match is within route_after of the best's.
        A rewind (a conversation cut back from 50K to 30K) also loses more than
        route_after, but nothing else holds its 30K start, so it stays."""
        P = len(ids)

        def match(slot):
            return max((len(e.ids) for e in slot.entries if len(e.ids) <= P - 1 and tuple(ids[: len(e.ids)]) == e.ids), default=0)

        scored = []
        for slot in self.slots:
            if slot.max_len < need:  # too short for this prompt and its reply
                continue
            m = match(slot)
            held = max((len(e.ids) for e in slot.entries), default=0)
            scored.append((m, -(held - m), slot.used, slot))
        best = max(scored, key=lambda x: x[:3])
        # The other place to go: the shortest slot that fits, then the least recently
        # used (equal slots: just the LRU), so with a long and a short slot an
        # unrelated request takes the short one and the conversation stays warm.
        lru = min(scored, key=lambda x: (x[3].max_len, x[2]))
        if best[0] == 0 or (-best[1] > self.route_after and best[0] - lru[0] <= self.route_after):
            best = lru
        return best[3]

    def _divergence(self, ids: list, window: int = 24) -> dict:
        """Where ids leave the longest prompt the chosen slot has held (its longest
        snapshot): the index of the first differing token, and when keep_windows is
        set, the tokens around it on both sides, to see what a client changed (a
        compacted Claude Code prompt shared no cached start at all)."""
        longest = max((e.ids for e in self.entries), key=len, default=())
        if not longest:
            return {}
        n = min(len(ids), len(longest))
        d = next((i for i in range(n) if ids[i] != longest[i]), n)
        out = {"diverge_at": d, "diverge_of": len(longest)}
        if self.keep_windows and d < len(longest):
            out["diverge_window"] = {"at": max(d - window, 0), "new": list(ids[max(d - window, 0) : d + window]),
                                     "held": list(longest[max(d - window, 0) : d + window])}
        return out

    def _evict(self) -> None:
        """Down to `keep` snapshots in the current slot: first the ends of earlier
        prompts (a later prompt extends them, and its end is kept), oldest first;
        then, of the chunk snapshots, the one whose neighbours are closest, so the
        rest stay evenly spread over the conversation, the shortest and the longest
        always kept. Snapshots at chunk multiples outlive turn ends: they are what a
        new conversation with the same system prompt or document reuses. Dropping
        the shortest instead lost the system prompt's: a cold 48.7K prompt made 24,
        the 8 shortest (2K-16K) went, and Claude Code's compacted prompt, which
        shares only the system prompt and tools (10.6K), matched nothing
        (requests-long3.jsonl, requests 1 and 36)."""
        entries = self.slot.entries
        while len([e for e in entries if not e.pinned]) > max(self.keep, 0):
            ends = [e for e in entries[:-1] if len(e.ids) % self.chunk and not e.pinned]
            if ends:
                entries.remove(ends[0])
                continue
            free = [i for i in range(len(entries)) if not entries[i].pinned]
            if len(free) < 3:
                del entries[free[0]]
                continue
            i = min(free[1:-1], key=lambda i: len(entries[i + 1].ids) - len(entries[i - 1].ids))
            del entries[i]

    def _rows(self, slot) -> int:
        """Cache rows the slot has allocated (what its memory follows)."""
        return slot.cache.capacity

    def _round(self, n: int) -> int:
        g = self.model.grow_by
        return max(g, -(-n // g) * g)

    def _truncate(self, slot, length: int) -> dict:
        """Cut a slot back to its longest snapshot of at most `length` tokens (its
        pinned one, the end of the system prompt and tools, is kept even past it)
        and give back the rows after it."""
        t0, rows = time.perf_counter(), self._rows(slot)
        pin = max((len(e.ids) for e in slot.entries if e.pinned), default=0)
        keep = max(length, pin)
        fits = [e for e in slot.entries if len(e.ids) <= keep]
        to = max(fits, key=lambda e: len(e.ids), default=slot.empty)
        try:
            self.model.restore(slot.cache, to.main)
            if self.head:
                self.head.restore(slot.head_cache, to.head)
        except ValueError:  # rewritten since: nothing of it is usable
            to, fits = slot.empty, []
            self.model.restore(slot.cache, to.main)
            if self.head:
                self.head.restore(slot.head_cache, to.head)
        slot.entries = [e for e in fits if len(e.ids) <= len(to.ids)]
        self.model.shrink(slot.cache, len(to.ids))
        if self.head:
            self.head.shrink(slot.head_cache, len(to.ids))
        return {"slot": self.slots.index(slot), "tokens": len(to.ids), "rows_from": rows, "rows_to": self._rows(slot),
                "ms": round((time.perf_counter() - t0) * 1000, 1)}

    def _make_room(self, rows: int) -> list:
        """Keep the slots' allocated rows within held_cap with this request's `rows`
        reserved in the current slot: the current slot first gives back rows past
        its reservation (rows past the cache hit are about to be rewritten anyway),
        then the others, least recently used first, are cut back."""
        if not self.held_cap:
            return []
        done = []
        if self._rows(self.slot) > self._round(rows):
            t0, before = time.perf_counter(), self._rows(self.slot)
            self.model.shrink(self.cache, rows)
            if self.head:
                self.head.shrink(self.head_cache, rows)
            done.append({"slot": self.slots.index(self.slot), "tokens": None, "rows_from": before,
                         "rows_to": self._rows(self.slot), "ms": round((time.perf_counter() - t0) * 1000, 1)})
        room = self.held_cap - max(self._rows(self.slot), self._round(rows))
        others = sorted((s for s in self.slots if s is not self.slot), key=lambda s: s.used)
        for i, slot in enumerate(others):
            over = sum(self._rows(s) for s in others) - room
            if over <= 0:
                break
            allowed = self._rows(slot) - over  # rows this slot may keep
            g = self.model.grow_by
            done.append(self._truncate(slot, max(allowed // g * g, 0)))
        return done

    def _head_snapshot(self):
        return self.head.snapshot(self.head_cache) if self.head else None

    def _restore(self, e: _Entry) -> None:
        self.model.restore(self.cache, e.main)
        if self.head:
            self.head.restore(self.head_cache, e.head)

    def start(self, ids: list, n: int, temperature: float, top_k: int, top_p: float, seed: int, pin: int | None = None,
              reserve: int | None = None, cancel=None):
        """A token stream for the reply to ids, and how many prompt tokens came from
        the prefix cache. pin: a position to keep a snapshot at for good (the end
        of the system prompt and tools, which a client's later prompts share).
        reserve: reply rows to hold room for under held_cap (default n): a thinking
        budget plus some answer, not a client's max_tokens. cancel: an Event checked
        between prompt chunks; once set, prefill stops and the stream is None."""
        from breakaway import speculative as sp
        from breakaway.engine import prefill

        if cancel is not None and cancel.is_set():
            # Cancelled while queued: touch nothing. Choosing a slot, restoring, pruning its
            # snapshots and making room (which can cut other slots back) would throw away a
            # warm conversation's state for a request nobody is waiting for.
            return None, 0
        mx, P = self.mx, len(ids)
        x = mx.array(ids)[None]
        self.slot = self._choose(ids, P + n + 2)  # a speculative round may feed two tokens past the last
        self.clock += 1
        self.slot.used = self.clock
        held = max((len(e.ids) for e in self.entries), default=0)
        div = self._divergence(ids)  # before this slot's snapshots past the match go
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
        self.slot.entries = [e for e in self.entries if len(e.ids) <= hit and path[: len(e.ids)] == e.ids]
        self.last = {"slot": self.slots.index(self.slot), "hit": hit, "dropped": held - hit, **div}
        truncated = self._make_room(P + (n if reserve is None else min(reserve, n)) + 2)
        if truncated:
            self.last["truncated"] = truncated
        # Feed up to the last token in pieces ending at multiples of the chunk, and
        # keep a snapshot after each: prompts sharing a long start (a system prompt,
        # a document) reuse it even when they differ before the end.
        ends = list(range((hit // self.chunk + 1) * self.chunk, P - 1, self.chunk)) + [P - 1]
        if pin is not None and hit < pin < P - 1 and pin not in ends:
            ends = sorted(ends + [pin])
        a = hit
        for b in ends if hit < P - 1 else []:
            if cancel is not None and cancel.is_set():  # the client went away: keep the snapshots made so far
                self._evict()
                return None, hit
            if self.head:
                _, pending = sp.feed(self.model, self.head, x[:, a:b], self.cache, self.head_cache, pending, self.chunk)
            else:
                prefill(self.model, x[:, a:b], self.cache, self.chunk)
            self.entries.append(_Entry(tuple(ids[:b]), self.model.snapshot(self.cache), self._head_snapshot(), pending, pinned=b == pin))
            a = b
        self._evict()
        return self._stream(P, x[:, P - 1 :], n, temperature, top_k, top_p, seed, pending), hit

    def resume(self, position: int, tokens: list, n: int, temperature: float, top_k: int, top_p: float, seed: int):
        """A stream that goes on from where the last one was closed: the cache (and
        the head) hold everything before its last yielded token, tokens[0]; the
        rest of tokens are fed after it, then decoding goes on from the last.
        position: the length of the text so far, tokens included. The worker uses
        it to close thinking that ran over its budget without rereading the
        thinking. None when the head may be behind (a fallback stream switched)."""
        from breakaway import speculative as sp
        from breakaway.engine import prefill

        if self.head and (self.fallback or self.stats.switches or self.stats.pending is None):
            return None
        # A closed speculative stream rolls back to before tokens[0]; a plain one closed early
        # has already fed tokens[0] (its next step was queued: speculative.greedy_stream), one
        # that ran to its n has not. Read which from the cache, never assume it.
        held = self.cache.position - (position - len(tokens))
        if held == 1 and not self.head and len(tokens) > 1:
            tokens = tokens[1:]
        elif held != 0:
            return None  # the worker rereads from the last snapshot
        x = self.mx.array(tokens)[None]
        pending = None
        if x.shape[1] > 1:
            if self.head:
                _, pending = sp.feed(self.model, self.head, x[:, :-1], self.cache, self.head_cache, self.stats.pending, self.chunk)
            else:
                prefill(self.model, x[:, :-1], self.cache, self.chunk)
        elif self.head:
            pending = self.stats.pending
        return self._stream(position, x[:, -1:], n, temperature, top_k, top_p, seed, pending)

    def _stream(self, P: int, last, n: int, temperature: float, top_k: int, top_p: float, seed: int, pending):
        from breakaway import speculative as sp

        mx = self.mx
        sampling = sp.Sampling(temperature, top_k, top_p) if temperature > 0 else None
        mode = "sample" if sampling else "greedy"

        def plain(prompt, n, seed, trace=None):
            if sampling:
                return sp.sample_stream(self.model, prompt, sampling, self.cache, seed=seed, n=n, trace=trace)
            return sp.greedy_stream(self.model, prompt, self.cache, n=n, trace=trace)

        if not self.head:
            return plain(last, n, seed)
        self.stats = stats = sp.Stats(round_log=[])

        def spec(prompt, n, seed, pending=None, fed=None):
            if sampling:
                return sp.speculative_sample_stream(
                    self.model, self.head, prompt, sampling, self.cache, self.head_cache, seed=seed, stats=stats, n=n,
                    pending=pending, fed=fed, depth=self.depth,
                )
            return sp.speculative_greedy_stream(
                self.model, self.head, prompt, self.cache, self.head_cache, stats=stats, n=n, pending=pending, fed=fed,
                depth=self.depth,
            )

        trace, at, gains = {}, {}, []
        judge = [self._losing(P, mode, stats)]  # the current speculative stretch's

        def to_plain(t, done):
            # The head is left as the closed stream left it; its pending row pairs
            # with t. Plain for 256 tokens, then speculation is tried again; each
            # further fallback doubles the stretch, up to 1,024.
            at.update(t=t, pending=stats.pending)
            gains.append(round(judge[0].gain, 3))
            stretch = min(256 * 2 ** (len(stats.switches) // 2), 1024)  # 1, 3, 5.. switches so far: 256, 512, 1,024
            count = iter(range(stretch - 1))
            return plain(mx.array([[t]]), n - done, seed + len(stats.switches), trace), lambda: next(count, None) is None

        def to_spec(t, done):
            # The plain stream fed t0 (the last speculative token) and every token it
            # yielded; the head gets their rows now, from the hidden states it kept.
            ids = mx.array([[at["t"], *trace["tokens"]]])
            hidden = mx.concatenate([at["pending"], *trace["hidden"][:-1]], axis=1)
            for a in range(0, ids.shape[1], self.chunk):
                mx.eval(self.head.forward(ids[:, a : a + self.chunk], self.head_cache, inputs=(hidden[:, a : a + self.chunk],)))
            fed = (trace["logits"], trace["hidden"][-1])
            judge[0] = self._losing(P + done, mode, stats)
            return spec(None, n - done, seed + len(stats.switches), fed=fed), judge[0]

        self.gains = gains  # round_gain at each fallback (the request log)
        if not self.fallback:
            return spec(last, n, seed, pending)
        return sp.switching(spec(last, n, seed, pending), judge[0], to_plain, to_spec, stats, limit=64)

    def _losing(self, position: int, mode: str, stats, window: int = 64, every: int = 16, margin: float = 0.05):
        """losing() for switching: every `every` rounds, once `window` rounds have
        run in this stretch, whether speculation's speed over plain decoding
        (speculative.round_gain, from the rounds' own times and acceptance) is
        below 1 - margin. Wall time against a calibrated plain step misfired in 13
        of 27 Claude Code requests: each starts after the GPU idled while a tool ran,
        and the first rounds after an idle run slow (requests-session.jsonl)."""
        from breakaway.speculative import round_gain

        start, last = len(stats.round_log), 0

        def losing() -> bool:
            nonlocal last
            k = len(stats.round_log) - start
            if k <= window or k - last < every:
                return False
            last = k
            log = stats.round_log[-window - 1 :]
            at = position + 2 * k  # about: a round gives 1 to 2 tokens
            losing.gain = round_gain(log, self.r0(at, mode))
            return losing.gain < 1 - margin

        losing.gain = None
        return losing

    def calibrate(self, positions=(64, 2048, 16384, 32768, 49152), steps=24, rounds=96, reps=3) -> None:
        """For with fallback: at a few positions up to max_len, r0, a speculative
        round after an acceptance in plain steps (speculative.round_gain), greedy
        and sampled: the median over `reps` runs of plain steps (pipelined, as
        greedy_stream and sample_stream run them) and of rounds. The ids are
        arbitrary (arange): plain step times do not depend on them (within 0.03 ms
        at 2K-16K), and a round costs the same whatever it guesses."""
        from breakaway import speculative as sp

        # 8 warm-up steps, the timed ones, then 8 more the stream must still queue:
        # a pipelined stream's last steps come free (nothing is queued after them),
        # and timing them read plain steps ~3% fast (stream-drift.log).
        mx, n = self.mx, steps + 16
        positions = [p for p in positions if p + 2 * rounds + n < self.max_len]
        self.plain_points, self.r0_points = {"greedy": [], "sample": []}, {"greedy": [], "sample": []}
        self.calibration = []  # (position, mode, plain ms, round ms, acceptance) per run
        size = max(positions) + 2 * rounds + n + 2
        cache, head_cache = self.model.make_cache(size), self.head.make_cache(size)
        ids = mx.arange(1000, 1000 + max(positions))[None] % self.model.vocab_size
        a, pending = 0, None
        for p in positions:  # one cache pair: feed up to p, measure from snapshots there, go on feeding
            _, pending = sp.feed(self.model, self.head, ids[:, a:p], cache, head_cache, pending, self.chunk)
            snap, head_snap, a = self.model.snapshot(cache), self.head.snapshot(head_cache), p
            plain, rnd = {"greedy": [], "sample": []}, {"greedy": [], "sample": []}
            for _ in range(reps):
                for mode in plain:
                    self.model.restore(cache, snap)
                    one = mx.array([[1000]])
                    stream = sp.sample_stream(self.model, one, sp.Sampling(), cache, n=n) if mode == "sample" else (
                        sp.greedy_stream(self.model, one, cache, n=n))
                    for _ in range(8):  # warm up
                        next(stream)
                    t0 = time.perf_counter()
                    for _ in range(steps):
                        next(stream)
                    plain[mode].append((time.perf_counter() - t0) / steps * 1e3)
                    stream.close()

                    self.model.restore(cache, snap)
                    self.head.restore(head_cache, head_snap)
                    st = sp.Stats(round_log=[])
                    if mode == "sample":
                        stream = sp.speculative_sample_stream(self.model, self.head, one, sp.Sampling(), cache, head_cache,
                                                              stats=st, pending=pending)
                    else:
                        stream = sp.speculative_greedy_stream(self.model, self.head, one, cache, head_cache, stats=st, pending=pending)
                    for _ in stream:
                        if len(st.round_log) >= rounds + 8:  # 8 more queued after the timed ones
                            break
                    stream.close()
                    log = st.round_log[8:rounds]
                    after_ok = [t1 - t0 for (t0, prev), (t1, _) in zip(log, log[1:]) if prev]
                    if len(after_ok) < 8:
                        raise RuntimeError(f"calibration at {p}: {len(after_ok)} accepted rounds to time, need 8")
                    rnd[mode].append(statistics.median(after_ok) * 1e3)
                    self.calibration.append((p, mode, plain[mode][-1], rnd[mode][-1], sum(ok for _, ok in log) / len(log)))
            for mode in plain:
                pm, rm = statistics.median(plain[mode]), statistics.median(rnd[mode])
                self.plain_points[mode].append((p, pm))
                self.r0_points[mode].append((p, rm / pm))
            self.model.restore(cache, snap)
            self.head.restore(head_cache, head_snap)
        del cache, head_cache
        mx.clear_cache()

    @staticmethod
    def _interpolate(pts, position: int) -> float:
        """Linear between calibrated points; held flat outside them (beyond the
        indexer budget, attention reads a fixed number of rows)."""
        if position <= pts[0][0]:
            return pts[0][1]
        for (p0, m0), (p1, m1) in zip(pts, pts[1:]):
            if position <= p1:
                return m0 + (m1 - m0) * (position - p0) / (p1 - p0)
        return pts[-1][1]

    def plain_ms(self, position: int, mode: str = "greedy") -> float:
        """A plain step's time at `position` (calibrated)."""
        return self._interpolate(self.plain_points[mode], position)

    def r0(self, position: int, mode: str = "greedy") -> float:
        """A speculative round after an acceptance, in plain steps, at `position` (calibrated)."""
        return self._interpolate(self.r0_points[mode], position)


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

        head = load_mtp(model, Path(args.mtp), bits=4, draft_lm_head_bits=args.draft_lm_head_bits or None)
    engine = Engine(model, head, args.max_len, args.snapshots, slots=args.slots, fallback=args.fallback,
                    depth=int(getattr(args, "depth", "1")),
                    route_after=args.route_after, slot_lens=args.slot_lens, held_cap=args.held_cap or None)
    engine.keep_windows = getattr(args, "log_divergence", False)
    if head and args.fallback:
        engine.calibrate()
        r0 = {m: [(p, round(r, 3)) for p, r in pts] for m, pts in engine.r0_points.items()}
        print(f"breakaway: a round after an acceptance, in plain steps: {r0}", flush=True)
    return engine


def worker(make_engine, jobs: queue.Queue, ready: dict, eos: set) -> None:
    """Runs jobs one at a time; make_engine() is called here, on this thread. A None
    job stops it (stop(server)), and the engine goes with it."""
    try:
        engine = make_engine()
    except Exception as e:  # noqa: BLE001 - reported to the main thread
        ready["error"] = e
        ready["event"].set()
        return
    mx = getattr(engine, "mx", None)
    if mx is not None:
        # Loading (weights converted and freed, the warm-up) sets a high-water mark serving never
        # reaches again: start the peak --log reports from here, so it is serving's own.
        print(f"breakaway: loaded, peak {mx.get_peak_memory() / 1e9:.2f} GB, in use {mx.get_active_memory() / 1e9:.2f} GB",
              flush=True)
        mx.reset_peak_memory()
    ready["event"].set()
    while True:
        job = jobs.get()
        if job is None:
            return
        try:
            _run_job(engine, job, eos)
        except Exception as e:  # noqa: BLE001 - _run_job has already ended the job (its finally); keep the worker alive
            print(f"breakaway: worker error after a job ended: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def _run_job(engine, job, eos: set) -> None:
    """One job: its events, then ("info", ...) when there are numbers, and always ("end", None) last."""
    stream, out, think, logs = None, [], {}, []
    try:
        try:
            # Room held under the slots' row cap: the thinking budget and 2K of answer, not
            # the client's max_tokens (Claude Code asks 16K-32K; most replies are short).
            reserve = job.think_budget + 2048 if job.think_budget else None
            stream, hit = engine.start(job.ids, job.n, job.temperature, job.top_k, job.top_p, job.seed, pin=job.pin,
                                       reserve=reserve, cancel=job.cancel)
            job.events.put(("start", hit))
            thinking = job.think_budget is not None
            while stream is not None:
                cut = False
                for t in stream:
                    job.events.put(("token", t))
                    out.append(t)
                    if t in eos or job.cancel.is_set():
                        break
                    if thinking and t == job.think_end:
                        thinking = False
                        think["think_tokens"] = len(out)
                    elif thinking and len(out) >= job.think_budget:
                        cut = True
                        break
                if not cut:
                    break
                # Over budget: close the thinking ourselves and answer from there. The
                # closed stream leaves the cache at the last thinking token: feed the
                # closing text into it and go on (Engine.resume), no rereading.
                stream.close()
                logs.append(_stats_of(engine))
                stream = None
                thinking = False
                think.update(think_tokens=len(out), think_cut=True)
                for t in job.think_close:
                    job.events.put(("token", t))
                out.extend(job.think_close)
                left = job.n - len(out)
                if left < 1 or job.cancel.is_set():
                    break
                t0 = time.perf_counter()
                stream = engine.resume(len(job.ids) + len(out), [out[-len(job.think_close) - 1], *job.think_close], left,
                                       job.temperature, job.top_k, job.top_p, job.seed + 1)
                if stream is None:  # the live cache can't be trusted: reread from the last snapshot
                    stream, hit2 = engine.start(job.ids + out, left, job.temperature, job.top_k, job.top_p, job.seed + 1,
                                                reserve=2048, cancel=job.cancel)
                    think["think_resume_hit"] = hit2
                think["think_resume_s"] = round(time.perf_counter() - t0, 3)
        except Exception as e:  # noqa: BLE001 - reported to the request
            job.events.put(("error", e))
        finally:
            if stream is not None:
                stream.close()  # rolls back rounds queued past the last token
                logs.append(_stats_of(engine))
    finally:
        try:
            if logs:
                job.events.put(("info", _job_info(engine, think, logs)))
        except Exception as e:  # noqa: BLE001 - the numbers are optional; the reply is not
            job.events.put(("info", {"log_error": f"{type(e).__name__}: {e}"[:200]}))
        job.events.put(("end", None))


def _job_info(engine, think: dict, logs: list) -> dict:
    """The numbers --log records for a job (never text)."""
    info = dict(engine.last)
    info.update(think)
    mx = engine.mx  # MLX's memory after the request, GB: in use, peak since loading finished, freed buffers kept
    info.update(active_gb=round(mx.get_active_memory() / 1e9, 2), peak_gb=round(mx.get_peak_memory() / 1e9, 2),
                cache_gb=round(mx.get_cache_memory() / 1e9, 2))
    if engine.head is not None:
        info.update(rounds=sum(x["rounds"] for x in logs), accepted=sum(x["accepted"] for x in logs),
                    fell_back_at=logs[0]["fell_back_at"], switches=sum((x["switches"] for x in logs), []),
                    gains=sum((x["gains"] for x in logs), []),
                    **_round_times(sum((x["round_log"] for x in logs), [])))
    return info


def _stats_of(engine) -> dict:
    """The speculation counters of the stream just closed (a reply cut at its
    thinking budget runs two streams)."""
    st = getattr(engine, "stats", None) if engine.head is not None else None
    if st is None:
        return {}
    return dict(rounds=st.rounds, accepted=st.accepted, fell_back_at=st.fell_back_at, switches=list(st.switches),
                gains=list(getattr(engine, "gains", [])), round_log=list(st.round_log or []))


def _round_times(log) -> dict:
    """Median round time (ms) after an accepted and after a rejected round."""
    pairs = list(zip(log or [], (log or [])[1:]))
    out = {}
    for key, want in (("round_after_ok_ms", True), ("round_after_miss_ms", False)):
        ts = [t1 - t0 for (t0, prev), (t1, _) in pairs if prev == want]
        if ts:
            out[key] = round(statistics.median(ts) * 1e3, 2)
    return out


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

    def _record(self, **fields) -> None:
        """One line of numbers per request to --log (never bodies or headers)."""
        if self.server.log is None:
            return
        line = json.dumps({"t": round(time.time(), 3), "path": self.path.split("?")[0], **fields})
        with self.server.log_lock:
            self.server.log.write(line + "\n")
            self.server.log.flush()

    def do_HEAD(self):
        self._record(method="HEAD", status=200)
        self.send_response(200)
        self.send_header("content-length", "0")
        self.end_headers()

    def do_GET(self):
        self.request_id = "req_" + secrets.token_hex(12)
        self._record(method="GET", status=404)
        self._error(404, "not_found_error", f"no route for GET {self.path.split('?')[0]}")

    def do_POST(self):
        self.request_id, self.wrote_headers, self.sse = "req_" + secrets.token_hex(12), False, False
        self.t0, self.stats = time.perf_counter(), {}
        path = self.path.split("?")[0].rstrip("/")
        status = 200
        try:
            length = int(self.headers.get("content-length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except json.JSONDecodeError as e:
                raise RequestError(f"invalid JSON: {e}") from None
            if not isinstance(body, dict):
                raise RequestError("expected a JSON object")
            if path == "/v1/messages/count_tokens":
                chat, options = to_chat(body, getattr(self.server, "default_effort", None))
                self._json(200, {"input_tokens": len(self._encode(chat, options))})
            elif path == "/v1/messages":
                self._messages(body)
            else:
                raise RequestError(f"no route for POST {path}", 404, "not_found_error")
        except RequestError as e:
            status = e.status
            self.stats["error"] = str(e)[:200]
            self._error(e.status, e.kind, str(e))
        except (BrokenPipeError, ConnectionResetError):
            status = "disconnected"
        except Exception as e:  # noqa: BLE001 - a bug of ours: still answer in the API's error shape
            status = 500
            self.stats["error"] = f"{type(e).__name__}: {e}"[:200]
            if not self.wrote_headers:
                self._error(500, "api_error", f"{type(e).__name__}: {e}")
            elif getattr(self, "sse", False):  # mid-stream: end it with the API's error event, not a bare close
                try:
                    self.wfile.write(_sse("error", {"type": "error", "error": {"type": "api_error", "message": f"{type(e).__name__}: {e}"}}))
                    self.wfile.flush()
                except OSError:
                    pass
        finally:
            self._record(method="POST", status=status, seconds=round(time.perf_counter() - self.t0, 3), **self.stats)

    def _encode(self, chat, options) -> list:
        import jinja2

        try:
            return self.server.chat.encode(chat, **options)
        except jinja2.TemplateError as e:  # the template's raise_exception: a request it cannot render
            raise RequestError(f"chat template: {e}") from None

    def _think_budget(self, requested):
        """Thinking tokens before the server closes the thinking: the smaller of the
        request's thinking.budget_tokens and --think-budget (0: no server cap)."""
        cap = getattr(self.server, "think_budget", 0) or None
        given = [b for b in (requested, cap) if b]
        return min(given) if given else None

    def _messages(self, body: dict) -> None:
        chat_format = self.server.chat
        chat, options = to_chat(body, getattr(self.server, "default_effort", None))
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
        budget = options.pop("budget_tokens", None)
        ids = self._encode(chat, options)
        self.stats.update(model=body.get("model"), prompt=len(ids), max_tokens=max_tokens, stream=bool(body.get("stream")),
                          tools=len(options.get("tools") or []), thinking=options.get("enable_thinking"))
        room = self.server.max_len - len(ids) - 2  # a speculative round may feed two tokens past the last
        if room < 1:
            # The Anthropic API's wording: Claude Code recognizes it and compacts.
            raise RequestError(f"prompt is too long: {len(ids) + 2} tokens > {self.server.max_len} maximum")
        n = min(max_tokens, room)
        thinking = ids[-1] == chat_format.special.get("<think>")
        budget = self._think_budget(budget)
        job = Job(ids, n, temperature, top_k, top_p, secrets.randbits(31))
        # The system prompt and tools end where the second turn starts.
        starts = [i for i, t in enumerate(ids[:65536]) if t == chat_format.special.get("<|im_start|>")][:2]
        job.pin = starts[1] if len(starts) == 2 else None
        if thinking and budget:
            job.think_budget, job.think_end, job.think_close = budget, chat_format.special["</think>"], chat_format.think_close
        self.stats["think_budget"] = job.think_budget
        self.server.jobs.put(job)
        asm = Assembler(chat_format, thinking, stops, options.get("tools"))
        message = {
            "id": "msg_" + secrets.token_hex(12), "type": "message", "role": "assistant", "content": [],
            "model": body.get("model", self.server.model_name), "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": len(ids), "cache_read_input_tokens": 0, "output_tokens": 0},
        }
        stream = bool(body.get("stream"))
        send = self._stream_start() if stream else (lambda name, data: None)
        try:
            stop_reason, out, started, first = None, 0, False, None
            while True:
                kind, value = self._next_event(job)
                if kind == "start":
                    self.stats.update(hit=value, queued=round(time.perf_counter() - self.t0, 3))
                    message["usage"]["input_tokens"] = len(ids) - value
                    message["usage"]["cache_read_input_tokens"] = value
                    send("message_start", {"type": "message_start", "message": message})
                    started = True
                elif kind == "token":
                    if first is None:
                        first = time.perf_counter()
                        self.stats["ttft"] = round(first - self.t0, 3)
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
                elif kind == "info":
                    w = value.pop("diverge_window", None)
                    if w:
                        value["diverge_window"] = {"at": w["at"], "new": chat_format.decode(w["new"]), "held": chat_format.decode(w["held"])}
                    self.stats.update(value)
                else:  # end
                    break
            stop_reason = stop_reason or ("max_tokens" if n == max_tokens else "model_context_window_exceeded")
            for ev in asm.finish():
                send(*ev)
            message.update(content=asm.content, stop_reason=stop_reason, stop_sequence=asm.stop_sequence)
            message["usage"]["output_tokens"] = out
            self.stats.update(out=out, stop=stop_reason, tool_uses=asm.tool_uses, bad_calls=asm.bad_calls,
                              missing_required=asm.missing_required)
            if out > 1 and first is not None:
                self.stats["tok_s"] = round((out - 1) / max(time.perf_counter() - first, 1e-9), 1)
            if stream:
                send("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": asm.stop_sequence},
                                       "usage": {"output_tokens": out}})
                send("message_stop", {"type": "message_stop"})
            else:
                self._json(200, message)
        finally:
            job.cancel.set()  # done, failed or the client went away: stop generating

    CHECK_EVERY = 0.5  # s between the worker / client checks, whether or not events are flowing

    def _next_event(self, job):
        """The job's next event. At least every CHECK_EVERY seconds, also while tokens are flowing, checks that
        the worker is alive (else an error event: a dead worker must not hang every request) and that the
        client is still connected (else the job is cancelled). Tokens arrive ~20 ms apart, so a check made
        only when the queue is idle never ran while a non-streamed reply or a tool call (the Assembler sends
        nothing until </tool_call>) was being generated: a client gone then held the worker to max_tokens."""
        while True:
            wait = getattr(self, "_checked", 0.0) + self.CHECK_EVERY - time.perf_counter()
            if wait > 0:
                try:
                    return job.events.get(timeout=wait)
                except queue.Empty:
                    pass
            self._checked = time.perf_counter()
            worker = getattr(self.server, "worker", None)
            if worker is not None and not worker.is_alive():
                return ("error", RuntimeError("the model worker stopped; restart the server"))
            if self._client_gone():
                job.cancel.set()
                raise ConnectionResetError("client disconnected")

    def _client_gone(self) -> bool:
        """True when the client has closed its end (a readable socket with nothing to read)."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _stream_start(self):
        """send(name, data) for an SSE response; the headers go out with the first
        event, so an error before it can still get its own status."""
        opened = False

        def send(name, data):
            nonlocal opened
            if not opened:
                self.wrote_headers = self.sse = True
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
    thread = threading.Thread(target=worker, args=(make_engine, jobs, ready, chat.eos), daemon=True, name="mlx-worker")
    thread.start()
    ready["event"].wait()
    if "error" in ready:
        raise ready["error"]
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.chat, server.jobs, server.max_len, server.worker = chat, jobs, args.max_len, thread
    server.model_name, server.verbose = Path(args.model_dir).name, args.verbose
    server.think_budget = getattr(args, "think_budget", 0)
    server.default_effort = getattr(args, "default_effort", None)
    log = getattr(args, "log", None)
    server.log, server.log_lock = (open(log, "a") if log else None), threading.Lock()
    return server


def stop(server, timeout: float = 60.0) -> None:
    """Stop a server from serve(): no new requests, then the worker after the job it is
    running, so its engine (the slots' caches) is freed."""
    server.shutdown()
    server.server_close()
    server.jobs.put(None)
    server.worker.join(timeout)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model_dir")
    p.add_argument("--mtp", help="the model's draft head (Qwen4: mtp.* tensors), for speculative decoding")
    p.add_argument("--draft-lm-head-bits", type=int, default=4,
                   help="the draft head scores its guesses with the main lm_head requantized to these bits when the "
                        "main one has more (0: the main lm_head itself); emitted tokens always use the main lm_head")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-len", type=int, default=65536, help="context length, in tokens (the quality bar checks to 64K)")
    # 8, not 16: snapshots are ~99 MB each with the head's (mem-ab3.log), and with two slots
    # deep 16 each put MLX past its gc line (0.95 x the recommended working set, 38.19 GB on
    # a 48 GB M5 Pro), where every step allocates fresh buffers: 22.8 vs 20.5 ms a round.
    p.add_argument("--snapshots", type=int, default=8,
                   help="prompt snapshots kept per cache slot (Qwen4 with its head: ~99 MB each), "
                        "beside one pinned at the end of the system prompt and tools")
    p.add_argument("--cache-limit-gb", type=float, default=4.0, help="freed GPU buffers MLX may keep for reuse")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--depth", choices=["1", "2"], default="1",
                   help="guesses the head chains a round: 2 is faster on short contexts; it can't be combined with "
                        "--fallback")
    p.add_argument("--fallback", action="store_true", help="go plain where speculation loses (judged by acceptance; experimental)")
    p.add_argument("--log-divergence", action="store_true",
                   help="with --log: also record the prompt's tokens around where it leaves the longest cached prompt "
                        "(prompt content: for debugging the prefix cache)")
    p.add_argument("--default-effort", choices=list(EFFORTS), default=None,
                   help="reasoning effort for requests that name none (the chat template's own default is high)")
    p.add_argument("--think-budget", type=int, default=6144,
                   help="thinking tokens after which the server closes the thinking itself and the model answers "
                        "(a request's thinking.budget_tokens overrides it; 0: no budget)")
    p.add_argument("--route-after", type=int, default=8192,
                   help="send a request to the least recently used slot when the best one would lose more cached tokens than this")
    p.add_argument("--slots", type=int, default=2, help="cache slots (each holds one conversation's prefix cache)")
    p.add_argument("--slot-lens", type=lambda v: [int(x) for x in v.split(",")], default=None,
                   help="slots of these lengths instead (e.g. 98304,24576: a long one for the conversation, a short one "
                        "for side requests and subagents); --max-len becomes the longest")
    # 112K rows: two 96K slots holding 120K tokens with 8 snapshots each stayed at 37.35 GB,
    # under MLX's gc line (38.19 GB on a 48 GB M5 Pro; mem-ab4.log).
    p.add_argument("--held-cap", type=int, default=114688,
                   help="cache rows allocated across all slots; past it the least recently used slot is cut back "
                        "to a snapshot that fits (0: no cap)")
    p.add_argument("--log", help="append one JSON line of numbers per request (sizes, cache hit, times, acceptance)")
    args = p.parse_args(argv)
    if args.slot_lens:
        args.max_len = max(args.slot_lens)  # requests are checked against the longest slot
    t0 = time.perf_counter()
    server = serve(args)
    print(f"breakaway: serving {args.model_dir} on http://{args.host}:{args.port} (ready in {time.perf_counter() - t0:.1f}s)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
