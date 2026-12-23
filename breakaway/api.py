"""Between the Anthropic Messages API and the model: request bodies to chat messages, and generated
tokens back to content blocks (text, thinking, tool calls)."""

import ast
import json
import re
import secrets

from breakaway.chat import ChatFormat

EFFORTS = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}  # API -> template


class RequestError(Exception):
    def __init__(self, message, status=400, kind="invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


# ---- requests -> chat messages ---------------------------------------------------------


# What the model reads in place of an image or a document block (it reads text only): a
# client that sends a screenshot or a PDF goes on, and the model can say what it cannot see.
OMITTED = {
    "image": "[image omitted: this model reads text only]",
    "document": "[document omitted: this model reads text only]",
}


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
    """The request's tools as template function specs, and for tool_choice any or tool, the line asking for a call."""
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
        kind = t.get("type") if isinstance(t, dict) else None
        if kind not in (None, "custom"):
            # The API's wording: Claude Code reads the type after "Input tag", leaves that tool out and retries.
            raise RequestError(
                f"tools.{i}: Input tag '{kind}' found using 'type' does not match any of the expected tags: 'custom'"
            )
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
    """The request's conversation as chat-template messages, and the template options."""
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
            # A system message mid-conversation stays a system turn where it sits, as Qwen's
            # own encoder renders it.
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
                calls.append(
                    {
                        "id": b.get("id"),
                        "type": "function",
                        "function": {"name": b.get("name", ""), "arguments": b["input"]},
                    }
                )
            elif kind == "tool_result" and role == "user":
                results.append(
                    {"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": _tool_result_text(b, where)}
                )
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
    # As in the Anthropic API, a request that doesn't ask for thinking gets none (Claude Code leaves the field out
    # when thinking is turned off).
    thinking = body.get("thinking") or {"type": "disabled"}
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


_LINE_NUMBER = re.compile(r"([0-9]{1,9})\t")


def without_line_numbers(chat: list[dict]) -> list[dict]:
    """chat with the line numbers taken out of its tool results, where Claude Code writes a file's lines as
    "12<tab>text". A number counts only next to a line numbered one less or one more."""

    def strip(text):
        lines = text.split("\n")
        marks = [_LINE_NUMBER.match(line) for line in lines]
        numbers = [m and int(m[1]) for m in marks]
        for i, (m, before, after) in enumerate(zip(marks, [None, *numbers], [*numbers[1:], None])):
            if m and (before == numbers[i] - 1 or after == numbers[i] + 1):
                lines[i] = lines[i][m.end() :]
        return "\n".join(lines)

    return [{**m, "content": strip(m["content"])} if m["role"] == "tool" else m for m in chat]


# ---- tokens -> content blocks ------------------------------------------------------------


class Detokenizer:
    """Text for a growing list of ids, a piece at a time; an incomplete UTF-8 character is held back."""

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
        """The text held for an incomplete character, as it decodes, at the end of a block."""
        if self.read == len(self.ids):
            return ""
        before = self.tok.decode(self.ids[self.prefix : self.read], skip_special_tokens=False)
        now = self.tok.decode(self.ids[self.prefix :], skip_special_tokens=False)
        self.prefix = self.read = len(self.ids)
        return now[len(before) :]


UNREADABLE = "unreadable_tool_call"


class Assembler:
    """Tokens in, Messages API stream events (name, data) out, with stop sequences and tool calls. retry: an unreadable
    call goes back to the client as a tool it doesn't have, so the model gets another try."""

    def __init__(self, chat: ChatFormat, thinking: bool, stop_sequences=(), tools=None, retry: bool = True):
        self.chat, self.stops = chat, [s for s in stop_sequences if s]
        self.think_end = chat.special.get("</think>")
        self.call_open, self.call_close = chat.special.get("<tool_call>"), chat.special.get("</tool_call>")
        # name -> {parameter: its JSON schema}; None: the request has no tools
        self.tools = (
            None
            if not tools
            else {
                t["function"]["name"]: {
                    k: v
                    for k, v in (t["function"]["parameters"].get("properties") or {}).items()
                    if isinstance(v, dict)
                }
                for t in tools
            }
        )
        # name -> the parameters its schema requires; a call missing one is counted as bad
        self.required = (
            {}
            if not tools
            else {
                t["function"]["name"]: [
                    k for k in t["function"]["parameters"].get("required") or [] if isinstance(k, str)
                ]
                for t in tools
            }
        )
        self.retry = retry
        self.unreadable_name = UNREADABLE
        while self.unreadable_name in (self.tools or {}):
            self.unreadable_name += "_"
        self.unreadable = None  # the start of the first call that couldn't be read, for the log
        self.call = None  # ids of a tool call being read
        self.tool_uses = 0
        self.bad_calls = 0  # tool calls that can't be read or miss a required parameter
        self.missing_required = 0  # of those: calls sent on as tool_use with a required parameter missing
        self.kind = "thinking" if thinking else "text"
        self.content, self.index = [], None  # finished blocks; index of the open one
        self.stop_sequence = None
        self._new_block_text()

    def _new_block_text(self):
        self.detok, self.pending, self.started = Detokenizer(self.chat.tokenizer), "", False

    def token(self, t: int) -> list:
        if self.call is not None:  # inside <tool_call> ... </tool_call>
            if t == self.call_close:
                text = self.chat.decode(self.call)
                if not _unbalanced(text):  # else a value is quoting the tag
                    self.call = None
                    self._new_block_text()
                    return self._tool_use(text, "</tool_call>")
            self.call.append(t)
            return []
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
            block = (
                {"type": "thinking", "thinking": "", "signature": ""}
                if self.kind == "thinking"
                else {"type": "text", "text": ""}
            )
            self.content.append(block)
            ev.append(
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": self.index, "content_block": dict(block)},
                )
            )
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

    def _tool_use(self, text: str, close: str = "", unclear: bool = False) -> list:
        """A tool_use block from the text inside <tool_call>. A call that can't be read for certain stays text, and when
        the model meant one, a call to a tool the client doesn't have follows: the client refuses it, nothing runs, and
        the model can try again."""
        # The end of one call and the start of the next: perhaps two calls, perhaps a value quoting two.
        unclear = unclear or _BETWEEN_CALLS.search(text)
        call, ev = None if unclear else parse_tool_call(text, self.tools), []
        if call is None:
            ev = self._emit("<tool_call>" + text + close) + self._close()
            self.bad_calls += 1
            self.unreadable = self.unreadable or text[:200]
            # Text that only writes about the format stays text.
            if not (self.retry and _ATTEMPT.match(text)):
                return ev
            call = self.unreadable_name, {}
        name, args = call
        if any(k not in args for k in self.required.get(name, ())):
            # Sent anyway: the client answers with a tool error the model can act on.
            self.bad_calls += 1
            self.missing_required += 1
        i = len(self.content)
        block = {"type": "tool_use", "id": "toolu_" + secrets.token_hex(12), "name": name, "input": args}
        self.content.append(block)
        self.tool_uses += 1
        return ev + [
            (
                "content_block_start",
                {"type": "content_block_start", "index": i, "content_block": {**block, "input": {}}},
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": i,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(args, ensure_ascii=False)},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": i}),
        ]

    def _close(self) -> list:
        if self.index is None:
            return []
        i, self.index = self.index, None
        return [("content_block_stop", {"type": "content_block_stop", "index": i})]

    def finish(self, ended: bool = False) -> list:
        """Close the open block and emit held text that did not start a stop sequence. A tool call left open is
        read as it is when the model ended the reply itself, and dropped when it was cut off."""
        if self.call is not None:
            text, self.call = self.chat.decode(self.call).rstrip(), None
            self._new_block_text()
            if not ended:
                return []
            call = text.removesuffix("</tool_call>")
            # Perhaps two calls, or one whose value never ended: run as one, it could write a wrong file.
            cut = _unbalanced(call) and (call == text or "<tool_call>" in call)
            return self._tool_use(call, text[len(call) :], unclear=cut or "</tool_call>" in call)
        ev = [] if self.stop_sequence else self._add(self.detok.flush())
        ev += [] if self.stop_sequence else self._emit(self.pending.rstrip())
        self.pending = ""
        return ev + self._close()


# Newlines around names and values are optional; one leading and one trailing newline of a
# value belong to the format (as vLLM's qwen3_coder parser reads it).
_FUNCTION = re.compile(r"\s*<function=([^>\n]*)>(.*?)</function>\s*", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^<>\n]*)>")
_ATTEMPT = re.compile(r"\s*<function=([^<>\n]*)>\s*<parameter\b")
_OPEN = re.compile(r"<function=[^<>\n]*>(?=\s*(?:<parameter=|</function>))")
_BETWEEN_CALLS = re.compile(r"</function>\s*</tool_call>\s*<tool_call>\s*<function=")
# In a value: what can only be a mistake or a quotation after a close, a quoted call's start or end, or a close that may
# end the value (the next parameter or the call's end follows).
_IN_VALUE = re.compile(
    r"</parameter>\s*(?P<unclear></function>\s*<function=[^<>\n]*>|<parameter\b(?!=[^<>\n]*>))"
    rf"|(?P<open>{_OPEN.pattern})|(?P<close></function>)|</parameter>(?=\s*(?:<parameter=|\Z))"
)


def _strip_newline(v: str) -> str:
    # Only a value that starts with \r\n was written with \r\n line ends; in any other, a last \r is the value's own.
    if v.startswith("\r\n"):
        return v[2:-2] if v.endswith("\r\n") else v[2:-1] if v.endswith("\n") else v[2:]
    v = v[1:] if v.startswith("\n") else v
    return v[:-1] if v.endswith("\n") else v


def _value_end(body: str, start: int) -> int:
    """Where the value at `start` ends, -1 if nowhere or unclear. It may quote the format: a close inside a quoted call
    counts only when there is no other."""
    depth, quoted = 0, -1
    for m in _IN_VALUE.finditer(body, start):
        if m["open"]:
            depth += 1
        elif m["close"]:
            depth = max(depth - 1, 0)
        elif depth == 0:
            return -1 if m["unclear"] else m.start()
        elif quoted < 0 and not m["unclear"]:
            quoted = m.start()
    return quoted if quoted >= 0 else body.rfind("</parameter>", start)


def _unbalanced(text: str) -> bool:
    return len(_OPEN.findall(text)) > text.count("</function>")


def _parameters(body: str) -> dict | None:
    """{name: raw value} of a call's parameters; None when one's end is unclear or it has two different values."""
    out, at = {}, 0
    while m := _PARAMETER.search(body, at):
        end = _value_end(body, m.end())
        name, value = m[1].strip(), body[m.end() : end]
        if end < 0 or out.setdefault(name, value).strip() != value.strip():
            return None
        at = end
    return out


def parse_tool_call(text: str, tools: dict):
    """(name, input) from a <function=NAME><parameter=KEY>VALUE</parameter></function> call, or None."""
    m = _FUNCTION.fullmatch(text)
    name = m.group(1).strip() if m else None
    if name not in (tools or {}) or (values := _parameters(m.group(2))) is None:
        return None
    schemas = tools[name]
    return name, {key: _coerce(_strip_newline(value), _types(schemas.get(key))) for key, value in values.items()}


def _types(schema) -> set:
    """The JSON types a parameter's schema allows, from type, anyOf/oneOf/allOf, enum and const."""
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
    """A parameter's text as the value its schema wants: JSON or a Python literal when not a string."""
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
