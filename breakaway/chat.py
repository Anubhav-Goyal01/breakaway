"""Chat prompts as token ids, from the model's own chat template.

The template is rendered as transformers renders it (same Jinja settings and
helpers), with one difference: text that comes from a message (content,
reasoning, string tool arguments) is tokenized as plain text, so a message that
contains "<|im_end|>" stays text instead of becoming the control token. The
template's own control tokens are inserted as ids. For text without control
strings the ids equal tokenizing the rendered string, because the tokenizer
splits at control tokens before anything else.

    chat = ChatFormat(model_dir)
    ids = chat.encode([{"role": "user", "content": "hi"}], reasoning_effort="low")
"""

import json
import re
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

_HOLD = re.compile("(\\d+)")  # a held message text in the rendered template


class _Generation(jinja2.ext.Extension):
    """{% generation %}...{% endgeneration %} (transformers marks assistant tokens
    with it): renders its body unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


def _environment() -> ImmutableSandboxedEnvironment:
    """transformers' chat template environment (utils/chat_template_utils.py)."""

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        # Jinja's own tojson escapes <, > and & for HTML.
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


class ChatFormat:
    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._literal = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._literal.encode_special_tokens = True  # control strings in text stay text
        spec = json.loads((model_dir / "tokenizer.json").read_text())
        self.special = {t["content"]: t["id"] for t in spec["added_tokens"] if t["special"]}
        self._split = re.compile("(" + "|".join(map(re.escape, sorted(self.special, key=len, reverse=True))) + ")")
        self.template = _environment().from_string((model_dir / "chat_template.jinja").read_text())
        gen = json.loads((model_dir / "generation_config.json").read_text())
        eos = gen.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.defaults = {k: gen[k] for k in ("temperature", "top_k", "top_p") if k in gen}

    def render(self, messages: list[dict], tools=None, add_generation_prompt=True, **options) -> str:
        """The template's output as a string, as transformers would give it."""
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **options)

    def encode(self, messages: list[dict], tools=None, add_generation_prompt=True, **options) -> list[int]:
        """Token ids of the rendered conversation; message text is never read as
        control tokens."""
        held = []

        def hold(text):
            held.append(text)
            return f"{len(held) - 1}"

        flat = self.render(_hold_texts(messages, hold), tools, add_generation_prompt, **options)
        ids, run = [], []

        def flush():
            if run:
                ids.extend(self._literal.encode("".join(run), add_special_tokens=False).ids)
                run.clear()

        for i, piece in enumerate(_HOLD.split(flat)):
            if i % 2:  # a held message text
                run.append(held[int(piece)])
                continue
            for j, part in enumerate(self._split.split(piece)):
                if j % 2:  # a control token written by the template
                    flush()
                    ids.append(self.special[part])
                elif part:
                    run.append(part)
        flush()
        return ids

    @property
    def think_close(self) -> tuple:
        """Ids fed to end thinking that ran past its budget: Qwen's documented
        early-exit text, then "</think>". Nothing after it: the chat template
        writes an answer straight after "</think>" (reasoning + '</think>' +
        content), so what follows is the model's own."""
        # No newline before "</think>": the template trims reasoning before writing it.
        text = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."
        return (*self._literal.encode(text, add_special_tokens=False).ids, self.special["</think>"])

    def decode(self, ids) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def _hold_texts(messages, hold):
    """Messages with every text field replaced by a placeholder. The template trims
    assistant content and reasoning; the placeholder would not be trimmed, so the
    text is trimmed here first."""
    out = []
    for m in messages:
        m = dict(m)
        trim = m.get("role") == "assistant"
        for key in ("content", "reasoning_content", "reasoning"):
            v = m.get(key)
            if isinstance(v, str):
                m[key] = hold(v.strip() if trim else v)
            elif isinstance(v, list):  # text parts are joined by the template; join them here
                if all(isinstance(p, str) or (isinstance(p, dict) and p.get("type") in (None, "text")) for p in v):
                    text = "".join(p if isinstance(p, str) else p.get("text", "") or "" for p in v)
                    m[key] = hold(text.strip() if trim else text)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = dict(c)
                f = dict(c.get("function", c))
                args = f.get("arguments")
                if isinstance(args, dict):
                    f["arguments"] = {k: hold(v) if isinstance(v, str) else v for k, v in args.items()}
                if "function" in c:
                    c["function"] = f
                else:
                    c = f
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out
