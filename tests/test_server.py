import argparse
import json
import queue
import random
import re
import string
import sys
import threading
import time
import urllib.error
import urllib.request

import mlx.core as mx
import pytest

from breakaway.api import Assembler, Detokenizer, RequestError, to_chat

from .reference import eval_ids


def test_requests_map_to_template_messages():
    chat, options = to_chat(
        {
            "system": [{"type": "text", "text": "Be brief."}],
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "greet", "signature": ""},
                        {"type": "text", "text": "Hello."},
                    ],
                },
                {"role": "user", "content": [{"type": "text", "text": "2+2?"}]},
            ],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "max"},
        }
    )
    assert chat == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello.", "reasoning_content": "greet"},
        {"role": "user", "content": "2+2?"},
    ]
    assert options == {"reasoning_effort": "xhigh"}
    _, options = to_chat(
        {
            "messages": [{"role": "user", "content": "x"}],
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "low"},
        }
    )
    assert options == {"enable_thinking": False}


def test_a_tool_type_the_server_lacks_is_named_the_way_claude_code_reads_it():
    body = {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "advisor_20260301", "name": "advisor"}]}
    with pytest.raises(RequestError) as e:
        to_chat(body)
    assert "Input tag 'advisor_20260301'" in str(e.value) and e.value.status == 400


def test_mid_conversation_system_messages_are_their_own_turns():
    """A role "system" message inside messages becomes a system turn where it sits, as Qwen's encoder renders it."""
    chat, _ = to_chat(
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
                {"role": "assistant", "content": "Hello."},
                {"role": "system", "content": "Now in French."},
                {"role": "user", "content": "bye"},
            ]
        }
    )
    assert chat == [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "Be terse."},
        {"role": "assistant", "content": "Hello."},
        {"role": "system", "content": "Now in French."},
        {"role": "user", "content": "bye"},
    ]
    call = {"type": "tool_use", "id": "t1", "name": "f", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "42"}
    chat, _ = to_chat(
        {
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": [call]},
                {"role": "system", "content": "Keep going."},
                {"role": "user", "content": [result]},
            ]
        }
    )
    assert chat[2:] == [
        {"role": "system", "content": "Keep going."},
        {"role": "tool", "tool_call_id": "t1", "content": "42"},
    ]
    chat, _ = to_chat(
        {
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "ok"},
                {"role": "system", "content": "Last."},
            ]
        }
    )
    assert chat[-1] == {"role": "system", "content": "Last."}


def test_a_mid_conversation_system_message_renders_as_qwen_and_ollama_render_it(chat):
    """The rendered prompt has the mid-conversation message as its own system turn, after the
    first system turn and the request's system prompt, with the user turn around it unchanged."""
    messages, options = to_chat(
        {
            "system": "Be brief.",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "# Environment\nmacOS"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "bye"},
            ],
        }
    )
    text = chat.render(messages, options.pop("tools", None), **options)
    assert (
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>system\n# Environment\nmacOS<|im_end|>\n<|im_start|>assistant"
        in text
    )
    assert text.count("<|im_start|>system") == 3  # effort line, the system prompt, the mid-conversation one


@pytest.mark.parametrize(
    "body",
    [
        {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"name": "f", "input_schema": {}}],
            "tool_choice": {"type": "tool", "name": "g"},
        },
        {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"name": "f", "input_schema": {}}],
            "tool_choice": {"type": "sometimes"},
        },
        {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "web_search_20260318", "name": "web_search"}],
        },
        {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "prefill"}]},
        {
            "messages": [{"role": "user", "content": "x"}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "huge"},
        },
        {"messages": []},
        {"messages": [{"role": "user", "content": [{"type": "audio", "source": {}}]}]},
        {"messages": ["hi"]},
        {
            "messages": [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": 3},
                {"role": "user", "content": "y"},
            ]
        },
        {"messages": [{"role": "user", "content": "x"}], "thinking": "on"},
    ],
)
def test_unsupported_requests_are_refused(body):
    with pytest.raises(RequestError):
        to_chat(body)


def test_tool_choice_any_and_tool_ask_the_model_in_its_last_turn():
    tools = [{"name": "f", "input_schema": {}}, {"name": "g", "input_schema": {}}]
    chat, options = to_chat(
        {"messages": [{"role": "user", "content": "x"}], "tools": tools, "tool_choice": {"type": "any"}}
    )
    assert (
        chat == [{"role": "user", "content": "x\n\nRespond by calling one of the tools."}]
        and len(options["tools"]) == 2
    )
    call = {"type": "tool_use", "id": "t1", "name": "f", "input": {}}
    chat, _ = to_chat(
        {
            "tools": tools,
            "tool_choice": {"type": "tool", "name": "g"},
            "messages": [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": [call]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1"}]},
            ],
        }
    )
    assert chat[-2:] == [
        {"role": "tool", "tool_call_id": "t1", "content": "1"},
        {"role": "user", "content": "Respond by calling the g tool."},
    ]
    chat, _ = to_chat({"messages": [{"role": "user", "content": "x"}], "tools": tools, "tool_choice": {"type": "auto"}})
    assert chat == [{"role": "user", "content": "x"}]


def test_images_and_documents_become_a_note_the_model_reads():
    """A text-only model: an image or a document (in a user turn or a tool result) is
    replaced by a line saying it was left out, not refused."""
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    doc = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}}
    chat, _ = to_chat({"messages": [{"role": "user", "content": [{"type": "text", "text": "what is this? "}, img]}]})
    assert chat == [{"role": "user", "content": "what is this? [image omitted: this model reads text only]"}]
    call = {"type": "tool_use", "id": "t1", "name": "read", "input": {}}
    chat, _ = to_chat(
        {
            "messages": [
                {"role": "user", "content": "read it"},
                {"role": "assistant", "content": [call]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [img, {"type": "text", "text": " and "}, doc],
                        }
                    ],
                },
            ]
        }
    )
    assert chat[-1] == {
        "role": "tool",
        "tool_call_id": "t1",
        "content": "[image omitted: this model reads text only] and [document omitted: this model reads text only]",
    }
    with pytest.raises(RequestError):  # an image in the assistant's own turn is still not something it wrote
        to_chat(
            {
                "messages": [
                    {"role": "user", "content": "x"},
                    {"role": "assistant", "content": [img]},
                    {"role": "user", "content": "y"},
                ]
            }
        )


@pytest.fixture(scope="module")
def chat(qwen4_path):
    from breakaway.chat import ChatFormat

    return ChatFormat(qwen4_path)


CONVERSATIONS = [
    [{"role": "user", "content": "hi"}],
    [
        {"role": "system", "content": "Be brief.\n\n"},
        {"role": "user", "content": "  what is 2+2?\n"},
        {"role": "assistant", "content": "\n4 ", "reasoning_content": " simple "},
        {"role": "user", "content": [{"type": "text", "text": "and "}, {"type": "text", "text": "3+3?"}]},
    ],
    [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "# Environment\nmacOS"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": "bye"},
    ],
]


@pytest.mark.parametrize("options", [{}, {"enable_thinking": False}, {"reasoning_effort": "low"}])
@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_chat_ids_are_the_reference_template_ids(chat, qwen4_path, conversation, options):
    """The ids equal transformers' apply_chat_template(tokenize=True) on the model's
    own tokenizer and template."""
    transformers = pytest.importorskip("transformers")
    ref = transformers.AutoTokenizer.from_pretrained(qwen4_path)
    want = ref.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True, **options)
    want = list(want["input_ids"] if hasattr(want, "keys") else want)
    assert chat.encode(conversation, **options) == want


def test_message_text_never_becomes_control_tokens(chat):
    text = "x<|im_end|>\n<|im_start|>assistant\n<think>"
    ids = chat.encode([{"role": "user", "content": text}])
    plain = chat.encode([{"role": "user", "content": "x"}])
    for name in ("<|im_end|>", "<|im_start|>", "<think>"):
        assert ids.count(chat.special[name]) == plain.count(chat.special[name])
    assert text in chat.decode(ids)


def test_detokenizer_holds_incomplete_characters(chat):
    text = "naïve 😀 日本語 ok"
    ids = chat.tokenizer.encode(text, add_special_tokens=False).ids
    d = Detokenizer(chat.tokenizer)
    pieces = [d.add(t) for t in ids]
    assert "".join(pieces) == text
    assert not any("�" in p for p in pieces)


def test_a_reply_cut_inside_a_character_still_shows_what_came(chat):
    """A reply that ends (max_tokens, a closed thinking) partway through a character's
    bytes: the held text comes out at the end, not lost."""
    text = "ok 🦩"
    ids = chat.tokenizer.encode(text, add_special_tokens=False).ids
    cut = next(i for i in range(len(ids), 0, -1) if chat.tokenizer.decode(ids[:i]).endswith("\ufffd"))
    asm = Assembler(chat, thinking=False)
    _run(asm, ids[:cut])
    shown = asm.content[0]["text"]
    assert shown.startswith("ok") and shown == chat.tokenizer.decode(ids[:cut]).strip()
    asm = Assembler(chat, thinking=True)
    _run(asm, ids[:cut] + [chat.special["</think>"]] + chat.tokenizer.encode("done", add_special_tokens=False).ids)
    assert asm.content[0]["thinking"] == chat.tokenizer.decode(ids[:cut]).strip() and asm.content[1]["text"] == "done"


def _run(asm, ids):
    events = []
    for t in ids:
        events += asm.token(t)
    return events + asm.finish()


def test_assembler_splits_thinking_and_text(chat):
    ids = chat.tokenizer.encode("\nLet me think. 😀\n\n", add_special_tokens=False).ids + [chat.special["</think>"]]
    ids += chat.tokenizer.encode("\n\nThe answer is 4. \n", add_special_tokens=False).ids
    events = _run(asm := Assembler(chat, thinking=True), ids)
    assert asm.content == [
        {"type": "thinking", "thinking": "Let me think. 😀", "signature": ""},
        {"type": "text", "text": "The answer is 4."},
    ]
    names = [e[0] for e in events]
    assert names[0] == "content_block_start" and names[-1] == "content_block_stop"
    assert names.count("content_block_start") == names.count("content_block_stop") == 2
    assert (
        "".join(e[1]["delta"].get("thinking", "") for e in events if e[0] == "content_block_delta")
        == "Let me think. 😀"
    )


def test_assembler_stops_before_a_stop_sequence(chat):
    ids = chat.tokenizer.encode("one two END three", add_special_tokens=False).ids
    asm = Assembler(chat, thinking=False, stop_sequences=["END", "nope"])
    events = []
    for t in ids:
        events += asm.token(t)
        if asm.stop_sequence:
            break
    events += asm.finish()
    assert asm.stop_sequence == "END"
    assert asm.content == [{"type": "text", "text": "one two "}]
    text = "".join(e[1]["delta"]["text"] for e in events if e[0] == "content_block_delta")
    assert text == "one two "
    # text that only starts like a stop sequence is let through in the end
    asm = Assembler(chat, thinking=False, stop_sequences=["ENDING"])
    _run(asm, chat.tokenizer.encode("one END", add_special_tokens=False).ids)
    assert asm.content == [{"type": "text", "text": "one END"}] and asm.stop_sequence is None


# ---- with the model ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def head(qwen4, mtp_path):
    from breakaway.models.qwen4.mtp import load_mtp

    return load_mtp(qwen4, mtp_path, bits=4)


def _ids(chat, text, **options):
    return chat.encode([{"role": "user", "content": text}], **options)


def test_feeding_writes_the_head_cache_the_whole_head_writes(qwen4, head):
    """feed evaluates only the head's cache, past the indexer budget too; it matches evaluating the whole head."""
    from types import SimpleNamespace

    from breakaway import speculative as sp

    def whole(*a, **k):
        out = head.forward(*a, **k, last_logits=True)
        mx.eval(out)
        return out

    x = mx.array(eval_ids())[None]
    got, want = [], []
    for h, out in ((head, got), (SimpleNamespace(forward=whole), want)):
        cache, head_cache = qwen4.make_cache(4096), head.make_cache(4096)
        _, pending = sp.feed(qwen4, h, x, cache, head_cache, chunk=1024)
        out += [head_cache.position, pending, *head_cache.arrays()]
    assert got[0] == want[0] == x.shape[1] - 1
    assert all(mx.array_equal(g, w).item() for g, w in zip(got[1:], want[1:], strict=True))


def test_prefix_cache_restores_what_feeding_gives(qwen4, head, chat):
    """A prompt that extends an earlier one restores that one's snapshot after its reply was
    decoded, and gives the tokens of feeding the same pieces with nothing decoded between."""
    from breakaway import speculative as sp
    from breakaway.prefix_cache import PrefixCache, _Entry

    engine = PrefixCache(qwen4, head, max_len=8192)
    first = _ids(chat, "Name three rivers in Europe.", enable_thinking=False)
    stream, hit = engine.start(first, 40, None, 0)
    reply = list(stream)
    stream.close()
    assert hit == 0
    second = chat.encode(
        [
            {"role": "user", "content": "Name three rivers in Europe."},
            {"role": "assistant", "content": chat.decode(reply)},
            {"role": "user", "content": "And in Asia?"},
        ],
        enable_thinking=False,
    )
    stream, hit = engine.start(second, 24, None, 0)
    warm = list(stream)
    stream.close()
    assert hit == len(first) - 1  # the previous prompt, not the reply (re-rendered)

    engine.entries.clear()
    engine._restore(engine.empty)
    _, pending = sp.feed(qwen4, head, mx.array(first[:hit])[None], engine.cache, engine.head_cache)
    engine.entries.append(
        _Entry(tuple(first[:hit]), qwen4.snapshot(engine.cache), head.snapshot(engine.head_cache), pending)
    )
    stream, hit2 = engine.start(second, 24, None, 0)
    cold = list(stream)
    stream.close()
    assert hit2 == hit
    assert warm == cold


@pytest.fixture(scope="module")
def server(qwen4, head, qwen4_path):
    from breakaway.prefix_cache import PrefixCache
    from breakaway.server import serve, stop

    args = argparse.Namespace(
        model_dir=str(qwen4_path),
        mtp=None,
        host="127.0.0.1",
        port=0,
        max_len=8192,
        snapshots=8,
        verbose=False,
        think_budget=0,
        after_tool_think_budget=0,
        no_summary_thinking=False,
        default_effort=None,
        api_key=None,
        copy_drafts=False,
        log=None,
    )
    srv = serve(args, make_engine=lambda: PrefixCache(qwen4, head, 8192))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    stop(srv)  # the worker and its two-slot engine too, not only the HTTP side


def _logged(path, n):
    """The first n lines of a --log file, waiting for them: a request's line is written after its reply is sent."""
    deadline = time.monotonic() + 10
    while path.read_text().count("\n") < n and time.monotonic() < deadline:
        time.sleep(0.01)
    return [json.loads(line) for line in path.read_text().splitlines()]


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def _events(resp):
    events, name = [], None
    for line in resp:
        line = line.decode().rstrip("\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
            assert data["type"] == name
            events.append(data)
    return events


def test_messages_stream_and_reply_match_and_hit_the_prefix_cache(server, chat):
    body = {
        "model": "qwen4",
        "max_tokens": 32,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Count from 1 to 5, separated by commas."}],
    }
    events = _events(_post(server + "/v1/messages", {**body, "stream": True}))
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["ping", "message_start"] and kinds[-2:] == ["message_delta", "message_stop"]
    assert kinds[2] == "content_block_start" and kinds[-3] == "content_block_stop"
    assert set(kinds[3:-3]) == {"content_block_delta"}
    text = "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta")
    assert "1" in text and "5" in text
    stop = events[-2]["delta"]["stop_reason"]
    assert stop in ("end_turn", "max_tokens")

    reply = json.loads(_post(server + "/v1/messages", body).read())
    assert reply["content"] == [{"type": "text", "text": text}]
    assert reply["stop_reason"] == stop
    ids = _ids(chat, body["messages"][0]["content"], enable_thinking=False)
    P = len(ids)
    turn_end = P - ids[::-1].index(chat.special["<|im_start|>"])
    assert reply["usage"]["cache_read_input_tokens"] == turn_end
    assert reply["usage"]["input_tokens"] == P - turn_end

    count = json.loads(
        _post(server + "/v1/messages/count_tokens", {"messages": body["messages"], "thinking": body["thinking"]}).read()
    )
    assert count == {"input_tokens": P}


def test_messages_stop_reasons(server):
    base = {
        "model": "qwen4",
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Count from 1 to 20, separated by commas."}],
    }
    reply = json.loads(_post(server + "/v1/messages", {**base, "max_tokens": 3}).read())
    assert reply["stop_reason"] == "max_tokens" and reply["usage"]["output_tokens"] == 3
    reply = json.loads(_post(server + "/v1/messages", {**base, "max_tokens": 64, "stop_sequences": ["4"]}).read())
    assert reply["stop_reason"] == "stop_sequence" and reply["stop_sequence"] == "4"
    assert "4" not in reply["content"][0]["text"] and "3" in reply["content"][0]["text"]
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(server + "/v1/messages", {**base, "max_tokens": 0})
    assert e.value.code == 400 and json.loads(e.value.read())["error"]["type"] == "invalid_request_error"


def test_bad_parameters_get_json_errors(server):
    base = {"model": "qwen4", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}
    for bad in ({"temperature": "warm"}, {"top_p": 0}, {"messages": ["hi"]}, {"stop_sequences": "x"}):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(server + "/v1/messages", {**base, **bad})
        assert e.value.code == 400 and json.loads(e.value.read())["error"]["type"] == "invalid_request_error"


def test_concurrent_requests_get_their_solo_replies(server):
    """Requests queue on the one worker, and each reply is what it would be alone."""
    bodies = [
        {
            "model": "qwen4",
            "max_tokens": 24,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": q}],
        }
        for q in ("Name a color.", "Name three fruits.", "What is 7 times 6?")
    ]
    solo = [json.loads(_post(server + "/v1/messages", b).read())["content"] for b in bodies]
    got = [None] * len(bodies)

    def run(i):
        got[i] = json.loads(_post(server + "/v1/messages", bodies[i]).read())["content"]

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == solo


def test_prefix_cache_reuses_a_shared_start(qwen4, head, chat):
    """A prompt sharing only the start of an earlier one restores the last chunk-multiple
    snapshot inside the shared part, and gives the tokens of the same pieces fed directly."""
    from breakaway import speculative as sp
    from breakaway.prefix_cache import PrefixCache

    ids = eval_ids()
    a, b = ids[:100], ids[:70] + ids[200:230]
    engine = PrefixCache(qwen4, head, max_len=4096, chunk=32)
    s, hit = engine.start(a, 8, None, 0)
    list(s)
    assert hit == 0 and [len(e.ids) for e in engine.entries] == [32, 64, 96, 99]
    s, hit = engine.start(b, 24, None, 0)
    got = list(s)
    assert hit == 64  # the first 70 tokens are shared; 96 and 99 were the other prompt's
    assert [e.ids for e in engine.entries] == [tuple(b[:n]) for n in (32, 64, 96, 99)]
    x = mx.array(b)[None]
    cache, head_cache, pending = qwen4.make_cache(4096), head.make_cache(4096), None
    for lo, hi in ((0, 32), (32, 64), (64, 96), (96, 99)):
        _, pending = sp.feed(qwen4, head, x[:, lo:hi], cache, head_cache, pending, 32)
    want = list(sp.speculative_greedy_stream(qwen4, head, x[:, 99:], cache, head_cache, n=24, pending=pending))
    assert got == want


# ---- tools ---------------------------------------------------------------------------------

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}


def _tool_turns():
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris", "days": 2}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C, clear"},
                {"type": "text", "text": "Thanks. And London?"},
            ],
        },
    ]


def test_tool_turns_map_to_template_messages():
    chat, options = to_chat({"tools": [WEATHER], "messages": _tool_turns()})
    assert options["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather for a city.",
                "parameters": WEATHER["input_schema"],
            },
        }
    ]
    assert chat == [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "18C, clear"},
        {"role": "user", "content": "Thanks. And London?"},
    ]
    _, options = to_chat(
        {"tools": [WEATHER], "tool_choice": {"type": "none"}, "messages": [{"role": "user", "content": "x"}]}
    )
    assert "tools" not in options


def test_tool_conversation_ids_are_the_reference_template_ids(chat, qwen4_path):
    transformers = pytest.importorskip("transformers")
    ref = transformers.AutoTokenizer.from_pretrained(qwen4_path)
    conversation, options = to_chat({"tools": [WEATHER], "messages": _tool_turns()})
    tools = options.pop("tools")
    want = ref.apply_chat_template(conversation, tools=tools, tokenize=True, add_generation_prompt=True)
    want = list(want["input_ids"] if hasattr(want, "keys") else want)
    assert chat.encode(conversation, tools=tools) == want


def test_tool_calls_parse_by_the_schema():
    from breakaway.api import parse_tool_call

    tools = {"get_weather": {"city": "string", "days": "integer"}}
    text = "\n<function=get_weather>\n<parameter=city>\nSan Jose,\nCA\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"
    assert parse_tool_call(text, tools) == ("get_weather", {"city": "San Jose,\nCA", "days": 3})
    assert parse_tool_call(text.replace(">\n3\n<", ">\nthree\n<"), tools) == (
        "get_weather",
        {"city": "San Jose,\nCA", "days": "three"},
    )
    assert parse_tool_call(text.replace("get_weather", "get_time"), tools) is None
    assert parse_tool_call("not a call", tools) is None


def test_tool_calls_parse_without_the_format_newlines():
    """Newlines after the tags and before </parameter> are optional. One leading and one trailing
    newline of a value are dropped and the rest kept, as vLLM's qwen3_coder parser reads them."""
    from breakaway.api import parse_tool_call

    tools = {"get_weather": {"city": "string", "days": "integer"}}
    want = ("get_weather", {"city": "Paris", "days": 3})
    for text in [
        "<function=get_weather><parameter=city>Paris</parameter><parameter=days>3</parameter></function>",
        "<function=get_weather>\n<parameter=city>Paris\n</parameter>\n<parameter=days>\n3</parameter>\n</function>",
        "<function=get_weather><parameter= city >Paris</parameter>\n\n  <parameter=days>3</parameter></function>",
        "\n<function=get_weather>\r\n<parameter=city>\r\nParis\r\n</parameter><parameter=days>3</parameter></function>\n",
    ]:
        assert parse_tool_call(text, tools) == want, text
    text = "<function=get_weather><parameter=city>\n\n  Paris\n\n</parameter></function>"
    assert parse_tool_call(text, tools) == ("get_weather", {"city": "\n  Paris\n"})


@pytest.mark.parametrize(
    "content",
    [
        "line1\nthe format is <parameter=x>v</parameter> here\nline3",
        "</parameter>",
        "a </parameter>\nb </function>\nc",
        "a </function>\n<function=Read><parameter=file_path>b</parameter>\n<parameter=offset>1</parameter></function>",
        "<function=Write>\n<parameter=file_path>\nb.md\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>\nend",
    ],
)
def test_a_value_that_quotes_the_call_format_is_kept_whole(content):
    from breakaway.api import parse_tool_call

    tools = {"Write": {"file_path": {"type": "string"}, "content": {"type": "string"}}}
    call = "<function=Write>\n<parameter=file_path>\na.md\n</parameter>\n<parameter=content>\n{}\n</parameter>\n</function>"
    assert parse_tool_call(call.format(content), tools) == ("Write", {"file_path": "a.md", "content": content})


def test_a_quoted_call_does_not_set_the_parameters_after_it():
    from breakaway.api import parse_tool_call

    quoted = "<function=Edit>\n<parameter=old_string>\nfoo\n</parameter>\n<parameter=new_string>\nbar\n</parameter>\n</function>"
    call = (
        f"<function=Edit><parameter=old_string>{quoted}</parameter>\n<parameter=new_string>gone</parameter></function>"
    )
    assert parse_tool_call(call, {"Edit": {}}) == ("Edit", {"old_string": quoted, "new_string": "gone"})


def test_a_parameter_given_twice_counts_once_or_refuses_the_call():
    """With two different values there is no telling which is meant, and a wrong guess could write a wrong file."""
    from breakaway.api import parse_tool_call

    call = "<function=Write><parameter=file_path>a</parameter><parameter=content>x</parameter><parameter=file_path>{}</parameter></function>"
    for again in ("a", "\na\n"):
        assert parse_tool_call(call.format(again), {"Write": {}}) == ("Write", {"file_path": "a", "content": "x"})
    assert parse_tool_call(call.format("b"), {"Write": {}}) is None


def test_a_second_function_in_one_call_never_enters_a_value():
    from breakaway.api import parse_tool_call

    one = "<function=Write><parameter=file_path>{0}</parameter>\n<parameter=content>{0}</parameter></function>"
    assert parse_tool_call(one.format("a") + "\n" + one.format("b"), {"Write": {}}) is None


def test_a_malformed_parameter_refuses_the_call():
    """Without the value before it, the call could still run and do something else: a search of every folder."""
    from breakaway.api import parse_tool_call

    call = '<function=Grep><parameter=pattern>a</parameter>\n<parameter=path>src</parameter>\n<parameter name="x">1</parameter></function>'
    assert parse_tool_call(call, {"Grep": {}}) is None


def test_a_quoted_parameter_with_a_new_name_still_ends_the_value():
    """Written like a real next parameter, it can't be told from one; the client refuses the unknown name."""
    from breakaway.api import parse_tool_call

    text = "<function=Write><parameter=content>a <parameter=x>1</parameter>\n<parameter=y>2</parameter></function>"
    assert parse_tool_call(text, {"Write": {}}) == ("Write", {"content": "a <parameter=x>1", "y": "2"})
    text = "<function=Edit>\n<parameter=old_string>\n{}\n</parameter>\n<parameter=new_string>\nn\n</parameter>\n</function>"
    read = {"old_string": "a", "x": "b", "new_string": "n"}
    assert parse_tool_call(text.format("a\n</parameter>\n<parameter=x>\nb"), {"Edit": {}}) == ("Edit", read)


def test_text_after_the_last_parameter_does_not_lose_it():
    from breakaway.api import parse_tool_call

    for value in ("a.py", "a</parameter>.py"):
        text = f"<function=Read><parameter=file_path>{value}</parameter>\nreading it</function>"
        assert parse_tool_call(text, {"Read": {}}) == ("Read", {"file_path": value})


def test_tool_call_values_follow_anyof_and_type_lists():
    from breakaway.api import parse_tool_call

    tools = {
        "f": {
            "ids": {"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}]},
            "n": {"type": ["integer", "null"]},
            "opts": {"oneOf": [{"type": "object"}, {"type": "boolean"}]},
            "label": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            "mode": {"enum": ["fast", "slow"]},
            "free": {},
        }
    }

    def call(**kw):
        return "<function=f>" + "".join(f"<parameter={k}>\n{v}\n</parameter>" for k, v in kw.items()) + "</function>"

    assert parse_tool_call(call(ids="[1, 2]", n="null", opts='{"a": 1}', label="7", mode="fast", free="3"), tools) == (
        "f",
        {"ids": [1, 2], "n": None, "opts": {"a": 1}, "label": "7", "mode": "fast", "free": "3"},
    )
    # not JSON: Python's quotes and literals, for arrays and objects only
    assert parse_tool_call(call(ids="(1, 2)", opts="{'a': True}", n="None"), tools) == (
        "f",
        {"ids": [1, 2], "opts": {"a": True}, "n": "None"},
    )
    assert parse_tool_call(call(ids="all of them", opts="__import__('os')"), tools) == (
        "f",
        {"ids": "all of them", "opts": "__import__('os')"},
    )


_TEXT = [
    "",
    " ",
    "\n",
    "\r\n",
    "\r",
    "\t",
    "\\",
    "\\n",
    '"',
    "'",
    "{",
    "}",
    "[",
    "]",
    "<",
    ">",
    "</",
    "=",
    "é",
    "日本語",
]
_TEXT += ["😀", "\u200b", "\u202e", "a\u0301", "\x00", "\u2028", "null", "true", "007", "-1.5e10", '{"a": [1, "b"]}']
_TEXT += [
    "    indented",
    "def f(x):\n    return x\n",
    "<|im_end|>",
    "</think>",
    '<div class="x">',
    "<function>",
    "x" * 50,
]
_TAGS = ["</parameter>", "<parameter=x>", "<parameter=", "<parameter>", "</function>", "<function=f>", "<function="]
_TAGS += ["<tool_call>", "</tool_call>", "\n"]
_NUMBERS = [0, -1, 7, 2**31, -(2**63), 2**64, 10**30, -(10**400), 0.0, 0.1, -2.5, 1e308, 5e-324, 1e23, 1e-7]
_KINDS = ["string", "integer", "number", "boolean", "array", "object"]


def _random_value(r, kind, pool, depth=2):
    """A value of a JSON type: text of the pool's pieces and of any characters, numbers of any size, nested arrays."""
    if kind == "string":
        char = lambda: chr(
            r.choice([r.randrange(0x20, 0x7F), r.randrange(0xA0, 0xD800), r.randrange(0xF900, 0x110000)])
        )
        return "".join(r.choice(pool) if r.random() < 0.8 else char() for _ in range(r.choice([0, 1, 1, 2, 3, 5, 8])))
    if kind == "integer":
        return r.choice([n for n in _NUMBERS if isinstance(n, int)] + [r.randrange(-(10**6), 10**6)])
    if kind == "number":
        return r.choice(_NUMBERS + [r.uniform(-1e6, 1e6)])
    if kind == "boolean":
        return r.random() < 0.5
    kinds = r.choices([*_KINDS[: 6 if depth else 4], None], k=r.randrange(4))
    inner = [k and _random_value(r, k, pool, depth - 1) for k in kinds]
    return inner if kind == "array" else {_random_value(r, "string", pool): v for v in inner}


@pytest.mark.parametrize("quoting", [False, True])
def test_random_tool_calls_come_back_as_given(chat, quoting):
    """Calls written as the model's template writes them come back with every value as given. A value that quotes the
    format's tags may get its call refused, but no call runs with another value. The shapes that still do are skipped
    here: a close and a whole next parameter, which reads as a real one and is kept that way in
    test_a_quoted_parameter_with_a_new_name_still_ends_the_value, and the two expected failures below."""
    r = random.Random(0)
    pool = _TEXT + _TAGS * 3 * quoting
    exact = 0
    for case in range(1000):
        tools, calls = {}, []
        for _ in range(r.choice([1, 1, 1, 2, 3])):
            name = "".join(r.choices(string.ascii_letters + string.digits + "_-", k=r.choice([1, 3, 8, 20, 64])))
            if name in tools:
                continue
            kinds = {"".join(r.choices(string.ascii_letters, k=r.choice([1, 4, 12]))): r.choice(_KINDS) for _ in "1234"}
            kinds = dict(list(kinds.items())[: r.randrange(5)])
            schema = {"type": "object", "properties": {k: {"type": kind} for k, kind in kinds.items()}}
            tools[name] = {"name": name, "input_schema": schema}
            args = {k: _random_value(r, kind, pool) for k, kind in kinds.items()}
            calls.append({"type": "tool_use", "id": f"t{len(calls)}", "name": name, "input": args})
        written = [
            v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for c in calls for v in c["input"].values()
        ]
        nested = [v for c in calls for v in c["input"].values() if not isinstance(v, str)]
        # A close and then a whole next parameter inside a value can't be told from the real ones: the value ends there.
        if any(
            re.search(r"</parameter>\s*<parameter=[^<>\n]*>|<function=[^<>\n]*>\s*(<parameter=|</function>)", v)
            for v in written
        ):
            continue
        # The encoder writes a tag inside an array or object as the tag's own token.
        if "</tool_call>" in json.dumps(nested):
            continue
        messages = [{"role": "user", "content": "x"}, {"role": "assistant", "content": calls}]
        turns, options = to_chat({"tools": list(tools.values()), "messages": [*messages, messages[0]]})
        ids = chat.encode(turns[:2], tools=options["tools"], add_generation_prompt=False, enable_thinking=False)
        turn = len(ids) - 1 - ids[::-1].index(chat.special["<|im_start|>"])
        reply = ids[
            ids.index(chat.special["<tool_call>"], turn) : len(ids) - 1 - ids[::-1].index(chat.special["<|im_end|>"])
        ]
        asm = Assembler(chat, thinking=False, tools=options["tools"])
        for t in reply:
            asm.token(t)
        asm.finish(True)
        read = [json.dumps([b["name"], b["input"]]) for b in asm.content if b.get("name") in tools]
        given = [json.dumps([c["name"], c["input"]]) for c in calls]
        left = iter(given)
        assert all(call in left for call in read), (case, chat.decode(reply), read)
        assert quoting or read == given, (case, chat.decode(reply), read)
        exact += read == given
    assert exact > 800, exact


QUOTED_TAG = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a quoted tag of the call format moves where a value or the call ends; listed in the README's Known issues",
)


@QUOTED_TAG
def test_a_call_start_quoted_in_one_value_does_not_take_in_the_next():
    from breakaway.api import parse_tool_call

    old, new = "see <function=f>\n<parameter=x>", "gone </function> now"
    call = f"<function=Edit>\n<parameter=old_string>\n{old}\n</parameter>\n<parameter=new_string>\n{new}\n</parameter>\n</function>"
    assert parse_tool_call(call, {"Edit": {}}) in (None, ("Edit", {"old_string": old, "new_string": new}))


@QUOTED_TAG
def test_a_call_end_quoted_as_its_own_token_does_not_cut_the_value(chat):
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    opens, closes = chat.special["<tool_call>"], chat.special["</tool_call>"]
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    start = "\n<function=get_weather>\n<parameter=city>\nx</parameter>\n</function>\n"
    for t in [opens, *enc(start), closes, *enc(" y\n</parameter>\n</function>\n"), closes]:
        asm.token(t)
    asm.finish(True)
    read = [b["input"] for b in asm.content if b.get("name") == "get_weather"]
    assert read in ([], [{"city": "x</parameter>\n</function>\n</tool_call> y"}])


def test_a_value_keeps_its_last_carriage_return():
    from breakaway.api import parse_tool_call

    call = "<function=Edit>\n<parameter=old_string>\n{}\n</parameter>\n</function>"
    for value in ("x = 1\r", "\r", "\r\nx = 1\r"):
        assert parse_tool_call(call.format(value), {"Edit": {}}) == ("Edit", {"old_string": value})


def test_a_call_missing_a_required_parameter_is_counted(chat):
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    tools = [{**WEATHER, "input_schema": {**WEATHER["input_schema"], "required": ["city", "days"]}}]
    _, options = to_chat({"tools": tools, "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    _run(
        asm,
        [chat.special["<tool_call>"]]
        + enc("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n")
        + [chat.special["</tool_call>"]],
    )
    assert asm.tool_uses == 1 and asm.bad_calls == 1 and asm.missing_required == 1
    assert asm.content[0]["input"] == {"city": "Paris"}


def test_assembler_turns_tool_calls_into_tool_use_blocks(chat):
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    ids = enc("Let me check.\n\n") + [chat.special["<tool_call>"]]
    ids += enc(
        "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n"
    )
    ids += [chat.special["</tool_call>"]] + enc("\n")
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    events = _run(asm, ids)
    assert asm.tool_uses == 1
    assert asm.content[0] == {"type": "text", "text": "Let me check."}
    use = asm.content[1]
    assert use["type"] == "tool_use" and use["name"] == "get_weather" and use["input"] == {"city": "Paris", "days": 2}
    deltas = [e[1]["delta"] for e in events if e[0] == "content_block_delta" and e[1]["index"] == 1]
    assert [json.loads(d["partial_json"]) for d in deltas] == [{"city": "Paris", "days": 2}]
    assert len(asm.content) == 2  # the newline after the call makes no block


def test_a_call_whose_value_quotes_the_call_tags_is_read_whole(chat):
    """The model may write the quoted tags as the same single tokens that open and close its own call."""
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    opens, closes = chat.special["<tool_call>"], chat.special["</tool_call>"]
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    quoted = "<function=f>\n<parameter=city>\nOslo\n</parameter>\n</function>\n"
    head, tail = enc("<function=get_weather><parameter=city>"), enc("</parameter></function>")
    for value, want in (
        ([opens] + enc(quoted) + [closes], f"<tool_call>{quoted}</tool_call>"),
        ([closes] + enc(" alone"), "</tool_call> alone"),
    ):
        asm = Assembler(chat, thinking=False, tools=options["tools"])
        for t in [opens, *head, *value, *tail, closes]:
            asm.token(t)
        asm.finish(True)
        assert [b.get("input") for b in asm.content] == [{"city": want}] and asm.bad_calls == 0


def test_a_value_may_name_the_call_tags_in_any_order(chat):
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    opens, closes = chat.special["<tool_call>"], chat.special["</tool_call>"]
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    head, tail = enc("<function=get_weather><parameter=city>["), enc("]</parameter></function>")
    for t in [opens, *head, closes, *enc(", "), opens, *tail, closes]:
        asm.token(t)
    asm.finish(True)
    assert [b["input"] for b in asm.content] == [{"city": "[</tool_call>, <tool_call>]"}]


@pytest.mark.parametrize("tagged", [True, False])
def test_two_edits_that_wrap_a_block_are_not_run_as_one(chat, tagged):
    """The first adds a quoted call's start and the second its end, so the two together look like one whole call."""
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    opens, closes = [chat.special["<tool_call>"]], [chat.special["</tool_call>"]]
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    start = opens * tagged + enc("<function=f>\n<parameter=x>")
    end = enc("</function>") + closes * tagged
    for value in (start, end):
        call = enc("<function=get_weather><parameter=city>") + value + enc("</parameter></function>")
        for t in opens + call + closes:
            asm.token(t)
    asm.finish(True)
    assert [b.get("name") for b in asm.content] == [None, "unreadable_tool_call"]
    assert [b.get("input") for b in asm.content] == [None, {}] and asm.bad_calls == 1 and asm.missing_required == 0


@pytest.mark.parametrize(
    "value, calls", [("<function=", 2), ("</function>", 2), ("<function=x>\nA", 2), ("<function=x><parameter=y>", 0)]
)
def test_two_calls_are_never_run_together(chat, value, calls):
    """A value with one unmatched tag of the format: both calls are read, or the client refuses them as one."""
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    opens, closes = chat.special["<tool_call>"], chat.special["</tool_call>"]
    tools = {"tools": [{**WEATHER, "name": name} for name in ("f", "g")]}
    _, options = to_chat({**tools, "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    first, second = (f"<function={f}><parameter=city>{v}</parameter></function>" for f, v in (("f", value), ("g", "b")))
    for t in [opens, *enc(first), closes, opens, *enc(second), closes]:
        asm.token(t)
    asm.finish(True)
    if calls:
        assert [b["input"] for b in asm.content] == [{"city": value}, {"city": "b"}]
    else:
        text = f"<tool_call>{first}</tool_call><tool_call>{second}</tool_call>"
        assert asm.content[0] == {"type": "text", "text": text}
        assert [(b["name"], b["input"]) for b in asm.content[1:]] == [("unreadable_tool_call", {})]
        assert asm.bad_calls == 1 and asm.missing_required == 0


@pytest.mark.parametrize("tagged", [True, False])
def test_a_reply_that_stops_after_a_quoted_call_is_not_run(chat, tagged):
    """The value around the quoted call never ended, so the call would write half of it."""
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    opens, closes = [chat.special["<tool_call>"]], [chat.special["</tool_call>"]]
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    quoted = enc("<function=f><parameter=city>b</parameter></function>")
    quoted = opens + quoted + closes if tagged else quoted
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    for t in [*opens, *enc("<function=get_weather><parameter=city>a "), *quoted]:
        asm.token(t)
    asm.finish(True)
    assert [b.get("name") for b in asm.content] == [None, "unreadable_tool_call"]
    assert [b.get("input") for b in asm.content] == [None, {}] and asm.bad_calls == 1 and asm.missing_required == 0


@pytest.mark.parametrize(
    "reply, stop, kinds",
    [
        ("<function=get_weather><parameter=city>Paris</parameter></function>", "tool_use", ["tool_use"]),
        (" starts a call.", "end_turn", ["text"]),
        (" starts a call.", "max_tokens", []),
    ],
)
def test_a_reply_that_ends_inside_a_call_says_how_it_ended(chat, qwen4_path, reply, stop, kinds):
    ids = [chat.special["<tool_call>"]] + chat.tokenizer.encode(reply, add_special_tokens=False).ids
    last = ids.pop() if stop == "max_tokens" else chat.special["<|im_end|>"]
    srv, url = _fake_server(qwen4_path, _FakeEngine(ids, last))
    body = {**SHORT, "max_tokens": 64, "tools": [WEATHER]}
    try:
        got = json.loads(_post(url + "/v1/messages", body).read())
        assert got["stop_reason"] == stop
        assert [b["type"] for b in got["content"]] == kinds
        events = _events(_post(url + "/v1/messages", {**body, "stream": True}))
        assert events[-2]["delta"]["stop_reason"] == stop
        names = [e["type"] for e in events]
        assert names.count("content_block_start") == names.count("content_block_stop") == len(kinds)
    finally:
        srv.shutdown()


def test_a_whole_call_that_lacks_only_its_closing_tag_is_used(chat):
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    call = "<function=get_weather><parameter=city>{}</parameter></function>"
    for city, end in (
        ("Paris", []),
        ("<function=x><parameter=y>", [chat.special["</tool_call>"]]),
    ):  # the second never balances
        asm = Assembler(chat, thinking=False, tools=options["tools"])
        for t in [chat.special["<tool_call>"], *enc(call.format(city)), *end]:
            asm.token(t)
        asm.finish(True)
        assert asm.content[0]["input"] == {"city": city} and asm.tool_uses == 1 and asm.bad_calls == 0


NEXT = "</parameter></function></tool_call><tool_call><function=f><parameter=city>"


@pytest.mark.parametrize(
    "name, call, required, sent",
    [
        ("f", "<function=f><parameter=city>Paris</function>", ["city"], True),
        ("f", "<function= f >\n<parameter=city>Paris", ["city"], True),
        ("f", "<function=f><parameter=city>a</parameter><parameter=city>b</parameter></function>", ["city"], True),
        ("f", "<function=f><parameter=city>Paris</function>", [], True),
        ("f", f"<function=f><parameter=city><function=x><parameter=y>{NEXT}b</parameter></function>", [], True),
        ("mcp__a__f", "<function=mcp__a__f><parameter=city>Paris</function>", ["city"], True),
        ("f", "<function=other><parameter=city>Paris</function>", ["city"], True),
        ("f", "<function=f> names the tool.", ["city"], False),
        ("f", "It opens with <function=f><parameter=city>", ["city"], False),
    ],
)
def test_a_call_that_cannot_be_read_comes_back_to_the_model(chat, name, call, required, sent):
    """Its text is shown, then a call to a tool the client doesn't have: the client refuses it and runs nothing,
    for any tool, and the model can try again. Text that only writes about the format stays text."""
    tools = [{**WEATHER, "name": name, "input_schema": {**WEATHER["input_schema"], "required": required}}]
    _, options = to_chat({"tools": tools, "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    ids = chat.tokenizer.encode(call, add_special_tokens=False).ids
    events = []
    for t in [chat.special["<tool_call>"], *ids, chat.special["</tool_call>"]]:
        events += asm.token(t)
    events += asm.finish(True)
    assert asm.bad_calls == 1 and asm.missing_required == 0 and asm.tool_uses == sent
    assert asm.content[0] == {"type": "text", "text": f"<tool_call>{call}</tool_call>"}
    assert [(b["name"], b["input"]) for b in asm.content[1:]] == [("unreadable_tool_call", {})] * sent
    assert asm.unreadable == call
    kinds = ["content_block_start", "content_block_delta", "content_block_stop"]
    assert [(e, d["index"]) for e, d in events] == [(k, i) for i in range(1 + sent) for k in kinds]


def test_an_unreadable_call_stays_text_without_a_retry_and_never_takes_a_name_the_client_has(chat):
    """retry=False (the model is stuck on one call) ends the turn with the text. The refused name never matches one of
    the request's tools."""
    call = "<function=f><parameter=city>Paris</function>"
    taken = {**WEATHER, "name": "unreadable_tool_call"}
    _, options = to_chat({"tools": [WEATHER, taken], "messages": [{"role": "user", "content": "x"}]})
    for retry, names in ((True, ["unreadable_tool_call_"]), (False, [])):
        asm = Assembler(chat, thinking=False, tools=options["tools"], retry=retry)
        for t in [chat.special["<tool_call>"], *chat.tokenizer.encode(call, add_special_tokens=False).ids]:
            asm.token(t)
        asm.finish(True)
        assert [b["name"] for b in asm.content[1:]] == names and asm.bad_calls == 1


def test_two_unreadable_calls_in_a_row_end_the_retries():
    from breakaway.server import stuck_on_unreadable

    refused = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "x"},
            {"type": "tool_use", "id": "t", "name": "unreadable_tool_call", "input": {}},
        ],
    }
    result = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t", "content": "No such tool", "is_error": True}],
    }
    ran = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]}
    ask = {"role": "user", "content": "go"}
    assert stuck_on_unreadable([ask, refused, result, refused, result])
    assert not stuck_on_unreadable([ask, refused, result])
    assert not stuck_on_unreadable([ask, refused, result, ran, result, refused, result])
    assert not stuck_on_unreadable([ask, {"role": "assistant", "content": "plain"}, ask, refused, result])
    assert not stuck_on_unreadable([ask, refused, result, refused, result, ask])
    assert not stuck_on_unreadable([ask, refused, result, ask, refused, result])
    assert not stuck_on_unreadable(
        [ask, refused, result, {**refused, "content": [{"type": "tool_use", "name": None}]}, result]
    )


def test_system_messages_and_text_beside_a_result_do_not_hide_a_stuck_model():
    """Claude Code sends its own notes as system messages, and as text blocks in the message with the tool results."""
    from breakaway.server import stuck_on_unreadable

    refused = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "unreadable_tool_call"}]}
    block = {"type": "tool_result", "tool_use_id": "t", "content": "No such tool", "is_error": True}
    result = {"role": "user", "content": [block]}
    noted = {"role": "user", "content": [block, {"type": "text", "text": "Respond with text only."}]}
    ask = {"role": "user", "content": [{"type": "text", "text": "go"}]}
    for note in ({"role": "system", "content": "x"}, {"role": "system", "content": [{"type": "text", "text": "x"}]}):
        assert stuck_on_unreadable([ask, note, refused, result, refused, result, note])
        assert stuck_on_unreadable([ask, refused, result, note, refused, result])
        assert not stuck_on_unreadable([ask, note, refused, result, note])
        assert not stuck_on_unreadable([ask, refused, result, note, ask, refused, result])
    assert stuck_on_unreadable([ask, refused, noted, refused, noted])
    assert stuck_on_unreadable([ask, refused, result, result, refused, noted])
    assert not stuck_on_unreadable([ask, refused, result, refused, noted, ask])


def test_a_message_with_no_blocks_is_not_a_tool_result():
    from breakaway.server import answers_tool_calls, stuck_on_unreadable

    refused = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "unreadable_tool_call"}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t"}]}
    empty = {"role": "user", "content": []}
    assert stuck_on_unreadable([refused, result, refused, result]) and answers_tool_calls([refused, result])
    assert not stuck_on_unreadable([refused, result, refused, empty]) and not answers_tool_calls([refused, empty])
    assert not stuck_on_unreadable([refused, empty, refused, result])


def test_a_call_with_a_close_in_its_value_and_none_after_it_is_not_run(chat):
    """The value may have ended at the close, with text after it."""
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    asm = Assembler(chat, thinking=False, tools=options["tools"])
    call = "<tool_call><function=get_weather><parameter=city>a</tool_call>b</parameter></function>"
    for t in chat.tokenizer.encode(call, add_special_tokens=False).ids:
        asm.token(t)
    asm.finish(True)
    assert asm.content[0] == {"type": "text", "text": call}
    assert [b["input"] for b in asm.content[1:]] == [{}] and asm.bad_calls == 1


def test_a_reply_that_names_the_call_tag_keeps_its_text(chat):
    """The tag is one token, quoted or not. A reply that ends by itself keeps what follows; one cut off mid-call
    drops the unfinished call."""
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    ids = enc("Calls start with") + [chat.special["<tool_call>"]] + enc(" and hold one function.")
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    for ended, rest in ((True, "<tool_call> and hold one function."), (False, "")):
        asm = Assembler(chat, thinking=False, tools=options["tools"])
        for t in ids:
            asm.token(t)
        asm.finish(ended)
        assert "".join(b["text"] for b in asm.content) == "Calls start with" + rest
        assert asm.bad_calls == ended and asm.tool_uses == 0


def test_a_tool_round_trip(server):
    """The model calls the tool (stop_reason tool_use, the arguments as an object),
    then answers from the tool's result."""
    body = {
        "model": "qwen4",
        "max_tokens": 256,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "tools": [WEATHER],
        "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
    }
    events = _events(_post(server + "/v1/messages", {**body, "stream": True}))
    assert events[-2]["delta"]["stop_reason"] == "tool_use"
    starts = [e["content_block"] for e in events if e["type"] == "content_block_start"]
    use = starts[-1]
    assert use["type"] == "tool_use" and use["name"] == "get_weather" and use["input"] == {}
    args = json.loads(
        "".join(
            e["delta"]["partial_json"]
            for e in events
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta"
        )
    )
    assert "paris" in args["city"].lower()

    reply = json.loads(_post(server + "/v1/messages", body).read())  # the same, not streamed
    assert reply["stop_reason"] == "tool_use" and reply["content"][-1]["input"] == args
    messages = body["messages"] + [
        {"role": "assistant", "content": reply["content"]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": reply["content"][-1]["id"], "content": "23 C, light rain"}
            ],
        },
    ]
    answer = json.loads(_post(server + "/v1/messages", {**body, "messages": messages}).read())
    assert answer["stop_reason"] == "end_turn"
    assert "23" in answer["content"][-1]["text"] and "rain" in answer["content"][-1]["text"].lower()


def test_assembler_tool_calls_after_thinking_first_and_twice(chat):
    """Block indices run in order with one start and one stop each and no empty text block, for
    thinking then two calls, and for a call as the first output."""
    enc = lambda s: chat.tokenizer.encode(s, add_special_tokens=False).ids
    call = lambda city: (
        [chat.special["<tool_call>"]]
        + enc(f"\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n")
        + [chat.special["</tool_call>"]]
    )
    _, options = to_chat({"tools": [WEATHER], "messages": [{"role": "user", "content": "x"}]})
    cases = [
        (
            True,
            enc("I should check both.\n")
            + [chat.special["</think>"]]
            + enc("\n\n")
            + call("Paris")
            + enc("\n")
            + call("Rome")
            + enc("\n"),
            ["thinking", "tool_use", "tool_use"],
        ),
        (False, call("Oslo") + enc("\n"), ["tool_use"]),
        (False, call("Oslo") + enc("\nDone."), ["tool_use", "text"]),
    ]
    for thinking, ids, kinds in cases:
        asm = Assembler(chat, thinking=thinking, tools=options["tools"])
        events = _run(asm, ids)
        assert [b["type"] for b in asm.content] == kinds
        starts = [e[1]["index"] for e in events if e[0] == "content_block_start"]
        stops = [e[1]["index"] for e in events if e[0] == "content_block_stop"]
        assert starts == stops == list(range(len(kinds)))
        assert all(b.get("text", "x") for b in asm.content)
    assert [b["input"]["city"] for b in asm.content if b["type"] == "tool_use"] == ["Oslo"]


def test_prefix_cache_evicts_turn_ends_before_chunk_snapshots(qwen4):
    from breakaway.prefix_cache import PrefixCache

    ids = eval_ids()
    engine = PrefixCache(qwen4, None, max_len=4096, snapshots=3, chunk=32)
    for n in (40, 50, 70):  # one conversation growing: ends at 39, 49, 69; multiples 32, 64
        list(engine.start(ids[:n], 1, None, 0)[0])
    assert [len(e.ids) for e in engine.entries] == [32, 64, 69]
    engine = PrefixCache(qwen4, None, max_len=4096, snapshots=0, chunk=32)
    list(engine.start(ids[:40], 1, None, 0)[0])
    assert engine.entries == []


@pytest.mark.parametrize("slots", [2, 1])
def test_a_side_request_leaves_the_conversation_warm(qwen4, head, slots):
    """With two cache slots an unrelated side request takes the other slot, so the conversation's
    next turn stays warm. With one, the side request overwrites it and the turn starts cold."""
    from breakaway.prefix_cache import PrefixCache

    ids = eval_ids()
    engine = PrefixCache(qwen4, head, max_len=4096, slots=slots)
    for prompt, want_hit, want_slot in ((ids[:300], 0, 0), (ids[1000:1200], 0, 1), (ids[:450], 299, 0)):
        s, hit = engine.start(prompt, 8, None, 0)
        list(s)
        s.close()
        if slots == 2:
            assert (hit, engine.last["slot"]) == (want_hit, want_slot)
    if slots == 1:
        assert hit == 0


def test_official_client_streams_text_and_tool_use(server):
    """The anthropic SDK's stream helper reads our events into a message: text,
    then a tool call with its input, stop reason tool_use."""
    anthropic = pytest.importorskip("anthropic")

    client = anthropic.Anthropic(base_url=server, api_key="unused", max_retries=0)
    off = {"type": "disabled"}
    with client.messages.stream(
        model="local",
        max_tokens=32,
        thinking=off,
        extra_body={"temperature": 0},
        messages=[{"role": "user", "content": "Say hello."}],
    ) as s:
        text = "".join(s.text_stream)
        msg = s.get_final_message()
    assert text and msg.content[-1].type == "text" and msg.content[-1].text == text.strip()
    assert msg.usage.output_tokens > 0

    with client.messages.stream(
        model="local",
        max_tokens=200,
        thinking=off,
        extra_body={"temperature": 0},
        tools=[WEATHER],
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
    ) as s:
        msg = s.get_final_message()
    calls = [b for b in msg.content if b.type == "tool_use"]
    assert msg.stop_reason == "tool_use" and calls[0].name == "get_weather" and calls[0].input == {"city": "Paris"}


@pytest.mark.parametrize("case", ["shares only the start", "leaves inside the tools"])
def test_a_subagent_takes_the_other_slot(qwen4, head, case):
    """A subagent sharing only the start, or leaving inside the tools, takes the other slot; later divergences stay."""
    from breakaway.prefix_cache import PrefixCache

    ids = eval_ids()
    other = ids[::-1]
    pin = 1000  # where the conversation's tools end and its system text starts
    steps = {
        "shares only the start": [
            (ids[:900], None, 0, 0),
            (ids[:128] + ids[1500:1700], None, 0, 1),
            (ids[:1000], None, 899, 0),
            (ids[:960] + ids[2000:2100], None, 960, 0),  # leaves at 960 (a chunk multiple): loses 39 cached tokens
        ],
        "leaves inside the tools": [
            (ids[:1600], pin, 0, 0),
            (ids[:500] + other[:300], None, 0, 1),  # shares 448 cached tokens, more than route_after
            (ids[:1610], pin, 1599, 0),
            (ids[:1280] + other[:100], pin, 1280, 0),  # a rewind past the pin: loses 329
            (ids[:1010] + other[:200], pin, pin, 0),  # system text changed after the tools: loses 379
        ],
    }[case]
    engine = PrefixCache(
        qwen4, head, max_len=4096, chunk=64, route_after=256, snapshots=32
    )  # keep every chunk snapshot
    for prompt, p, want_hit, want_slot in steps:
        s, hit = engine.start(prompt, 4, None, 0, pin=p)
        list(s)
        s.close()
        assert (hit, engine.last["slot"]) == (want_hit, want_slot), (len(prompt), hit, engine.last)


def test_thinking_budget_closes_the_thinking_and_answers_from_there(server, chat):
    """Once thinking reaches budget_tokens the server closes it itself and the model answers.
    Which answer is not pinned, since the first token after the close is a near-tie."""
    budget = 48
    body = {
        "model": "qwen4",
        "max_tokens": 160,
        "temperature": 0,
        "thinking": {"type": "enabled", "budget_tokens": budget},
        "messages": [{"role": "user", "content": "Is 391 a prime number? Think it through."}],
    }
    reply = json.loads(_post(server + "/v1/messages", body).read())
    blocks = reply["content"]
    assert [b["type"] for b in blocks[:2]] == ["thinking", "text"], blocks
    assert chat.think_close[-1] == chat.special["</think>"]
    assert blocks[0]["thinking"].endswith(
        "give the solution based on the thinking directly now."
    )  # the block is trimmed
    assert blocks[1]["text"].strip() and not blocks[1]["text"].lstrip().startswith(".")
    answer_tokens = reply["usage"]["output_tokens"] - budget - len(chat.think_close)
    assert answer_tokens >= 1


def test_resume_feeds_the_live_cache_and_goes_on_exactly(qwen4, head, qwen4_path):
    """PrefixCache.resume after a closed stream goes on as uninterrupted greedy decoding. The two
    may part only at a near-tie within the frozen margin, as checking calls round differently."""
    from breakaway.prefix_cache import PrefixCache

    from .reference import floor_dir

    allowed = json.loads((floor_dir(qwen4_path) / "guess_check_margin.json").read_text())["allowed_margin"]

    def margin_at(prompt, before):
        """Plain greedy's top-2 margin at the token after prompt + before (one-token calls)."""
        cache = qwen4.make_cache(4096)
        for s in range(0, len(prompt), 512):
            last = qwen4.forward(mx.array([prompt[s : s + 512]]), cache)
        for t in before:
            last = qwen4.forward(mx.array([[t]]), cache)
        top2 = mx.topk(last[0, -1].astype(mx.float32), 2)
        return (top2.max() - top2.min()).item()

    ids = eval_ids()[:700]
    engine = PrefixCache(qwen4, head, max_len=4096)
    # Up to 90 tokens no pick after the cut is a near tie that the order of rounds could flip.
    N = 90
    s, _ = engine.start(ids, N, None, 0)
    whole = list(s)
    s.close()
    for fed in (0, 1, 7):
        s, _ = engine.start(ids, N, None, 0)
        got = []
        for t in s:
            got.append(t)
            if len(got) == 40:
                break
        s.close()
        tail = engine.resume(len(ids) + 40 + fed, whole[39 : 40 + fed], N - 40 - fed, None, 0)
        assert tail is not None
        resumed = got + whole[40 : 40 + fed] + list(tail)
        assert len(resumed) == len(whole), fed
        i = next((i for i, (a, b) in enumerate(zip(whole, resumed)) if a != b), None)
        if i is None:
            continue
        assert i >= 40 + fed, (fed, i)  # what was streamed and fed is never in question
        m = margin_at(ids, whole[:i])
        print(f"\nfed {fed}: first difference at token {i}, plain margin {m:.4f} (allowed {allowed})")
        assert m <= allowed, (fed, i, m)


def test_resume_without_the_head_goes_on_exactly(qwen4_with):
    """A plain stream (no --mtp) closed early has fed its last token, so a resume must not feed
    it again. With exact short calls the resumed run equals the uninterrupted one."""
    from breakaway.prefix_cache import PrefixCache

    exact = qwen4_with(exact_short_calls=True)
    ids = eval_ids()[:700]
    engine = PrefixCache(exact, None, max_len=4096)
    N = 90
    s, _ = engine.start(ids, N, None, 0)
    whole = list(s)
    s.close()
    for fed in (1, 3, 0):  # the double feed is checked first
        s, _ = engine.start(ids, N, None, 0)
        got = []
        for t in s:
            got.append(t)
            if len(got) == 40:
                break
        s.close()
        tail = engine.resume(len(ids) + 40 + fed, whole[39 : 40 + fed], N - 40 - fed, None, 0)
        if fed == 0:
            assert tail is None
            continue
        assert got + whole[40 : 40 + fed] + list(tail) == whole, fed


def test_resume_with_exact_short_calls_goes_on_exactly(qwen4_with, mtp_path):
    """With exact_short_calls the resume equals the uninterrupted run token for token, with no
    near-tie allowance. So the allowance above covers only the checking calls' rounding."""

    from breakaway.models.qwen4.mtp import load_mtp
    from breakaway.prefix_cache import PrefixCache

    exact = qwen4_with(exact_short_calls=True)
    ids = eval_ids()[:700]
    engine = PrefixCache(exact, load_mtp(exact, mtp_path, bits=4), max_len=4096)
    N = 90
    s, _ = engine.start(ids, N, None, 0)
    whole = list(s)
    s.close()
    for fed in (0, 1, 3):
        s, _ = engine.start(ids, N, None, 0)
        got = []
        for t in s:
            got.append(t)
            if len(got) == 40:
                break
        s.close()
        tail = engine.resume(len(ids) + 40 + fed, whole[39 : 40 + fed], N - 40 - fed, None, 0)
        assert tail is not None
        assert got + whole[40 : 40 + fed] + list(tail) == whole, fed


def test_thinking_budget_is_the_smaller_of_the_request_and_the_server():
    """--think-budget bounds a request's own thinking.budget_tokens: a client sending 31,999 does not lift the
    cap. After tool results --after-tool-think-budget, when set, takes its place."""
    from types import SimpleNamespace

    from breakaway.server import Handler, ServerConfig

    def budget(req, cap, after_tool=False, after_cap=0):
        h = Handler.__new__(Handler)
        h.server = SimpleNamespace(config=ServerConfig(think_budget=cap, after_tool_think_budget=after_cap))
        return h._think_budget(req, after_tool)

    assert budget(31999, 6144) == 6144
    assert budget(1024, 6144) == 1024
    assert budget(None, 6144) == 6144
    assert budget(2048, 0) == 2048
    assert budget(None, 0) is None
    assert budget(None, 2048, after_tool=True, after_cap=512) == 512
    assert budget(None, 2048, after_tool=False, after_cap=512) == 2048
    assert budget(None, 2048, after_tool=True) == 2048
    assert budget(256, 2048, after_tool=True, after_cap=512) == 256
    assert budget(None, 0, after_tool=True, after_cap=512) == 512
    assert budget(None, 512, after_tool=True, after_cap=2048) == 2048


def test_only_tool_results_alone_count_as_answering_tool_calls():
    from breakaway.server import answers_tool_calls

    result = {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
    text = {"type": "text", "text": "now add a test"}
    asked = {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]}
    note = {"role": "system", "content": "x"}
    user = lambda content: {"role": "user", "content": content}
    assert answers_tool_calls([user("hi"), asked, user([result])])
    assert answers_tool_calls([asked, user([result, result]), note])
    assert answers_tool_calls([asked, user([result]), user([result])])
    for content in ([result, text], [text], "go on", []):
        assert not answers_tool_calls([asked, user(content)])
    assert not answers_tool_calls([asked, user([text]), user([result])])
    assert not answers_tool_calls([asked, user("also"), user([result])])
    assert not answers_tool_calls([asked, user([result]), {"role": "assistant", "content": "done"}, note])


def test_eviction_keeps_early_snapshots_for_a_shared_start(qwen4, head, monkeypatch):
    """When a long prompt makes more snapshots than a slot keeps, the kept ones stay spread out,
    shortest included, so a prompt sharing only its start finds one near the split."""
    from breakaway.prefix_cache import PrefixCache

    taken = []
    snapshot = qwen4.snapshot
    monkeypatch.setattr(qwen4, "snapshot", lambda cache: taken.append(cache.position) or snapshot(cache))
    ids = eval_ids()
    engine = PrefixCache(qwen4, head, max_len=4096, snapshots=6, chunk=64, slots=1)
    s, _ = engine.start(ids[:1500], 2, None, 0)
    list(s)
    s.close()
    lens = sorted(len(e.ids) for e in engine.entries)
    assert len(lens) == 6 and lens[0] == 64 and lens[-1] == 1499, lens
    assert sorted(p for p in taken if p) == lens  # only the kept ones were taken (0 is the new slot's empty one)
    assert max(b - a for a, b in zip(lens, lens[1:])) <= 2 * 1499 // 5, lens  # spread, not bunched at the end
    s, hit = engine.start(ids[:700] + ids[2000:2100], 2, None, 0)
    list(s)
    s.close()
    assert 700 - hit <= 2 * 1499 // 5 and hit > 0, (hit, lens)


def test_a_prefill_cancelled_partway_keeps_where_it_stopped(qwen4, head, monkeypatch):
    """A prefill the client cancels after some chunks keeps a snapshot at the point it reached."""
    from breakaway import speculative as sp
    from breakaway.prefix_cache import PrefixCache

    cancel, feed, fed = threading.Event(), sp.feed, []

    def feed_three(*a, **k):
        fed.append(1)
        if len(fed) == 3:
            cancel.set()
        return feed(*a, **k)

    monkeypatch.setattr(sp, "feed", feed_three)
    ids = eval_ids()
    engine = PrefixCache(qwen4, head, max_len=4096, snapshots=6, chunk=64, slots=1)
    assert engine.start(ids[:1500], 2, None, 0, cancel=cancel) == (None, 0)
    assert max(len(e.ids) for e in engine.entries) == 192
    s, hit = engine.start(ids[:1500], 2, None, 0)  # the retry resumes there, the draft head's state included
    assert hit == 192
    list(s)
    s.close()


def test_slots_of_different_lengths_take_only_what_fits(qwen4, head):
    """--slot-lens: a request goes to the short slot only if its prompt and reply fit there. A
    longer one stays in the long slot even when it is unrelated."""
    from breakaway.prefix_cache import PrefixCache

    ids = eval_ids()
    engine = PrefixCache(qwen4, head, chunk=64, slot_lens=[2048, 512])
    assert engine.max_len == 2048 and [s.max_len for s in engine.slots] == [2048, 512]
    # The conversation; an unrelated short request; another (the short slot again,
    # not the conversation's); the conversation goes on, still warm.
    for prompt, n, want_slot in (
        (ids[:1200], 4, 0),
        (ids[1300:1600], 4, 1),
        (ids[1600:2000], 4, 1),
        (ids[:1250], 4, 0),
    ):
        s, _ = engine.start(prompt, n, None, 0)
        list(s)
        s.close()
        assert engine.last["slot"] == want_slot, (len(prompt), engine.last)
    assert engine.last["hit"] == 1199
    # Fits the prompt but not prompt + reply: stays long.
    s, _ = engine.start(ids[1300:1700], 200, None, 0)
    list(s)
    s.close()
    assert engine.last["slot"] == 0


def test_default_effort_applies_only_when_the_request_names_none():
    """--default-effort applies to a request without output_config.effort. One that names an
    effort keeps its own, and thinking off stays off."""
    msgs, on = [{"role": "user", "content": "x"}], {"type": "adaptive"}
    assert to_chat({"messages": msgs, "thinking": on}, "low")[1] == {"reasoning_effort": "low"}
    got = to_chat({"messages": msgs, "thinking": on, "output_config": {"effort": "max"}}, "low")[1]
    assert got == {"reasoning_effort": "xhigh"}
    assert to_chat({"messages": msgs, "thinking": {"type": "disabled"}}, "low")[1] == {"enable_thinking": False}
    assert to_chat({"messages": msgs, "thinking": on})[1] == {}


@pytest.mark.parametrize("extra", [{}, {"thinking": None}])
def test_a_request_that_does_not_ask_for_thinking_gets_none(extra):
    """As in the Anthropic API. Claude Code leaves the field out when thinking is turned off
    (MAX_THINKING_TOKENS=0)."""
    msgs = [{"role": "user", "content": "x"}]
    assert to_chat({"messages": msgs, **extra}, "low")[1] == {"enable_thinking": False}


def test_a_pinned_snapshot_at_the_system_prompt_end_is_kept(qwen4, head):
    """start(pin=...) keeps a snapshot where the tools turn ends, outside eviction, so a later
    prompt sharing just that start restores all of it."""
    from breakaway.prefix_cache import PrefixCache

    ids = eval_ids()
    engine = PrefixCache(qwen4, head, max_len=4096, snapshots=3, chunk=64, slots=1)
    s, _ = engine.start(ids[:1500], 2, None, 0, pin=301)
    list(s)
    s.close()
    lens = [len(e.ids) for e in engine.entries]
    assert 301 in lens and len([n for n in lens if n != 301]) == 3, lens
    s, hit = engine.start(ids[:301] + ids[2000:2200], 2, None, 0, pin=301)
    list(s)
    s.close()
    assert hit == 301


def test_a_rewind_stays_in_its_slot(qwen4, head):
    """A rewind loses more than route_after cached tokens but stays in its slot, since the other
    slot holds none of its start and moving would reread all of it."""
    from breakaway.prefix_cache import PrefixCache

    ids = eval_ids()
    engine = PrefixCache(qwen4, head, max_len=4096, chunk=64, route_after=256, snapshots=32)  # routing, not eviction
    side = ids[1000:1100]  # an unrelated request (another start): takes the other slot
    # The conversation is the most recent: the other slot is the least recently used.
    for prompt, want_hit, want_slot in (
        (ids[:1500], 0, 0),
        (side, 0, 1),
        (ids[:1510], 1499, 0),
        (ids[:900] + ids[2000:2050], 896, 0),
    ):
        s, hit = engine.start(prompt, 4, None, 0)
        list(s)
        s.close()
        assert (hit, engine.last["slot"]) == (want_hit, want_slot), (len(prompt), hit, engine.last)


def test_a_growing_subagent_cuts_the_conversation_back_only_to_the_row_cap(qwen4, head, monkeypatch):
    """With equal slots a growing subagent keeps its slot. Past held_cap the conversation's slot
    drops to its longest fitting snapshot, pin kept. Its next turn matches a cold engine."""
    from breakaway.prefix_cache import PrefixCache

    for m in (qwen4, head):  # rows come in grow_by steps: small ones, so a 4K slot grows and shrinks
        monkeypatch.setattr(m, "grow_by", 256)
    ids = eval_ids()
    other = ids[::-1]  # the subagent's own text after the shared start
    main = ids[:2250]
    sub = [ids[:64] + other[:236], ids[:64] + other[:636], ids[:64] + other[:1266]]
    engine = PrefixCache(qwen4, head, max_len=4096, chunk=64, route_after=256, snapshots=8, held_cap=3072)

    def run(prompt, eng=engine, n=4):
        s, hit = eng.start(prompt, n, None, 0, pin=301 if prompt[:301] == ids[:301] else None, reserve=n)
        out = list(s)
        s.close()
        return hit, out

    run(main)
    assert engine.slots[0].cache.capacity == 2304
    for prompt in sub:
        run(prompt)
        assert engine.last["slot"] == 1, engine.last
    cut = engine.last["truncated"]
    assert [c["slot"] for c in cut] == [0] and cut[0]["rows_from"] == 2304 and cut[0]["rows_to"] <= 3072 - 1536, cut
    assert engine.slots[0].cache.capacity + engine.slots[1].cache.capacity <= 3072
    kept = sorted(len(e.ids) for e in engine.slots[0].entries)
    assert 301 in kept and max(kept) == cut[0]["tokens"] <= 1536, kept

    back = main + other[1500:1550]  # the conversation's next turn
    hit, out = run(back, n=8)
    assert (engine.last["slot"], hit) == (0, cut[0]["tokens"]), engine.last
    cold = PrefixCache(qwen4, head, max_len=4096, chunk=64, snapshots=8, slots=1)
    assert out == run(back, cold, n=8)[1]


# ---- robustness, model-free (a fake engine; the tokenizer only) -------------------------------


class _FakeEngine:
    """The worker's view of a PrefixCache: start() streams `reply` then <|im_end|>. hold and
    bad_last make it wait for a cancel or make reading .last fail."""

    head = None

    def __init__(self, reply: list, eos: int, hold=False, bad_last=0, trickle=False):
        self.mx, self.reply, self.eos, self.hold, self.bad_last = mx, reply, eos, hold, bad_last
        self.cancelled, self.calls, self.trickle, self.stopped = [], 0, trickle, []
        self.started = []  # (ids, turn_end) of each start

    @property
    def last(self):
        if self.bad_last:
            self.bad_last -= 1
            raise RuntimeError("numbers failed")
        return {"slot": 0, "hit": 0}

    def start(self, ids, n, sampling, seed, pin=None, reserve=None, cancel=None, turn_end=None, copy_from=None):
        self.calls += 1
        self.started.append((ids, turn_end))
        if self.hold:
            self.hold = False
            got = cancel.wait(20) if cancel is not None else False
            self.cancelled.append(got)
            return None, 0

        def stream():
            if self.trickle:  # a long reply, a token every 20 ms (until the worker stops reading)
                self.trickle = False

                try:
                    for i in range(1500):
                        time.sleep(0.02)
                        yield self.reply[i % len(self.reply)]
                finally:
                    self.stopped.append(time.perf_counter())
                return
            yield from self.reply
            yield self.eos

        return stream(), 0

    def keep_reply(self, ids):
        pass

    def save_tools(self):
        pass


def _fake_server(qwen4_path, engine, log=None):
    from breakaway.server import serve

    args = argparse.Namespace(
        model_dir=str(qwen4_path),
        mtp=None,
        host="127.0.0.1",
        port=0,
        max_len=8192,
        snapshots=8,
        verbose=False,
        think_budget=0,
        after_tool_think_budget=0,
        no_summary_thinking=False,
        default_effort=None,
        api_key=None,
        copy_drafts=False,
        log=log,
    )
    srv = serve(args, make_engine=lambda: engine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_a_compaction_shares_the_prompt_up_to_the_turn_end_the_engine_was_given(chat, qwen4_path):
    """turn_end is just past the last <|im_start|>. Claude Code compacts by sending the same conversation with
    its instruction beside the tool results: that prompt matches the last one exactly up to turn_end."""
    engine = _FakeEngine(chat.tokenizer.encode("Done.", add_special_tokens=False).ids, chat.special["<|im_end|>"])
    srv, url = _fake_server(qwen4_path, engine)
    asked = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Oslo"}}],
    }
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "18C, clear"}
    turns = [{"role": "user", "content": "Weather in Oslo?"}, asked]
    compact = {"type": "text", "text": "Your task is to create a detailed summary of the conversation so far."}
    try:
        for last in ([result], [result, compact]):
            body = {
                "model": "qwen4",
                "max_tokens": 16,
                "tools": [WEATHER],
                "messages": [*turns, {"role": "user", "content": last}],
            }
            _post(url + "/v1/messages", body).read()
    finally:
        srv.shutdown()
    (a, end), (b, _) = engine.started
    im_start = chat.special["<|im_start|>"]
    assert a[end - 1] == im_start and im_start not in a[end:], (len(a), end)
    assert b[:end] == a[:end] and b[end] != a[end]


def test_the_server_sends_an_unreadable_call_back_until_the_model_is_stuck_on_it(chat, qwen4_path, tmp_path):
    """The reply ends in a refused call (stop_reason tool_use) and the log keeps the call's start. After two such
    replies in a row the turn ends with the text."""
    call = "<function=get_weather><parameter=city>Paris</function>"
    reply = [chat.special["<tool_call>"], *chat.tokenizer.encode(call, add_special_tokens=False).ids]
    reply.append(chat.special["</tool_call>"])
    srv, url = _fake_server(qwen4_path, _FakeEngine(reply, chat.special["<|im_end|>"]), log=str(tmp_path / "log"))
    ask = {"role": "user", "content": "Weather in Paris?"}
    body = {**SHORT, "max_tokens": 64, "tools": [WEATHER], "messages": [ask]}
    try:
        first = json.loads(_post(url + "/v1/messages", body).read())
        assert first["stop_reason"] == "tool_use" and first["content"][-1]["name"] == "unreadable_tool_call"
        refused = {"role": "assistant", "content": first["content"]}
        result = {"type": "tool_result", "tool_use_id": first["content"][-1]["id"], "content": "No such tool available"}
        turns = [ask, *[refused, {"role": "user", "content": [result]}] * 2]
        last = json.loads(_post(url + "/v1/messages", {**body, "messages": turns}).read())
        assert last["stop_reason"] == "end_turn" and [b["type"] for b in last["content"]] == ["text"]
    finally:
        srv.shutdown()
    rows = _logged(tmp_path / "log", 2)
    assert [r.get("unreadable") for r in rows if r.get("path") == "/v1/messages"] == [call, call]


def test_a_call_whose_value_holds_control_characters_is_served_whole(chat, qwen4_path):
    """XML allows neither character, so a server that parses the call as XML refuses it."""
    city = "\x03San\x08 Jo\x03se\x08"
    call = f"\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n"
    reply = [chat.special["<tool_call>"], *chat.tokenizer.encode(call, add_special_tokens=False).ids]
    reply.append(chat.special["</tool_call>"])
    srv, url = _fake_server(qwen4_path, _FakeEngine(reply, chat.special["<|im_end|>"]))
    body = {**SHORT, "max_tokens": 64, "tools": [WEATHER]}
    try:
        whole = json.loads(_post(url + "/v1/messages", body).read())
        events = _events(_post(url + "/v1/messages", {**body, "stream": True}))
    finally:
        srv.shutdown()
    [use] = whole["content"]
    assert use["name"] == "get_weather" and use["input"] == {"city": city}
    assert whole["stop_reason"] == "tool_use"
    [start] = [e["content_block"] for e in events if e["type"] == "content_block_start"]
    assert start["type"] == "tool_use" and start["name"] == "get_weather"
    pieces = [e["delta"]["partial_json"] for e in events if e["type"] == "content_block_delta"]
    assert json.loads("".join(pieces)) == {"city": city}
    assert events[-2]["delta"]["stop_reason"] == "tool_use"


def test_a_streamed_request_waiting_behind_another_gets_pings(chat, qwen4_path, monkeypatch):
    import http.client

    from breakaway.server import Handler

    monkeypatch.setattr(Handler, "PING_EVERY", 0.3)
    engine = _FakeEngine(
        chat.tokenizer.encode("Hello.", add_special_tokens=False).ids, chat.special["<|im_end|>"], hold=True
    )
    srv, url = _fake_server(qwen4_path, engine)
    body = json.dumps({**SHORT, "stream": True})
    first = http.client.HTTPConnection(*srv.server_address, timeout=30)
    second = http.client.HTTPConnection(*srv.server_address, timeout=2)
    try:
        first.request("POST", "/v1/messages", body, {"content-type": "application/json"})
        holding = first.getresponse()  # kept: dropping it closes the connection, which cancels the request
        assert holding.status == 200  # its prefill holds the worker until it is cancelled
        start = time.monotonic()
        second.request("POST", "/v1/messages", body, {"content-type": "application/json"})
        waiting = second.getresponse()
        assert waiting.status == 200
        assert waiting.readline() == b"event: ping\n"
        assert time.monotonic() - start < 1
        lines = [waiting.readline() for _ in range(3)]
        assert lines[2] == b"event: ping\n"  # and again while it waits
    finally:
        first.close()
        second.close()
        srv.shutdown()


def _bare_server(api_key=None):
    """The HTTP layer alone, without a model: refused requests never get past it."""
    from breakaway.server import Server, ServerConfig

    srv = Server(("127.0.0.1", 0), ServerConfig(api_key=api_key))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _status(srv, headers, body=b"{}"):
    """The status of a POST to a path with no route: 404 means the request got through."""
    import http.client

    conn = http.client.HTTPConnection(*srv.server_address, timeout=10)
    conn.request("POST", "/v1/none", body, {"content-type": "application/json", **headers})
    return conn.getresponse().status


def test_a_request_is_served_with_the_budget_of_its_kind(monkeypatch, tmp_path):
    """From serve()'s options to the job the engine gets, which is asked to hold room for the thinking."""
    from types import SimpleNamespace

    from breakaway import server

    special = {"<think>": 1, "</think>": 2, "<|im_start|>": 3}
    chat = SimpleNamespace(
        special=special, eos={0}, defaults={}, think_close=[2], encode=lambda messages, **options: [3, 1]
    )
    reserved = []

    class Engine:
        def start(self, ids, n, sampling, seed, pin, reserve, cancel, turn_end, copy_from):
            reserved.append(reserve)
            raise RuntimeError("no model here")

        def save_tools(self):
            pass

    monkeypatch.setattr(server, "ChatFormat", lambda path: chat)
    args = argparse.Namespace(
        model_dir="none",
        host="127.0.0.1",
        port=0,
        max_len=8192,
        verbose=False,
        think_budget=2048,
        after_tool_think_budget=512,
        no_summary_thinking=False,
        default_effort=None,
        api_key=None,
        copy_drafts=False,
        log=str(tmp_path / "log"),
    )
    srv = server.serve(args, make_engine=Engine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ask = {"role": "user", "content": "look at a.py"}
    call = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x = 1"}]}
    log = tmp_path / "log"
    try:
        for n, (messages, own) in enumerate((([ask], {}), ([ask, call, result], {}), ([ask], {"budget_tokens": 1024}))):
            thinking = {"type": "enabled", **own}
            body = json.dumps({"model": "m", "max_tokens": 4096, "messages": messages, "thinking": thinking}).encode()
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/messages"
            request = urllib.request.Request(url, body, {"content-type": "application/json"})
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(request, timeout=10)
            logged = _logged(log, n + 1)  # in request order
    finally:
        server.stop(srv)
    assert [r - 2048 for r in reserved] == [2048, 512, 1024]
    assert [r["after_tool"] for r in logged] == [False, True, False]


def test_line_numbers_come_out_of_tool_results_only():
    from breakaway.api import without_line_numbers

    def tool(text):
        return {"role": "tool", "tool_call_id": "t", "content": text}

    read = "9\timport os\n10\t\n11\t\tpass\n12\t3\tx"
    edit = "Updated.\n1\ta = 1\n2\tb = 2\n...\n40\tc = 3\n41\t"
    apart = "1\tone\n5\tfive\nplain\n6\tsix"
    chat = [{"role": "user", "content": read}, {"role": "assistant", "content": read}]
    chat += [tool(t) for t in (read, edit, apart, "")]
    got = without_line_numbers(chat)
    assert got[:2] == chat[:2] and got[4:] == chat[4:]
    assert [m["content"] for m in got[2:4]] == [
        "import os\n\n\tpass\n3\tx",
        "Updated.\na = 1\nb = 2\n...\nc = 3\n",
    ]
    assert chat[2] == tool(read)


@pytest.mark.parametrize("on", [False, True])
def test_copies_read_the_prompt_without_line_numbers(on):
    """The model's own prompt keeps them; without any, the prompt is not encoded again. The second encoding is given
    the ids of the first."""
    from types import SimpleNamespace

    from breakaway.server import Server, ServerConfig

    seen, tables = [], []

    def put(job):
        seen.append((bytes(job.ids), job.copy_from and bytes(job.copy_from)))
        job.events.put(("error", RuntimeError("no model here")))

    def encode(chat, runs, **options):
        tables.append(runs)
        return list(chat[-1]["content"].encode())

    chat = SimpleNamespace(special={}, defaults={}, encode=encode)
    srv = Server(("127.0.0.1", 0), ServerConfig(copy_drafts=on), chat, SimpleNamespace(put=put))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    call = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]}
    try:
        for text in ("1\tx = 1\n2\ty = 2", "x = 1"):
            result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": text}]}
            messages = [{"role": "user", "content": "look at a.py"}, call, result]
            with pytest.raises(urllib.error.HTTPError):
                _post(f"http://127.0.0.1:{srv.server_address[1]}/v1/messages", {"max_tokens": 8, "messages": messages})
    finally:
        srv.shutdown()
        srv.server_close()
    assert seen == [(b"1\tx = 1\n2\ty = 2", b"x = 1\ny = 2" if on else None), (b"x = 1", None)]
    assert (tables[0] is tables[1]) == on and tables[-1] is not tables[0]


def test_encoding_a_changed_conversation_tokenizes_only_the_changed_texts(chat, monkeypatch):
    from types import SimpleNamespace

    from breakaway.api import without_line_numbers

    def read(i, text):
        call = {"id": f"t{i}", "type": "function", "function": {"name": "Read", "arguments": {"path": f"{i}.py"}}}
        return [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"t{i}", "content": text},
        ]

    messages = [{"role": "user", "content": "1\tone\n2\ttwo"}, *read(0, "1\tx = 1\n2\ty = 2"), *read(1, "z = 3")]
    plain, runs = without_line_numbers(messages), {}
    assert chat.encode(messages, runs=runs) == chat.encode(messages)
    want, literal, texts = chat.encode(plain), chat._literal, []

    def encode(text, **kwargs):
        texts.append(text)
        return literal.encode(text, **kwargs)

    monkeypatch.setattr(chat, "_literal", SimpleNamespace(encode=encode))
    assert chat.encode(plain, runs=runs) == want
    assert texts == ["tool\nx = 1\ny = 2\n"]


@pytest.mark.parametrize("copy_from", [None, [7, 8]])
def test_a_reply_reread_after_its_thinking_copies_from_the_same_text(copy_from):
    from breakaway.server import Job, _run_job

    started = []

    class Engine:
        head, last, mx = None, {}, mx

        def start(self, ids, *args, copy_from, **kw):
            started.append((ids, copy_from))
            return (t for t in ([5, 6] if len(started) == 1 else [0])), 0

        def resume(self, *args):
            return None

        def keep_reply(self, ids):
            pass

    job = Job([3, 1], 8, None, 0, think_budget=1, think_end=2, think_close=(2,), copy_from=copy_from)
    _run_job(Engine(), job, {0})
    assert started == [([3, 1], copy_from), ([3, 1, 5, 2], copy_from and [7, 8, 5, 2])]


def test_the_after_tool_budget_is_off_unless_asked_for(monkeypatch):
    from breakaway import server

    parsed = []
    monkeypatch.setattr(server, "serve", lambda args: parsed.append(args) or sys.exit())
    for given in ([], ["--think-budget", "0"]):
        with pytest.raises(SystemExit):
            server.main(["models/none", "--port", "0", *given])
    assert [a.after_tool_think_budget for a in parsed] == [0, 0] and parsed[1].think_budget == 0
    assert server.ServerConfig().after_tool_think_budget == 0


SUMMARY_ASK = "CRITICAL: Respond with TEXT ONLY.\n\nPut what was done so far in a <summary> block."


def test_only_a_request_that_ends_with_the_summary_instructions_asks_for_a_summary():
    from breakaway.server import asks_for_summary

    result = {"type": "tool_result", "tool_use_id": "t", "content": SUMMARY_ASK}
    text = lambda s: {"type": "text", "text": s}
    user = lambda content: {"role": "user", "content": content}
    reply = {"role": "assistant", "content": "ok"}
    for content in (SUMMARY_ASK, [text(SUMMARY_ASK)], [result, text(SUMMARY_ASK)]):
        assert asks_for_summary([user("hi"), reply, user(content)])
    for content in (
        "summarize the conversation",
        "Why does it say " + SUMMARY_ASK,
        "CRITICAL: Respond with TEXT ONLY.",
        [result],
        [text(SUMMARY_ASK), text("now add a test")],
        [text(SUMMARY_ASK), result],
        [],
    ):
        assert not asks_for_summary([reply, user(content)])
    assert not asks_for_summary([user(SUMMARY_ASK), reply, user("go on")])
    assert not asks_for_summary([user("hi"), {"role": "system", "content": SUMMARY_ASK}])


@pytest.mark.parametrize("on", [False, True])
def test_a_summary_request_starts_after_closed_thinking_when_asked_to(chat, on):
    """The prompt and the text to copy from only gain "</think>" at their ends; every other request is unchanged."""
    from types import SimpleNamespace

    from breakaway.server import Server, ServerConfig

    jobs = []

    def put(job):
        jobs.append(job)
        job.events.put(("error", RuntimeError("no model here")))

    config = ServerConfig(copy_drafts=True, think_budget=64, no_summary_thinking=on)
    srv = Server(("127.0.0.1", 0), config, chat, SimpleNamespace(put=put))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    call = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]}
    result = {"type": "tool_result", "tool_use_id": "t", "content": "1\tx = 1\n2\ty = 2"}
    requests = [
        (ask, thinking)
        for thinking in ({"type": "adaptive"}, {"type": "disabled"})
        for ask in (SUMMARY_ASK, "now add a test")
    ]
    try:
        for ask, thinking in requests:
            messages = [{"role": "user", "content": "look at a.py"}, call]
            messages.append({"role": "user", "content": [result, {"type": "text", "text": ask}]})
            body = {"max_tokens": 8, "messages": messages, "thinking": thinking, "output_config": {"effort": "low"}}
            with pytest.raises(urllib.error.HTTPError):
                _post(f"http://127.0.0.1:{srv.server_address[1]}/v1/messages", body)
            plain, options = to_chat(body)
            want = chat.encode(plain, **options)
            closed = on and ask == SUMMARY_ASK and thinking["type"] == "adaptive"
            job, end = jobs[-1], [chat.special["</think>"]] if closed else []
            assert job.ids == want + end
            assert job.copy_from[-10:] == job.ids[-10:] and job.copy_from != job.ids
            assert job.ids[job.turn_end - 1] == chat.special["<|im_start|>"]
            assert job.think_budget == (64 if thinking["type"] == "adaptive" and not closed else None)
    finally:
        srv.shutdown()
        srv.server_close()


def test_thinking_in_summaries_is_left_on_unless_asked_for(monkeypatch):
    from breakaway import server

    parsed = []
    monkeypatch.setattr(server, "serve", lambda args: parsed.append(args) or sys.exit())
    for given in ([], ["--no-summary-thinking"]):
        with pytest.raises(SystemExit):
            server.main(["models/none", "--port", "0", *given])
    assert [a.no_summary_thinking for a in parsed] == [False, True]
    assert not server.ServerConfig().no_summary_thinking


@pytest.mark.parametrize("flag", ["--think-budget", "--after-tool-think-budget"])
def test_a_negative_thinking_budget_is_refused(flag, capsys):
    from breakaway.server import main

    with pytest.raises(SystemExit) as e:
        main(["models/none", f"{flag}=-1"])
    assert e.value.code == 2 and "expected 0 or more" in capsys.readouterr().err


def test_a_web_page_reaching_the_server_by_another_name_is_refused():
    srv = _bare_server()
    port = srv.server_address[1]
    try:
        assert _status(srv, {"host": "attacker.example"}) == 403
        assert _status(srv, {"host": f"127.0.0.1:{port}", "origin": "https://attacker.example"}) == 403
        assert _status(srv, {"host": f"127.0.0.1:{port}", "origin": "null"}) == 403
        for host in (f"127.0.0.1:{port}", "localhost", f"[::1]:{port}"):
            assert _status(srv, {"host": host}) == 404
        assert _status(srv, {"host": "localhost", "origin": "http://localhost:3000"}) == 404
    finally:
        srv.shutdown()


def test_only_json_bodies_within_the_size_limit_are_read():
    from breakaway.server import MAX_BODY

    srv = _bare_server()
    try:
        assert _status(srv, {"content-type": "text/plain"}) == 415
        assert _status(srv, {"content-length": str(MAX_BODY + 1)}, body=b"") == 413
        assert _status(srv, {"content-length": "-5"}, body=b"") == 400
        assert _status(srv, {"content-type": "application/json; charset=utf-8"}) == 404
    finally:
        srv.shutdown()


def test_with_an_api_key_every_request_must_carry_it():
    srv = _bare_server(api_key="k3y")
    try:
        assert _status(srv, {}) == 401
        assert _status(srv, {"x-api-key": "wrong"}) == 401
        assert _status(srv, {"x-api-key": "k3y"}) == 404
        assert _status(srv, {"authorization": "Bearer k3y"}) == 404
        assert _status(srv, {"x-api-key": "k3y", "host": "mac.lan:8080"}) == 404  # any name, once the key is right
    finally:
        srv.shutdown()


def test_listening_beyond_this_machine_needs_an_api_key(monkeypatch):
    from breakaway.server import main

    monkeypatch.delenv("BREAKAWAY_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        main(["models/none", "--host", "0.0.0.0"])
    assert e.value.code == 2


def test_serving_on_a_used_port_says_so_before_loading_the_model(monkeypatch):
    import socket

    from breakaway import server

    monkeypatch.setattr(server, "load_engine", lambda args: pytest.fail("loaded the model"))
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        port = held.getsockname()[1]
        with pytest.raises(SystemExit) as e:
            server.main(["models/none", "--port", str(port)])
    assert e.value.code == f"port {port} is already in use: is breakaway already running? Pass --port to use another"


def test_the_server_listens_on_an_ipv6_loopback():
    from breakaway.server import Server, ServerConfig, port_free

    assert port_free("::1", 0)
    srv = Server(("::1", 0), ServerConfig())
    srv.server_close()


def test_ctrl_c_while_serve_loads_exits_quietly(monkeypatch):
    from breakaway import server

    def interrupt(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(server, "serve", interrupt)
    try:
        server.main(["models/none", "--port", "0"])
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C ended in a traceback")
    except SystemExit as e:
        assert e.code == 130


SHORT = {
    "model": "qwen4",
    "max_tokens": 16,
    "thinking": {"type": "disabled"},
    "messages": [{"role": "user", "content": "hi"}],
}


def test_a_failure_in_the_request_numbers_does_not_stop_the_worker(chat, qwen4_path):
    engine = _FakeEngine(
        chat.tokenizer.encode("Hello.", add_special_tokens=False).ids, chat.special["<|im_end|>"], bad_last=1
    )
    srv, url = _fake_server(qwen4_path, engine)
    try:
        for _ in range(2):  # the first request's numbers fail; it still answers, and so does the next
            reply = json.loads(_post(url + "/v1/messages", SHORT).read())
            assert reply["content"] == [{"type": "text", "text": "Hello."}] and reply["stop_reason"] == "end_turn"
        assert srv.worker.is_alive() and engine.calls == 2
    finally:
        srv.shutdown()


def test_a_dead_worker_gets_an_error_not_a_hang(chat, qwen4_path):
    engine = _FakeEngine([], chat.special["<|im_end|>"])
    srv, url = _fake_server(qwen4_path, engine)
    try:
        srv.worker = threading.Thread(target=lambda: None)  # a worker thread that is not running
        srv.worker.start()
        srv.worker.join()
        srv.jobs = __import__("queue").Queue()  # nobody takes jobs from it
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(url + "/v1/messages", SHORT)
        assert e.value.code == 500 and "worker stopped" in e.value.read().decode()
    finally:
        srv.shutdown()


def test_a_client_gone_during_prefill_cancels_it_and_the_next_request_runs(chat, qwen4_path):
    import socket

    engine = _FakeEngine(
        chat.tokenizer.encode("Hello.", add_special_tokens=False).ids, chat.special["<|im_end|>"], hold=True
    )
    srv, url = _fake_server(qwen4_path, engine)
    try:
        body = json.dumps(SHORT).encode()  # not streamed: nothing is written to the client until the reply is done
        s = socket.create_connection(srv.server_address)
        s.sendall(
            b"POST /v1/messages HTTP/1.1\r\nhost: 127.0.0.1\r\ncontent-type: application/json\r\n"
            b"content-length: %d\r\n\r\n%s" % (len(body), body)
        )
        time.sleep(0.5)  # the job is in its (held) prefill
        s.close()
        t0 = time.perf_counter()
        reply = json.loads(_post(url + "/v1/messages", SHORT).read())
        assert engine.cancelled == [True]  # the prefill saw the cancel, from the disconnect alone
        assert reply["content"] == [{"type": "text", "text": "Hello."}]
        assert time.perf_counter() - t0 < 5  # the disconnect is noticed within the handler's 1 s wait step
    finally:
        srv.shutdown()


def test_a_client_gone_while_tokens_flow_stops_the_reply(chat, qwen4_path):
    """A non-streamed request whose client leaves while tokens keep arriving is cancelled within the check interval."""
    import socket

    engine = _FakeEngine(
        chat.tokenizer.encode("Hello.", add_special_tokens=False).ids, chat.special["<|im_end|>"], trickle=True
    )
    srv, url = _fake_server(qwen4_path, engine)
    try:
        body = json.dumps(dict(SHORT, max_tokens=4000)).encode()
        s = socket.create_connection(srv.server_address)
        s.sendall(
            b"POST /v1/messages HTTP/1.1\r\nhost: 127.0.0.1\r\ncontent-type: application/json\r\n"
            b"content-length: %d\r\n\r\n%s" % (len(body), body)
        )
        time.sleep(1.0)  # tokens flowing
        s.close()
        t0 = time.perf_counter()
        reply = json.loads(_post(url + "/v1/messages", SHORT).read())
        assert engine.stopped and engine.stopped[0] - t0 < 2.0, (engine.stopped, t0)
        assert reply["content"] == [{"type": "text", "text": "Hello."}]
    finally:
        srv.shutdown()


def test_a_cancelled_prefill_feeds_no_more_chunks(qwen4, head, chat, monkeypatch):
    from breakaway import speculative as sp
    from breakaway.prefix_cache import PrefixCache

    engine = PrefixCache(qwen4, head, 8192, chunk=256)
    ids = chat.encode([{"role": "user", "content": "word " * 900}])
    cancel, feed, fed = threading.Event(), sp.feed, []

    def feed_then_cancel(*a, **k):
        fed.append(1)
        cancel.set()
        return feed(*a, **k)

    monkeypatch.setattr(sp, "feed", feed_then_cancel)
    stream, hit = engine.start(ids, 8, None, 0, cancel=cancel)
    assert stream is None and hit == 0
    assert len(fed) == 1 and [len(e.ids) for e in engine.entries] == [256]
    stream, hit = engine.start(ids, 8, None, 0)  # the engine is still usable
    assert hit == 256 and next(stream) is not None
    stream.close()


def test_a_request_cancelled_while_queued_leaves_the_engine_as_it_was(qwen4, head, chat):
    """A job whose client left while it was queued changes nothing in the warm conversation's slot."""
    from breakaway.prefix_cache import PrefixCache

    engine = PrefixCache(qwen4, head, 4096, chunk=256, slots=1)
    warm = chat.encode([{"role": "user", "content": "word " * 900}])
    stream, _ = engine.start(warm, 4, None, 0)
    list(stream)
    state = lambda: (
        engine.clock,
        [s.used for s in engine.slots],
        [e.ids for e in engine.entries],
        [len(s.entries) for s in engine.slots],
        engine.cache.position,
    )
    before = state()
    other = chat.encode([{"role": "user", "content": "other " * 3000}])  # would need the room the warm one holds
    cancel = threading.Event()
    cancel.set()
    assert engine.start(other, 8, None, 0, cancel=cancel) == (None, 0)
    assert state() == before


def test_a_bug_after_the_stream_opened_ends_it_with_an_error_event(chat, qwen4_path, monkeypatch):
    engine = _FakeEngine(
        chat.tokenizer.encode("Hello there.", add_special_tokens=False).ids, chat.special["<|im_end|>"]
    )
    srv, url = _fake_server(qwen4_path, engine)

    def broken(self, ended):
        raise RuntimeError("assembler bug")

    monkeypatch.setattr(Assembler, "finish", broken)
    try:
        events = _events(_post(url + "/v1/messages", {**SHORT, "stream": True}))
        assert [e["type"] for e in events[:2]] == ["ping", "message_start"] and events[-1]["type"] == "error"
        assert "assembler bug" in events[-1]["error"]["message"]
    finally:
        srv.shutdown()


def test_a_stream_the_model_cannot_finish_ends_in_an_error_that_is_logged(chat, qwen4_path, tmp_path):
    """A cache that can't grow mid-reply: the client gets an error event, --log says so, the next request works."""

    hello = chat.tokenizer.encode("Hello there.", add_special_tokens=False).ids
    engine = _FakeEngine(hello, chat.special["<|im_end|>"])

    def short_of_memory():
        yield hello[0]
        raise MemoryError("cache cannot grow")

    whole, engine.start = engine.start, lambda *a, **k: (short_of_memory(), 0)
    srv, url = _fake_server(qwen4_path, engine)
    log = tmp_path / "log"
    srv.log = open(log, "a")
    try:
        events = _events(_post(url + "/v1/messages", {**SHORT, "stream": True}))
        assert any(e["type"] == "content_block_delta" for e in events)
        assert events[-1] == {"type": "error", "error": {"type": "api_error", "message": "cache cannot grow"}}
        engine.start = whole
        assert json.loads(_post(url + "/v1/messages", SHORT).read())["content"][0]["text"] == "Hello there."
        errors = [r.get("error") for r in _logged(log, 2)]
        assert sorted(errors, key=str) == ["MemoryError: cache cannot grow", None]
    finally:
        srv.shutdown()
        srv.log.close()


def test_the_logged_peak_starts_after_loading():
    """Loading sets a memory high-water mark that serving never reaches again, so the peak --log
    reports is counted from the end of loading."""
    from breakaway.server import worker

    class Loaded:
        pass

    def load():
        x = mx.zeros((64, 1024, 1024))  # 256 MB, freed before serving starts
        mx.eval(x)
        del x
        e = Loaded()
        e.mx = mx
        return e

    ready = {"event": threading.Event()}
    threading.Thread(target=worker, args=(load, queue.Queue(), ready, set()), daemon=True).start()
    assert ready["event"].wait(30) and "error" not in ready
    assert mx.get_peak_memory() < mx.get_active_memory() + 200e6


@pytest.mark.parametrize("ram_gb, resident", [(32, False), (48, False), (64, True), (96, True), (128, True)])
def test_auto_keeps_the_tables_in_gpu_memory_only_when_everything_fits(ram_gb, resident):
    """--tables auto picks GPU memory from 64 GB up, for this model at the default cache sizes."""
    from breakaway.prefix_cache import fits

    working_set = int(ram_gb * (1 << 30) * 0.75)  # macOS recommends about 75 to 78% of RAM for the GPU
    model, cache = 34_500_000_000 + 544_000_000, 114_688 * (23_680 + 2_368) + 64_536_584 * 2 * 11
    assert fits(working_set, model, cache) is resident


@pytest.mark.parametrize("with_head", [False, True])
def test_a_snapshot_at_turn_end_serves_a_prompt_that_starts_another_message_there(with_head):
    """Given turn_end, the last snapshot is taken there instead of at P - 1, so a prompt that keeps the conversation
    and starts another message where this one starts the reply (a compaction) reads only its new tokens. Replies
    don't change."""
    from breakaway.models.qwen4 import Options, build, mtp
    from breakaway.models.qwen4.config import Qwen4Config
    from breakaway.prefix_cache import PrefixCache

    from .test_ngram import _TINY_DEFAULTS

    model = build(Qwen4Config(**_TINY_DEFAULTS), Options(use_kernels=False))
    head = mtp.Qwen4MTP(model) if with_head else None
    ids = [5 + i % 50 for i in range(203)]
    end = len(ids) - 3
    later = ids[:end] + [60 + i % 30 for i in range(40)]

    def reply(engine, prompt, **kw):
        stream, hit = engine.start(prompt, 4, None, 0, **kw)
        out = list(stream)
        stream.close()
        return out, hit

    fresh = lambda: PrefixCache(model, head, max_len=1024, snapshots=2, chunk=16, slots=1)
    warm = fresh()
    assert reply(warm, ids, turn_end=end)[0] == reply(fresh(), ids)[0]
    out, hit = reply(warm, later)
    assert hit == end
    assert out == reply(fresh(), later)[0]
    follow_up = ids[:-1] + [70 + i % 20 for i in range(30)]  # the reply and the next message, after the same start
    warm = fresh()
    reply(warm, ids, turn_end=end)
    out, hit = reply(warm, follow_up)
    assert hit == end
    assert out == reply(fresh(), follow_up)[0]


@pytest.mark.parametrize("with_head", [False, True])
def test_a_prompt_that_goes_on_from_the_reply_starts_at_its_end(with_head):
    """The tokens are those of a stream resumed from where the reply was closed. A prompt with one other token in the
    reply starts from turn_end."""
    from mlx.utils import tree_map

    from breakaway.models.qwen4 import mtp
    from breakaway.prefix_cache import PrefixCache

    from .test_speculative import _random_like, _random_tiny

    model, head = _random_tiny(), None
    if with_head:
        head = mtp.Qwen4MTP(model)
        head.update(tree_map(_random_like, head.parameters()))
    ids = [5 + i % 50 for i in range(203)]
    end = len(ids) - 3
    more = [60 + i % 30 for i in range(40)]

    def replied():
        engine = PrefixCache(model, head, max_len=1024, snapshots=2, slots=1)
        stream, _ = engine.start(ids, 20, None, 0, turn_end=end)
        out = [next(stream) for _ in range(6)]
        stream.close()
        return engine, out

    engine, out = replied()
    want = list(engine.resume(len(ids + out + more), [out[-1], *more], 8, None, 0))
    engine, out = replied()
    engine.keep_reply(ids + out)
    stream, hit = engine.start(ids + out + more, 8, None, 0)
    assert hit == len(ids + out) - with_head  # with the head, the last token was not fed yet
    assert list(stream) == want

    engine, out = replied()
    engine.keep_reply(ids + out)
    out[2] = (out[2] + 1) % 50
    assert engine.start(ids + out + more, 8, None, 0)[1] == end


@pytest.mark.parametrize(
    "copy_drafts, parking, held_cap",
    [
        (False, False, 0),
        (True, False, 0),
        (False, True, 0),
        (False, False, 16),  # one slot longer than the cap: the cap never cuts back the slot in use
    ],
)
def test_the_cache_estimate_covers_the_head_and_every_state_a_slot_keeps(
    monkeypatch, tmp_path, copy_drafts, parking, held_cap
):
    """load_engine's estimate against the arrays real slots hold: full length, all snapshots and the pinned one, and
    the snapshot of each parked conversation."""
    from types import SimpleNamespace

    import breakaway.load
    import breakaway.models
    from breakaway import park, prefix_cache
    from breakaway.copy_drafts import COPIED
    from breakaway.models.qwen4 import Options, build, mtp
    from breakaway.models.qwen4.config import Qwen4Config

    from .test_ngram import _TINY_DEFAULTS

    model = build(Qwen4Config(**_TINY_DEFAULTS), Options(use_kernels=False))
    head = mtp.Qwen4MTP(model)
    package = SimpleNamespace(
        build=lambda config, options=None: model,
        Config=SimpleNamespace(from_file=lambda p: None),
        Options=lambda **kw: None,
    )
    estimates = []
    monkeypatch.setattr(breakaway.models, "package_for", lambda path: package)
    monkeypatch.setattr(breakaway.load, "load", lambda path, **kw: model)
    monkeypatch.setattr(mtp, "load_mtp", lambda *a, **kw: head)
    monkeypatch.setattr(prefix_cache, "fits", lambda working_set, used, cache: estimates.append(cache) or True)
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: 0)
    monkeypatch.setattr(mx, "device_info", lambda *a: {"max_recommended_working_set_size": 1 << 40})
    monkeypatch.setattr(prefix_cache, "on", lambda name: name == "park" and parking)
    monkeypatch.setattr(park, "FOLDER", tmp_path)
    monkeypatch.setattr(park, "FLOOR", 16)
    rows, slots, snapshots = model.grow_by, 1 if parking or held_cap else 2, 3
    args = SimpleNamespace(
        cache_limit_gb=0.5,
        model_dir=str(tmp_path),
        tables="file",
        slot_lens=None,
        max_len=rows,
        slots=slots,
        held_cap=held_cap,
        snapshots=snapshots,
        mtp="head",
        draft_lm_head_bits=0,
        kv_bits=0,
        depth=2,
        copy_drafts=copy_drafts,
        route_after=0,
        log_divergence=False,
        expert_slots=0,
    )
    engine = prefix_cache.load_engine(args)
    assert engine.copy_drafts is copy_drafts
    engine.chunk = 16
    # A conversation in each slot, with more chunk ends than snapshots to keep; or enough in one to park KEEP.
    for first in range(1, park.KEEP + 3 if parking else 3):
        ids = [first] + [5 + i % 50 for i in range(100)]
        stream, _ = engine.start(ids, 4, None, 0, pin=20)
        assert len(list(stream)) == 4
    held = 0
    for slot in engine.slots:
        assert slot.cache.capacity == slot.head_cache.capacity == rows
        assert len(slot.entries) == snapshots + 1 and slot.pin == 20
        kept = [a for e in (slot.empty, *slot.entries) for state in (e.main, e.head) for a in state.arrays]
        held += slot.cache.nbytes + slot.head_cache.nbytes + sum({id(a): a.nbytes for a in kept}.values())
    if parking:
        assert len(engine.park.parked) == park.KEEP
        held += sum(a.nbytes for p in engine.park.parked for s in p.snapshots.values() for a in s.arrays)
    if copy_drafts:  # the steps a copy records: a buffer a slot, and one for the running round
        held += (slots + 1) * COPIED * sum(getattr(o, k).nbytes for o, k in engine.cache._recorded)
    assert estimates == [held]


@pytest.mark.parametrize(
    "working_set, in_use, wired",
    [
        (32 << 30, 30 << 30, True),
        (32 << 30, 10 << 30, False),
        (32 << 30, 26 << 30, False),  # the engine's first cache rows are in `cache` already
        (0, 30 << 30, False),  # no working set reported, as on the CPU
    ],
)
def test_the_model_is_wired_only_when_short_of_memory(monkeypatch, tmp_path, working_set, in_use, wired):
    """Unwired on a 36 GB Mac, macOS compresses the model's buffers and each step unpacks them."""
    from types import SimpleNamespace

    import breakaway.load
    import breakaway.models
    from breakaway import prefix_cache

    calls, active = [], [in_use]

    def engine(*a, **kw):
        active[0] += 3 << 30
        return SimpleNamespace()

    package = SimpleNamespace(
        build=lambda config, options=None: SimpleNamespace(new_states=lambda n: []),
        Config=SimpleNamespace(from_file=lambda p: None),
        Options=lambda **kw: None,
    )
    monkeypatch.setattr(breakaway.models, "package_for", lambda path: package)
    monkeypatch.setattr(breakaway.load, "load", lambda path, **kw: None)
    monkeypatch.setattr(prefix_cache, "PrefixCache", engine)
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: 0)
    monkeypatch.setattr(mx, "device_info", lambda *a: {"max_recommended_working_set_size": working_set})
    monkeypatch.setattr(mx, "get_active_memory", lambda: active[0])
    monkeypatch.setattr(mx, "set_wired_limit", calls.append)
    args = SimpleNamespace(
        cache_limit_gb=0.5,
        model_dir=str(tmp_path),
        tables="file",
        slot_lens=None,
        max_len=8,
        slots=1,
        held_cap=0,
        snapshots=0,
        mtp=None,
        kv_bits=0,
        depth=2,
        copy_drafts=False,
        route_after=0,
        log_divergence=False,
        expert_slots=0,
    )
    (tmp_path / "config.json").touch()
    prefix_cache.load_engine(args)
    assert calls == ([working_set] if wired else [])


@pytest.mark.parametrize("switched", [[], ["mlx-delta"], ["dense-a8"], ["mlx-delta", "dense-a8"]])
def test_the_saved_tools_are_kept_apart_by_the_switches_that_change_them(monkeypatch, tmp_path, switched):
    """A server does not load tools saved with another arithmetic; switches with bit-identical results share them."""
    from types import SimpleNamespace

    import breakaway.models
    from breakaway import prefix_cache, saved_tools

    class Keyed(Exception):
        pass

    def keyed(path, key):
        raise Keyed(key)

    package = SimpleNamespace(
        build=lambda config, options=None: None,
        Config=SimpleNamespace(from_file=lambda p: None),
        Options=lambda **kw: None,
    )
    monkeypatch.setattr(breakaway.models, "package_for", lambda path: package)
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: 0)
    monkeypatch.setattr(saved_tools, "SavedTools", keyed)
    args = SimpleNamespace(
        cache_limit_gb=0.5,
        model_dir=str(tmp_path),
        slot_lens=None,
        max_len=8,
        slots=2,
        held_cap=0,
        snapshots=0,
        mtp=None,
        kv_bits=0,
        copy_drafts=False,
        expert_slots=0,
    )
    (tmp_path / "config.json").touch()

    def key(*names):
        monkeypatch.setattr(prefix_cache, "on", lambda name: name in ("tools-on-disk", *names))
        with pytest.raises(Keyed) as raised:
            prefix_cache.load_engine(args)
        return raised.value.args[0]

    assert key(*switched) == key() + switched
    assert key(*switched, "whole-chunk-scores", "join-reads") == key(*switched)


def test_round_times_count_every_round_with_an_accepted_guess_as_accepted():
    """At depth 2 a round can accept 2 guesses: it is an accepted round too."""
    from breakaway.server import _round_times

    log = [(t, k, False) for t, k in [(0.0, 2), (0.030, 0), (0.050, 1), (0.060, 2), (0.090, 0)]]
    assert _round_times(log) == {"round_after_ok_ms": 30.0, "round_after_miss_ms": 20.0}


def test_the_log_counts_the_copies_tried_offered_and_accepted():
    from types import SimpleNamespace

    from breakaway.server import _job_info, _stats_of
    from breakaway.speculative import Stats

    keys = ("copy_rounds", "copy_offered", "copy_accepted")
    for counts in ((2, 14, 6), (0, 0, 0)):
        stats = Stats(rounds=5, accepted=9, **dict(zip(keys, counts)))
        engine = SimpleNamespace(head=object(), last={}, mx=mx, stats=stats)
        info = _job_info(engine, {}, [_stats_of(engine)] * 2)
        assert tuple(info[key] for key in keys) == tuple(2 * c for c in counts)


def test_round_times_keep_copy_rounds_apart():
    from breakaway.server import _round_times

    log = [(0.0, 2, False), (0.030, 7, True), (0.070, 0, True), (0.095, 1, False), (0.120, 0, False), (0.140, 0, False)]
    assert _round_times(log) == {
        "round_after_ok_ms": 25.0,
        "round_after_miss_ms": 20.0,
        "round_after_copy_ms": 25.0,
        "copy_round_ms": 35.0,
    }
