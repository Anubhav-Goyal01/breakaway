"""An HTTP server for one model, speaking the Anthropic Messages API (POST /v1/messages, count_tokens).

Requests run one at a time on a worker thread that owns the model, since MLX evaluates an array only
on the thread whose stream built it. A prefix cache keeps snapshots of earlier prompts in two slots,
so a follow-up request feeds only what is new. usage: python -m breakaway.server MODEL_DIR [--mtp]"""

import argparse
import errno
import itertools
import json
import os
import queue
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
from urllib.parse import urlsplit

from breakaway import __version__
from breakaway.api import EFFORTS, UNREADABLE, Assembler, RequestError, to_chat, without_line_numbers
from breakaway.chat import ChatFormat
from breakaway.cli import home_relative, prepared_bits
from breakaway.prefix_cache import DEPTH, load_engine
from breakaway.switches import on

MAX_BODY = 32 * 1024 * 1024  # the Messages API's own request size limit
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


# ---- the worker ---------------------------------------------------------------------------


@dataclass
class Job:
    ids: list
    n: int
    sampling: object  # speculative.Sampling, or None for greedy
    seed: int
    # After think_budget tokens with no think_end, think_close is fed and the reply goes on:
    # Qwen's documented way to cap thinking. None: no budget.
    think_budget: int | None = None
    think_end: int | None = None
    think_close: tuple = ()
    pin: int | None = None  # PrefixCache.start's pin: where the first turn ends
    turn_end: int | None = None  # PrefixCache.start's turn_end: just past the last message's <|im_start|>
    copy_from: list | None = None  # PrefixCache.start's copy_from
    events: queue.Queue = field(default_factory=queue.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)


def worker(make_engine, jobs: queue.Queue, ready: dict, eos: set) -> None:
    """Run jobs one at a time on this thread, which builds the engine; a None job stops it."""
    try:
        engine = make_engine()
    except Exception as e:  # noqa: BLE001 - reported to the main thread
        ready["error"] = e
        ready["event"].set()
        return
    mx = getattr(engine, "mx", None)
    if mx is not None:
        # Loading sets a high-water mark serving never reaches: --log's peak starts here.
        print(
            f"breakaway: loaded, peak {mx.get_peak_memory() / 1e9:.2f} GB, in use {mx.get_active_memory() / 1e9:.2f} GB",
            flush=True,
        )
        mx.reset_peak_memory()
    ready["event"].set()
    while True:
        job = jobs.get()
        if job is None:
            return
        try:
            _run_job(engine, job, eos)
            if on("tools-on-disk"):
                engine.save_tools()
        except Exception as e:  # noqa: BLE001 - _run_job has already ended the job (its finally); keep the worker alive
            print(f"breakaway: worker error after a job ended: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def _run_job(engine, job, eos: set) -> None:
    """One job: its events, then ("info", ...) when there are numbers, and always ("end", None) last."""
    stream, out, think, logs = None, [], {}, []
    try:
        try:
            # Hold room for the thinking budget and some answer, not the client's max_tokens.
            reserve = job.think_budget + 2048 if job.think_budget else None
            stream, hit = engine.start(
                job.ids,
                job.n,
                job.sampling,
                job.seed,
                pin=job.pin,
                reserve=reserve,
                cancel=job.cancel,
                turn_end=job.turn_end,
                copy_from=job.copy_from,
            )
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
                # Over budget: feed the closing text into the cache and answer from there.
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
                stream = engine.resume(
                    len(job.ids) + len(out),
                    [out[-len(job.think_close) - 1], *job.think_close],
                    left,
                    job.sampling,
                    job.seed + 1,
                )
                if stream is None:  # the live cache can't be trusted: reread from the last snapshot
                    stream, hit2 = engine.start(
                        job.ids + out,
                        left,
                        job.sampling,
                        job.seed + 1,
                        reserve=2048,
                        cancel=job.cancel,
                        copy_from=job.copy_from and job.copy_from + out,
                    )
                    think["think_resume_hit"] = hit2
                think["think_resume_s"] = round(time.perf_counter() - t0, 3)
            if stream is not None:
                stream.close()
                engine.keep_reply(job.ids + out)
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
    info.update(
        active_gb=round(mx.get_active_memory() / 1e9, 2),
        peak_gb=round(mx.get_peak_memory() / 1e9, 2),
        cache_gb=round(mx.get_cache_memory() / 1e9, 2),
    )
    if engine.head is not None:
        info.update(
            rounds=sum(x["rounds"] for x in logs),
            accepted=sum(x["accepted"] for x in logs),
            copy_rounds=sum(x["copy_rounds"] for x in logs),
            copy_offered=sum(x["copy_offered"] for x in logs),
            copy_accepted=sum(x["copy_accepted"] for x in logs),
            **_round_times(sum((x["round_log"] for x in logs), [])),
        )
    return info


def _stats_of(engine) -> dict:
    """The speculation counters of the stream just closed."""
    st = getattr(engine, "stats", None) if engine.head is not None else None
    if st is None:
        return {}
    return dict(
        rounds=st.rounds,
        accepted=st.accepted,
        copy_rounds=st.copy_rounds,
        copy_offered=st.copy_offered,
        copy_accepted=st.copy_accepted,
        round_log=list(st.round_log or []),
    )


def _round_times(log) -> dict:
    """Median time (ms) of a copy round, and of the draft head's rounds after a copy, an accepted and a rejected one."""
    times = {"round_after_ok_ms": [], "round_after_miss_ms": [], "round_after_copy_ms": [], "copy_round_ms": []}
    for (t0, accepted, after_copy), (t1, _, copy) in zip(log or [], (log or [])[1:]):
        if copy:
            key = "copy_round_ms"
        elif after_copy:
            key = "round_after_copy_ms"
        else:
            key = "round_after_ok_ms" if accepted else "round_after_miss_ms"
        times[key].append(t1 - t0)
    return {key: round(statistics.median(ts) * 1e3, 2) for key, ts in times.items() if ts}


# ---- HTTP ---------------------------------------------------------------------------------


def _sse(name: str, data: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"breakaway/{__version__}"

    def version_string(self):
        """The Server header; its comment tells `breakaway claude` and `doctor` which model this is."""
        bits = self.server.config.bits
        return f"{self.server_version} ({bits}-bit)" if bits else self.server_version

    def log_message(self, fmt, *args):
        if self.server.config.verbose:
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
        self._json(
            status, {"type": "error", "error": {"type": kind, "message": message}, "request_id": self.request_id}
        )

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

    def _refusal(self) -> RequestError | None:
        """Why this client may not use the server, or None."""
        key = self.server.config.api_key
        if key:
            given = self.headers.get("x-api-key") or self.headers.get("authorization", "").removeprefix("Bearer ")
            if not secrets.compare_digest(given.strip().encode(), key.encode()):
                return RequestError("invalid API key", 401, "authentication_error")
            return None
        # Without a key only local clients are served. A web page that reaches 127.0.0.1 through
        # DNS rebinding sends its own site's name as Host, and a browser sends the page's Origin.
        origin = self.headers.get("origin")
        if urlsplit("//" + self.headers.get("host", "")).hostname not in LOOPBACK or (
            origin is not None and urlsplit(origin).hostname not in LOOPBACK
        ):
            return RequestError("only local clients may use this server without an API key", 403, "permission_error")
        return None

    def do_GET(self):
        self.request_id = "req_" + secrets.token_hex(12)
        refusal = self._refusal() or RequestError(f"no route for GET {self.path.split('?')[0]}", 404, "not_found_error")
        self._record(method="GET", status=refusal.status)
        self._error(refusal.status, refusal.kind, str(refusal))

    def do_POST(self):
        self.request_id, self.wrote_headers, self.sse = "req_" + secrets.token_hex(12), False, False
        self.t0, self.stats = time.perf_counter(), {}
        path = self.path.split("?")[0].rstrip("/")
        status = 200
        try:
            if refusal := self._refusal():
                raise refusal
            if self.headers.get_content_type() != "application/json":
                raise RequestError("content-type must be application/json", 415)
            try:
                length = int(self.headers.get("content-length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                raise RequestError("invalid content-length")
            if length > MAX_BODY:
                raise RequestError(f"request body over {MAX_BODY} bytes", 413, "request_too_large")
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except json.JSONDecodeError as e:
                raise RequestError(f"invalid JSON: {e}") from None
            if not isinstance(body, dict):
                raise RequestError("expected a JSON object")
            if path == "/v1/messages/count_tokens":
                chat, options = to_chat(body, self.server.config.default_effort)
                self._json(200, {"input_tokens": len(self._encode(chat, options))})
            elif path == "/v1/messages":
                self._messages(body)
            else:
                raise RequestError(f"no route for POST {path}", 404, "not_found_error")
        except RequestError as e:
            status = e.status
            self.stats["error"] = str(e)[:200]
            self.close_connection = True  # the body may be unread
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
                    self.wfile.write(
                        _sse(
                            "error",
                            {"type": "error", "error": {"type": "api_error", "message": f"{type(e).__name__}: {e}"}},
                        )
                    )
                    self.wfile.flush()
                except OSError:
                    pass
        finally:
            self._record(method="POST", status=status, seconds=round(time.perf_counter() - self.t0, 3), **self.stats)

    def _encode(self, chat, options, runs: dict | None = None) -> list:
        import jinja2

        try:
            return self.server.chat.encode(chat, runs=runs, **options)
        except jinja2.TemplateError as e:  # the template's raise_exception: a request it cannot render
            raise RequestError(f"chat template: {e}") from None

    def _think_budget(self, requested, after_tool: bool = False):
        """Thinking tokens before the server closes the thinking: the request's budget or the server's
        (--after-tool-think-budget when the request answers tool calls and that is set, else --think-budget)."""
        config = self.server.config
        cap = (after_tool and config.after_tool_think_budget) or config.think_budget or None
        given = [b for b in (requested, cap) if b]
        return min(given) if given else None

    def _messages(self, body: dict) -> None:
        from breakaway.speculative import Sampling

        chat_format = self.server.chat
        chat, options = to_chat(body, self.server.config.default_effort)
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
        after_tool = answers_tool_calls(body["messages"])
        runs = {}
        ids = self._encode(chat, options, runs)
        thinking, close = ids[-1] == chat_format.special.get("<think>"), []
        if thinking and self.server.config.no_summary_thinking and asks_for_summary(body["messages"]):
            # The template's own switch would also change the prompt's first line, and nothing cached would match.
            thinking, close = False, [chat_format.special["</think>"]]
            ids += close
        self.stats.update(
            model=body.get("model"),
            prompt=len(ids),
            max_tokens=max_tokens,
            stream=bool(body.get("stream")),
            tools=len(options.get("tools") or []),
            thinking=False if close else options.get("enable_thinking"),
        )
        room = self.server.config.max_len - len(ids) - 2  # a speculative round may feed two tokens past the last
        if room < 1:
            # The Anthropic API's wording: Claude Code recognizes it and compacts.
            raise RequestError(f"prompt is too long: {len(ids) + 2} tokens > {self.server.config.max_len} maximum")
        n = min(max_tokens, room)
        budget = self._think_budget(budget, after_tool)
        sampling = Sampling(temperature, top_k, top_p) if temperature > 0 else None
        job = Job(ids, n, sampling, secrets.randbits(31))
        # The first turn, the effort line and any tools, ends where the second starts; the system text comes next.
        im_start = chat_format.special.get("<|im_start|>")
        starts = [i for i, t in enumerate(ids[:65536]) if t == im_start][:2]
        job.pin = starts[1] if len(starts) == 2 else None
        job.turn_end = next(
            (i + 1 for i in range(len(ids) - 1, max(len(ids) - 17, -1), -1) if ids[i] == im_start), None
        )
        if thinking and budget:
            job.think_budget, job.think_end, job.think_close = (
                budget,
                chat_format.special["</think>"],
                chat_format.think_close,
            )
        if self.server.config.copy_drafts:
            plain = without_line_numbers(chat)
            job.copy_from = self._encode(plain, options, runs) + close if plain != chat else None
        self.stats.update(think_budget=job.think_budget, after_tool=after_tool)
        self.server.jobs.put(job)
        asm = Assembler(
            chat_format, thinking, stops, options.get("tools"), retry=not stuck_on_unreadable(body["messages"])
        )
        message = {
            "id": "msg_" + secrets.token_hex(12),
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": body.get("model", self.server.config.model_name),
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": len(ids), "cache_read_input_tokens": 0, "output_tokens": 0},
        }
        stream = bool(body.get("stream"))
        send, release = self._stream_start() if stream else ((lambda name, data: None), (lambda: None))
        try:
            stop_reason, out, started, first = None, 0, False, None
            # A streamed request may wait behind others: Claude Code gives up on a stream silent for 5 minutes.
            idle = self.PING_EVERY if stream else None
            if stream:
                send("ping", {"type": "ping"})
            while True:
                if job.events.empty():
                    release()  # nothing more is ready: the client gets what is held in one write
                kind, value = self._next_event(job, None if started else idle)
                if kind == "idle":
                    send("ping", {"type": "ping"})
                elif kind == "start":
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
                        stop_reason = "end_turn"
                        job.cancel.set()
                        continue
                    for ev in asm.token(value):
                        send(*ev)
                    if asm.stop_sequence:
                        stop_reason = "stop_sequence"
                        job.cancel.set()
                elif kind == "error":
                    if not stream:
                        raise RequestError(f"{type(value).__name__}: {value}", 500, "api_error")
                    self.stats["error"] = f"{type(value).__name__}: {value}"[:200]
                    send("error", {"type": "error", "error": {"type": "api_error", "message": str(value)}})
                    return
                elif kind == "info":
                    w = value.pop("diverge_window", None)
                    if w:
                        value["diverge_window"] = {
                            "at": w["at"],
                            "new": chat_format.decode(w["new"]),
                            "held": chat_format.decode(w["held"]),
                        }
                    self.stats.update(value)
                else:  # end
                    break
            ended = stop_reason is not None
            stop_reason = stop_reason or ("max_tokens" if n == max_tokens else "model_context_window_exceeded")
            for ev in asm.finish(ended):
                send(*ev)
            if stop_reason == "end_turn" and asm.tool_uses:
                stop_reason = "tool_use"
            message.update(content=asm.content, stop_reason=stop_reason, stop_sequence=asm.stop_sequence)
            message["usage"]["output_tokens"] = out
            self.stats.update(
                out=out,
                stop=stop_reason,
                tool_uses=asm.tool_uses,
                bad_calls=asm.bad_calls,
                missing_required=asm.missing_required,
            )
            if asm.unreadable:
                self.stats["unreadable"] = asm.unreadable
            if out > 1 and first is not None:
                self.stats["tok_s"] = round((out - 1) / max(time.perf_counter() - first, 1e-9), 1)
            if stream:
                send(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": asm.stop_sequence},
                        "usage": {"output_tokens": out},
                    },
                )
                send("message_stop", {"type": "message_stop"})
                release()
            else:
                self._json(200, message)
        finally:
            job.cancel.set()  # done, failed or the client went away: stop generating
            try:
                release()
            except OSError:
                pass

    CHECK_EVERY = 0.5  # s between the worker / client checks, whether or not events are flowing
    PING_EVERY = 10.0  # s between pings while a streamed request waits for its turn

    def _next_event(self, job, idle: float | None = None):
        """The job's next event, checking every CHECK_EVERY seconds that the worker lives and the client is there;
        ("idle", None) when idle seconds pass without one."""
        until = None if idle is None else time.perf_counter() + idle
        while True:
            if until is not None and time.perf_counter() >= until:
                return ("idle", None)
            wait = getattr(self, "_checked", 0.0) + self.CHECK_EVERY - time.perf_counter()
            if wait > 0:
                try:
                    return job.events.get(timeout=wait)
                except queue.Empty:
                    pass
            self._checked = time.perf_counter()
            worker = self.server.worker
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
        """send(name, data) and release() for an SSE response: events are held until release writes them at once."""
        opened, held = False, []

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
            held.append(_sse(name, data))

        def release():
            if held:
                self.wfile.write(b"".join(held))
                self.wfile.flush()
                held.clear()

        return send, release


def answers_tool_calls(messages: list[dict]) -> bool:
    """Whether the user has sent only tool results since the last reply: the agent going on with a task, not a new ask."""
    since = itertools.takewhile(lambda m: m["role"] != "assistant", reversed(messages))
    sent = [m["content"] for m in since if m["role"] == "user"]
    alone = (isinstance(c, list) and c and all(b["type"] == "tool_result" for b in c) for c in sent)
    return bool(sent) and all(alone)


def asks_for_summary(messages: list[dict]) -> bool:
    """Whether this is Claude Code compacting: the last text sent opens with its instructions for a summary."""
    last = messages[-1]
    content = last["content"]
    if isinstance(content, list):
        content = content[-1].get("text") if content else None
    return (
        last["role"] == "user"
        and isinstance(content, str)
        and content.startswith("CRITICAL: Respond with TEXT ONLY")
        and "<summary>" in content
    )


def stuck_on_unreadable(messages: list[dict]) -> bool:
    """Whether the last two replies each made a call that couldn't be read and each got its tool result: the turn then
    ends as text, so a model stuck on one call doesn't use up the client's steps. A user message with no tool result
    starts over."""
    rounds, answered = 0, False
    for m in reversed(messages):
        blocks = m["content"] if isinstance(m["content"], list) else []
        if m["role"] == "user":
            answered = any(b.get("type") == "tool_result" for b in blocks)
            if not answered:
                return False
        elif m["role"] == "assistant":
            calls = [str(b.get("name")) for b in blocks if b.get("type") == "tool_use"]
            if not answered or not any(name.startswith(UNREADABLE) for name in calls):
                return False
            rounds, answered = rounds + 1, False
            if rounds == 2:
                return True
    return False


@dataclass(frozen=True)
class ServerConfig:
    model_name: str = "breakaway"
    max_len: int = 65536
    verbose: bool = False
    think_budget: int = 0  # 0: no budget
    after_tool_think_budget: int = 0  # 0: think_budget
    no_summary_thinking: bool = False
    default_effort: str | None = None
    api_key: str | None = None
    copy_drafts: bool = False
    bits: int | None = None  # the model's, when setup prepared it


class Server(ThreadingHTTPServer):
    """The HTTP server and what its handlers share: the settings, the chat format, the job queue and the worker."""

    def __init__(self, address, config: ServerConfig, chat=None, jobs=None, worker=None, log=None):
        self.address_family = family(*address)
        super().__init__(address, Handler)
        self.config, self.chat, self.jobs, self.worker = config, chat, jobs, worker
        self.log, self.log_lock = log, threading.Lock()


def serve(args, make_engine=None) -> Server:
    """The server with its worker started; call serve_forever() on it."""
    chat = ChatFormat(Path(args.model_dir))
    jobs: queue.Queue = queue.Queue()
    ready = {"event": threading.Event()}
    make_engine = make_engine or (lambda: load_engine(args))
    thread = threading.Thread(target=worker, args=(make_engine, jobs, ready, chat.eos), daemon=True, name="mlx-worker")
    thread.start()
    ready["event"].wait()
    if "error" in ready:
        raise ready["error"]
    config = ServerConfig(
        model_name=Path(args.model_dir).name,
        max_len=args.max_len,
        verbose=args.verbose,
        think_budget=args.think_budget,
        after_tool_think_budget=args.after_tool_think_budget,
        no_summary_thinking=args.no_summary_thinking,
        default_effort=args.default_effort,
        api_key=args.api_key,
        copy_drafts=args.copy_drafts and args.mtp is not None and not args.expert_slots,
        bits=prepared_bits(Path(args.model_dir)),
    )
    return Server((args.host, args.port), config, chat, jobs, thread, open(args.log, "a") if args.log else None)


def stop(server, timeout: float = 60.0) -> None:
    """Stop a server from serve(): no new requests, then the worker after its current job."""
    server.shutdown()
    server.server_close()
    server.jobs.put(None)
    server.worker.join(timeout)


def family(host: str, port: int) -> socket.AddressFamily:
    """IPv4 or IPv6, whichever the host names."""
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0][0]


def port_free(host: str, port: int) -> bool:
    """Whether the server could listen there, checked before the model loads."""
    with socket.socket(family(host, port)) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as the server's own bind
        try:
            s.bind((host, port))
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                return False
            raise
    return True


def token_count(text: str) -> int:
    if (n := int(text)) < 0:
        raise argparse.ArgumentTypeError(f"expected 0 or more, not {n}")
    return n


def main(argv=None, from_cli: bool = False):
    """from_cli: run by `breakaway serve`, which passes the model folder and the draft head itself."""
    p = argparse.ArgumentParser(prog="breakaway serve" if from_cli else None, description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=f"breakaway {__version__}")
    p.add_argument("model_dir", help=argparse.SUPPRESS if from_cli else None)
    p.add_argument(
        "--mtp",
        help=argparse.SUPPRESS
        if from_cli
        else "the model's draft head (Qwen4: mtp.* tensors), for speculative decoding",
    )
    p.add_argument(
        "--draft-lm-head-bits",
        type=int,
        default=4,
        help="the draft head scores its guesses with the main lm_head requantized to these bits when the "
        "main one has more, and mostly only its 65,536 likeliest tokens, for about 75 MB (0: the whole main "
        "lm_head); emitted tokens always use the whole main lm_head",
    )
    p.add_argument(
        "--draft-lm-head-rows",
        choices=["all", "short"],
        default="all",
        help="short: requantize only the rows of those 65,536 tokens and score every other guess with the main "
        "lm_head, which saves about 290 MB (breakaway serve sets it on small Macs)",
    )
    # Attention keys and values at 8 bits, for measuring the compact cache; not a supported setting yet.
    p.add_argument("--kv-bits", type=int, choices=(0, 8), default=0, help=argparse.SUPPRESS)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument(
        "--api-key",
        default=os.environ.get("BREAKAWAY_API_KEY"),
        help="require this key in x-api-key or Authorization: Bearer (default: $BREAKAWAY_API_KEY); "
        "needed to listen on an address other than localhost",
    )
    p.add_argument("--port", type=int, default=8080)
    p.add_argument(
        "--max-len",
        type=int,
        default=65536,
        help="context length, in tokens (breakaway serve sets it for this Mac's memory)",
    )
    # 8 snapshots per slot keep two slots under MLX's memory limit on a 48 GB Mac.
    p.add_argument(
        "--snapshots",
        type=int,
        default=8,
        help="prompt snapshots kept per cache slot, beside one pinned where the tool definitions end",
    )
    p.add_argument("--cache-limit-gb", type=float, default=0.5, help="freed GPU buffers MLX may keep for reuse")
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--depth",
        type=int,
        choices=[1, 2, 3],
        default=DEPTH,
        help=f"guesses the head chains a round (default: {DEPTH})",
    )
    p.add_argument("--copy-drafts", action=argparse.BooleanOptionalAction, default=True, help=argparse.SUPPRESS)
    p.add_argument(
        "--log-divergence",
        action="store_true",
        help="with --log: also record the prompt's tokens around where it leaves the longest cached prompt "
        "(prompt content: for debugging the prefix cache)",
    )
    p.add_argument(
        "--default-effort",
        choices=list(EFFORTS),
        default=None,
        help="reasoning effort for requests that name none (the chat template's own default is high)",
    )
    p.add_argument(
        "--think-budget",
        type=token_count,
        default=6144,
        help="thinking tokens after which the server closes the thinking itself and the model answers "
        "(a request's thinking.budget_tokens can lower it; 0: no budget)",
    )
    p.add_argument(
        "--after-tool-think-budget",
        type=token_count,
        default=0,
        help="the thinking budget for requests with only tool results since the last reply "
        "(0: --think-budget for those too)",
    )
    p.add_argument(
        "--no-summary-thinking",
        action="store_true",
        help="answer Claude Code's requests for a summary of the conversation (compaction) without thinking first",
    )
    p.add_argument(
        "--route-after",
        type=int,
        default=8192,
        help="send a request to the least recently used slot when the best one would lose more cached tokens than this",
    )
    p.add_argument("--slots", type=int, default=2, help="cache slots (each holds one conversation's prefix cache)")
    p.add_argument(
        "--slot-lens",
        type=lambda v: [int(x) for x in v.split(",")],
        default=None,
        help="slots of these lengths instead (e.g. 98304,24576: a long one for the conversation, a short one "
        "for side requests and subagents); --max-len becomes the longest",
    )
    # 112K rows keep two full slots under MLX's memory limit on a 48 GB Mac.
    p.add_argument(
        "--held-cap",
        type=int,
        default=114688,
        help="cache rows allocated across all slots; past it the least recently used slot is cut back "
        "to a snapshot that fits (0: no cap)",
    )
    p.add_argument(
        "--tables",
        choices=["auto", "file", "resident"],
        default="auto",
        help="the n-gram tables: read from the file, or kept in GPU memory (faster, about 11.5 GB more); "
        "auto keeps them in GPU memory only when everything fits",
    )
    p.add_argument(
        "--expert-slots",
        type=int,
        default=0,
        help="routed experts each layer keeps in memory, the rest read from the model file as tokens use them "
        "(0: all in memory; breakaway serve sets it on 16 GB Macs)",
    )
    p.add_argument("--log", help="append one JSON line of numbers per request (sizes, cache hit, times, acceptance)")
    args = p.parse_args(argv)
    if args.host not in LOOPBACK and not args.api_key:
        p.error(f"--host {args.host} would expose the server without a key: set --api-key or BREAKAWAY_API_KEY")
    if args.slot_lens:
        args.max_len = max(args.slot_lens)  # requests are checked against the longest slot
    if not port_free(args.host, args.port):
        sys.exit(f"port {args.port} is already in use: is breakaway already running? Pass --port to use another")
    t0 = time.perf_counter()
    try:
        server = serve(args)
    except KeyboardInterrupt:
        sys.exit(130)
    print(
        f"breakaway: serving {home_relative(args.model_dir)} on http://{args.host}:{args.port} (ready in {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
