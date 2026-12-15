"""Speculative decoding with a draft head: the head guesses the next token from the
main model's hidden state, the main model checks the guess and its own next token
in one two-token call, and keeps what matches.

Shared by every model whose draft head is a Runtime called as
head.forward(ids, cache, inputs=(hidden,)) on the main model's
forward(..., with_hidden=True) output (Qwen4: models/qwen4/mtp.py).

Greedy, one guess per round. Row p of the head's cache pairs the main model's
hidden state at p with the token at p + 1, and is written only once both are
final, so the head's cache never goes back. Per round:

1. head: rows still pending -> guess d for the position after the next token t
2. main: [t, d] in one call, keeping per-token state -> its picks a0, a1
3. a0 == d: both kept, emit d and a1; else keep only t (Runtime.keep), emit a0

The guess is fed to the main model as an array, so the two calls are queued
together; the host waits once per round, for (d, a0, a1). With the model's
exact_short_calls, the output equals plain greedy decoding token for token;
without it, the two-token call rounds differently and a near tie can go the other way.
"""

import statistics
import time
from dataclasses import dataclass, field

import mlx.core as mx

from breakaway.engine import PREFILL_CHUNK


@dataclass(frozen=True)
class Sampling:
    """How tokens are drawn: temperature, then the top_k most likely, then the
    smallest set of those holding top_p of the probability. Qwen4's checkpoint
    recommends temperature 1.0, top_k 20, top_p 0.95 (generation_config.json)."""

    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95


def candidates(logits: mx.array, s: Sampling) -> tuple[mx.array, mx.array]:
    """The distribution tokens are drawn from, as its candidates: token ids (..., n)
    and their probabilities (..., n), float32; tokens outside have probability 0.
    With top_k, n = 2 * top_k (a partition, not a sort of the vocabulary: 2x
    cheaper per row, measured). Every token tied with the k-th value is kept (the
    usual top-k mask, x < k-th value); the pool holds up to top_k more of them."""
    x = logits.astype(mx.float32) / s.temperature
    V = x.shape[-1]
    if not s.top_k or s.top_k >= V:
        return mx.broadcast_to(mx.arange(V), x.shape), _top_p(mx.softmax(x, axis=-1), s.top_p)
    pool = min(2 * s.top_k, V)
    idx = mx.argpartition(-x, pool - 1, axis=-1)[..., :pool]
    cand = mx.take_along_axis(x, idx, axis=-1)
    kth = mx.sort(cand, axis=-1)[..., -s.top_k][..., None]
    return idx, _top_p(mx.softmax(mx.where(cand < kth, -mx.inf, cand), axis=-1), s.top_p)


def probabilities(logits: mx.array, s: Sampling) -> mx.array:
    """The same distribution over the whole vocabulary (..., vocab)."""
    idx, p = candidates(logits, s)
    return mx.put_along_axis(mx.zeros(logits.shape, dtype=mx.float32), idx, p, axis=-1)


def draw_candidate(idx: mx.array, p: mx.array, key=None) -> mx.array:
    """One token per row of candidates (idx, p) (..., n)."""
    j = mx.random.categorical(mx.log(p), key=key)
    return mx.take_along_axis(idx, j[..., None], axis=-1)[..., 0]


def _top_p(p: mx.array, top_p: float) -> mx.array:
    """Keep the most likely entries of p holding top_p of the mass (always the first)."""
    if top_p >= 1.0:
        return p
    order = mx.argsort(-p, axis=-1)
    sorted_p = mx.take_along_axis(p, order, axis=-1)
    before = mx.cumsum(sorted_p, axis=-1) - sorted_p  # mass of the entries ahead of each
    keep = mx.put_along_axis(mx.zeros(p.shape, dtype=mx.bool_), order, before < top_p, axis=-1)
    p = mx.where(keep, p, 0)
    return p / p.sum(axis=-1, keepdims=True)


def draw(p: mx.array, key=None) -> mx.array:
    """One token per row of probabilities p (..., vocab)."""
    return mx.random.categorical(mx.log(p), key=key)


def accept_or_resample(p: mx.array, q: mx.array, d: mx.array, key=None):
    """One step of speculative sampling (Leviathan et al. 2023; Chen et al. 2023).
    The guess d was drawn from q; p is the main model's distribution at the same
    position. Keep d with probability min(1, p(d) / q(d)); otherwise draw from
    max(0, p - q), renormalized. The token that results is distributed exactly as
    p. p, q (..., vocab); d (...). Returns (accepted, replacement token)."""
    k1, k2 = mx.random.split(key) if key is not None else (None, None)
    pd = mx.take_along_axis(p, d[..., None], axis=-1)[..., 0]
    qd = mx.take_along_axis(q, d[..., None], axis=-1)[..., 0]
    accepted = mx.random.uniform(shape=pd.shape, key=k1) * qd < pd
    residual = mx.maximum(p - q, 0)
    total = residual.sum(axis=-1, keepdims=True)
    residual = mx.where(total > 0, residual / mx.maximum(total, 1e-30), p)  # p == q: nothing left to correct
    return accepted, draw(residual, k2)


def accept_or_resample_candidates(p_idx, p, q_idx, q, d, key=None):
    """accept_or_resample on candidates (token ids and probabilities, (..., n) and
    (..., m)), never touching the vocabulary: p(d) and q(d) by id match, and the
    residual max(0, p - q) lives on p's candidates (outside them p is 0). Builds
    an n x m comparison: for small candidate sets (top-k), not whole vocabularies."""
    k1, k2 = mx.random.split(key) if key is not None else (None, None)
    pd = mx.where(p_idx == d[..., None], p, 0).sum(axis=-1)
    qd = mx.where(q_idx == d[..., None], q, 0).sum(axis=-1)
    accepted = mx.random.uniform(shape=pd.shape, key=k1) * qd < pd
    q_at_p = mx.where(p_idx[..., :, None] == q_idx[..., None, :], q[..., None, :], 0).sum(axis=-1)
    residual = mx.maximum(p - q_at_p, 0)
    total = residual.sum(axis=-1, keepdims=True)
    residual = mx.where(total > 0, residual / mx.maximum(total, 1e-30), p)  # p == q: nothing left to correct
    return accepted, draw_candidate(p_idx, residual, k2)


@dataclass
class Stats:
    rounds: int = 0
    accepted: int = 0  # rounds whose guess matched
    tokens: list = field(default_factory=list)
    fell_back_at: int | None = None  # with_fallback: the round after which decoding first went plain
    switches: list = field(default_factory=list)  # switching: (round, tokens emitted) at each switch
    # The head's pending row (see feed) once the stream is closed: what feeding the
    # tokens after the last one yielded pairs with that token.
    pending: object = None
    # When a list: (time.perf_counter(), accepted) appended as each round's result
    # is read (round_gain reads it).
    round_log: list | None = None

    @property
    def acceptance(self) -> float:
        return self.accepted / self.rounds if self.rounds else 0.0


def _forward(model, tokens, cache, trace):
    """model.forward; with a trace (see greedy_stream), also the hidden states."""
    if trace is None:
        return model.forward(tokens, cache)
    logits, hidden = model.forward(tokens, cache, with_hidden=True)
    trace["hidden"].append(hidden)
    trace["logits"] = logits
    return logits


def greedy_stream(
    model, prompt: mx.array, cache=None, chunk: int = PREFILL_CHUNK, n: int | None = None, trace: dict | None = None
):
    """Plain greedy decoding, pipelined (the next step is queued before the host
    reads this one): yields the tokens after `prompt` (1, P), n of them or until
    closed. Ending at n, the cache holds the prompt and every token but the last;
    closed before that, it holds the last one too (its step was already queued).

    trace: a dict this fills for going on speculatively after a close (Engine):
    "tokens" yielded, "hidden" the main model's hidden state for each token fed
    (the prompt's, then every yielded one the cache holds), "logits" those of the
    last token fed."""
    cache = cache or model.make_cache()
    if trace is not None:
        trace.update(tokens=[], hidden=[], logits=None)
    last = None
    for s in range(0, prompt.shape[1], chunk):
        last = _forward(model, prompt[:, s : s + chunk], cache, trace)
        mx.eval(last)
    y = mx.argmax(last[:, -1], axis=-1)[:, None]
    emitted = 0
    while n is None or emitted < n:
        if n is not None and emitted + 1 == n:  # the last token: nothing to queue
            yield _traced(y.item(), trace)
            return
        nxt = mx.argmax(_forward(model, y, cache, trace)[:, -1], axis=-1)[:, None]
        mx.async_eval(nxt)
        yield _traced(y.item(), trace)
        emitted += 1
        y = nxt


def _traced(t: int, trace) -> int:
    if trace is not None:
        trace["tokens"].append(t)
    return t


def greedy(model, prompt: mx.array, n: int, cache=None, chunk: int = PREFILL_CHUNK) -> list[int]:
    """n tokens after `prompt` (1, P) by plain greedy decoding."""
    return list(greedy_stream(model, prompt, cache, chunk, n))


def sample_stream(
    model, prompt: mx.array, sampling: Sampling = Sampling(), cache=None, chunk: int = PREFILL_CHUNK, seed=0,
    n: int | None = None, trace: dict | None = None,
):
    """Plain sampling, pipelined: yields the tokens after `prompt` (1, P), n of them
    or until closed. The cache afterwards, and `trace`, as in greedy_stream."""
    cache = cache or model.make_cache()
    if trace is not None:
        trace.update(tokens=[], hidden=[], logits=None)
    key = mx.random.key(seed)
    for s in range(0, prompt.shape[1], chunk):
        last = _forward(model, prompt[:, s : s + chunk], cache, trace)
        mx.eval(last)
    key, k = mx.random.split(key)
    y = draw_candidate(*candidates(last[:, -1], sampling), k)[:, None]
    emitted = 0
    while n is None or emitted < n:
        if n is not None and emitted + 1 == n:
            yield _traced(y.item(), trace)
            return
        key, k = mx.random.split(key)
        nxt = draw_candidate(*candidates(_forward(model, y, cache, trace)[:, -1], sampling), k)[:, None]
        mx.async_eval(nxt)
        yield _traced(y.item(), trace)
        emitted += 1
        y = nxt


def sample(model, prompt: mx.array, n: int, sampling: Sampling = Sampling(), cache=None, chunk: int = PREFILL_CHUNK, seed=0):
    """n tokens after `prompt` (1, P) by plain sampling."""
    return list(sample_stream(model, prompt, sampling, cache, chunk, seed, n))


def _mark(cache):
    """What a rollback needs: the cache's arrays (references, not copies), position
    and pending kept steps."""
    return cache.arrays(), cache.position, cache.pending


def _back(cache, mark) -> None:
    arrays, cache.position, cache.pending = mark
    cache.set_arrays(arrays)


def feed(model, head, tokens: mx.array, cache, head_cache, pending=None, chunk: int = PREFILL_CHUNK):
    """Run tokens (1, S) through the main model and the head, in chunks. Row p of the
    head's cache pairs the main model's hidden state at p with the token at p + 1,
    so after this the head holds every row but the last, whose hidden state is
    returned: pass it back as `pending` to feed more. Returns (logits of the last
    token (1, 1, vocab), pending (1, 1, D))."""
    S = tokens.shape[1]
    for s in range(0, S, chunk):
        logits, hidden = model.forward(tokens[:, s : s + chunk], cache, with_hidden=True, last_logits=True)
        rows = min(s + chunk, S - 1) - s  # row p needs token p + 1
        ids, h = tokens[:, s + 1 : s + 1 + rows], hidden[:, :rows]
        if pending is not None:  # the row left over from the last call, paired with this call's first token
            ids, h = mx.concatenate([tokens[:, :1], ids], axis=1), mx.concatenate([pending, h], axis=1)
            pending = None
        if ids.shape[1] > 0:
            mx.eval(head.forward(ids, head_cache, inputs=(h,), last_logits=True))
        mx.eval(logits, hidden)
    return logits[:, -1:], hidden[:, -1:]


def _speculate(model, head, cache, head_cache, round_, next_keys, t, pending, stats, n):
    """The decoding loop shared by speculative_greedy_stream and
    speculative_sample_stream, after the first token t (already drawn, not yet
    yielded) and the head's pending row.

    Pipelined: while the GPU runs a round, the host builds the round that follows
    an acceptance (from its bonus token, still on the device); on a reject it rolls
    both caches back and builds the other round. The host waits once per round.
    When the generator is closed, or ends at n, the queued round is rolled back as
    on a reject, and the cache holds the prompt and every token yielded but the last
    (the last is fed by the next call)."""
    if n is not None and n < 1:
        return
    stats.pending = pending
    if n == 1:
        yield t.item()
        return

    def undo(mark, keep):
        if mark is not None:
            _back(cache, mark[0])
            _back(head_cache, mark[1])
        if keep:
            model.keep(cache, 1)

    defer = getattr(model, "deferring", None)
    if defer is not None:
        # A model that gathers rows on the host (Qwen4 host_gather) would wait for a
        # round's tokens while building it, so the round after an acceptance, built
        # before the guess is judged, ran its head and its gather even when the guess
        # was then rejected. Deferred, both are paid only for a round that is
        # dispatched (fill, below).
        build = round_

        def round_(*a):
            r, r.fill = defer(lambda: build(*a))
            return r

    mark = _mark(cache), _mark(head_cache)
    cur = round_(t, pending, t, next_keys())
    cur.fill()
    mx.async_eval(cur.wait)
    try:
        yield t.item()
    except GeneratorExit:
        undo(mark, keep=False)
        raise
    emitted = 1
    while n is None or emitted < n:
        mark = nxt = keys = None
        if n is None or emitted + 2 < n:
            mark = _mark(cache), _mark(head_cache)
            keys = next_keys()
            nxt = round_(cur.bonus, cur.hidden, mx.concatenate([cur.d, cur.bonus], axis=1), keys)
        mx.eval(cur.wait)  # the one wait per round
        ok, d_val, r_val, b_val = cur.read()
        if stats.round_log is not None:
            stats.round_log.append((time.perf_counter(), ok))
        stats.rounds += 1
        if ok:
            stats.accepted += 1
            stats.pending = cur.hidden[:, :1]
            try:
                yield d_val
            except GeneratorExit:
                undo(mark, keep=True)
                raise
            emitted += 1
            if n is not None and emitted == n:  # nxt was not built
                model.keep(cache, 1)
                return
            stats.pending = cur.hidden[:, 1:]
            try:
                yield b_val
            except GeneratorExit:
                undo(mark, keep=False)
                raise
            emitted += 1
            if nxt is None:
                return
            mark = None  # no rollback: drop the second reference to every cache array
            cur = nxt
        else:
            if nxt is None:
                keys = next_keys()
            undo(mark, keep=True)
            mark = None
            # Drop the discarded round before building its replacement: its graph
            # still takes the cache arrays as inputs, and an array with a second
            # reference is copied, not written in place (MLX donates only at
            # use_count 1), so each KV write after a reject copied the whole buffer:
            # +8.2 ms per such round at 32K, -11% tok/s on a story (reject-ab.log).
            nxt = None
            stats.pending = cur.hidden[:, :1]
            yield r_val
            emitted += 1
            if n is not None and emitted == n:
                return
            cur = round_(cur.rep, cur.hidden[:, :1], cur.rep, keys)
        cur.fill()
        mx.async_eval(cur.wait)


@dataclass
class _Round:
    wait: list  # what the host waits for
    d: mx.array  # the guess (1, 1)
    rep: mx.array  # the token after t if the guess is rejected (1, 1)
    bonus: mx.array  # the token after the guess if it is accepted (1, 1)
    hidden: mx.array  # the main model's hidden states for [t, guess] (1, 2, D)
    read: object  # () -> (accepted, guess, rep, bonus) as Python values, once waited for
    fill: object = lambda: None  # deferred host gathers (Qwen4.deferring), run before the round is dispatched


def speculative_greedy_stream(
    model, head, prompt: mx.array, cache=None, head_cache=None, chunk: int = PREFILL_CHUNK,
    stats: "Stats | None" = None, n: int | None = None, pending=None, fed=None,
):
    """Greedy speculative decoding: yields the tokens after `prompt` (1, P), n of
    them or until closed. `pending`: the head's pending row from an earlier feed
    when the caches already hold tokens (see feed). fed: (logits, pending) of a
    prompt already fed, as feed returns them, instead of a prompt (prompt None).
    Counts rounds in `stats`; once closed, stats.pending is the head's pending row."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    stats = stats if stats is not None else Stats()
    logits, pending = fed or feed(model, head, prompt, cache, head_cache, pending, chunk)
    t = mx.argmax(logits[:, -1], axis=-1)[:, None]

    def round_(t, pending_h, pending_ids, keys):
        """Guess one token, then check [t, guess] in one call: built, not evaluated."""
        d = mx.argmax(head.forward(pending_ids, head_cache, inputs=(pending_h,))[:, -1], axis=-1)[:, None]
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        picks = mx.argmax(logits, axis=-1)  # (1, 2): after t, after d

        def read():
            d_val, (a0, a1) = d.item(), picks[0].tolist()
            return a0 == d_val, d_val, a0, a1

        return _Round([d, picks], d, picks[:, :1], picks[:, 1:], hidden, read)

    yield from _speculate(model, head, cache, head_cache, round_, lambda: None, t, pending, stats, n)


def speculative_greedy(model, head, prompt: mx.array, n: int, cache=None, head_cache=None, chunk: int = PREFILL_CHUNK):
    """n tokens after `prompt` (1, P) by greedy speculative decoding. Returns
    (tokens, Stats)."""
    stats = Stats()
    stats.tokens = list(speculative_greedy_stream(model, head, prompt, cache, head_cache, chunk, stats, n))
    return stats.tokens, stats


def speculative_sample_stream(
    model, head, prompt: mx.array, sampling: Sampling = Sampling(), cache=None, head_cache=None,
    chunk: int = PREFILL_CHUNK, seed=0, stats: "Stats | None" = None, n: int | None = None, pending=None, fed=None,
):
    """Speculative sampling with one guess per round: yields the tokens after
    `prompt` (1, P), each distributed exactly as plain sampling's, n of them or
    until closed. The head proposes d ~ q; the main model's two-token call gives p
    after t and after d; accept_or_resample decides; on acceptance a bonus token is
    drawn from p after d. Each round draws its keys from one split of the seed's
    key, whichever way the round goes, so a seed gives the same tokens however the
    rounds are pipelined. `pending`, `fed` and `stats` as in speculative_greedy_stream."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    stats = stats if stats is not None else Stats()
    key = mx.random.key(seed)
    logits, pending = fed or feed(model, head, prompt, cache, head_cache, pending, chunk)
    key, k = mx.random.split(key)
    t = draw_candidate(*candidates(logits[:, -1], sampling), k)[:, None]
    dense = not (sampling.top_k and sampling.top_k < logits.shape[-1])

    def next_keys():
        nonlocal key
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        return k_draft, k_check, k_bonus

    def round_(t, pending_h, pending_ids, keys):
        """Draw a guess, check [t, guess] in one call, accept or resample, draw the
        bonus token: built, not evaluated."""
        k_draft, k_check, k_bonus = keys
        q_idx, q = candidates(head.forward(pending_ids, head_cache, inputs=(pending_h,))[:, -1], sampling)
        d = draw_candidate(q_idx, q, k_draft)[:, None]
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        p_idx, p = candidates(logits, sampling)  # (1, 2, n): after t, after d
        if dense:  # candidates span the vocabulary: matching ids pairwise would be vocab x vocab
            accepted, replacement = accept_or_resample(p[:, 0], q, d[:, 0], k_check)
        else:
            accepted, replacement = accept_or_resample_candidates(p_idx[:, 0], p[:, 0], q_idx, q, d[:, 0], k_check)
        bonus = draw_candidate(p_idx[:, 1], p[:, 1], k_bonus)

        def read():
            return accepted.item(), d.item(), replacement.item(), bonus.item()

        return _Round([accepted, d, replacement, bonus], d, replacement[:, None], bonus[:, None], hidden, read)

    yield from _speculate(model, head, cache, head_cache, round_, next_keys, t, pending, stats, n)


def speculative_sample(
    model, head, prompt: mx.array, n: int, sampling: Sampling = Sampling(), cache=None, head_cache=None,
    chunk: int = PREFILL_CHUNK, seed=0,
):
    """n tokens after `prompt` (1, P) by speculative sampling. Returns (tokens, Stats)."""
    stats = Stats()
    stats.tokens = list(speculative_sample_stream(model, head, prompt, sampling, cache, head_cache, chunk, seed, stats, n))
    return stats.tokens, stats


def with_fallback(spec, plain, losing, stats: "Stats | None" = None):
    """Yield from the speculative stream `spec` until losing() says it is slower than
    plain decoding would be (asked after every token), then close it and continue
    with plain(last_token, tokens_yielded) for the rest, one way (switching, both
    ways). Closing leaves the cache holding every token yielded but the last, so
    plain(last, k) feeds that one and goes on as if it had decoded from there
    (test_short_calls checks the continuation). `stats.fell_back_at` records the round.

    Whether speculation pays depends on the text (acceptance on a story prompt 0.55,
    on the eval text 0.89) and on the context (a round costs 1.81 plain steps at 36
    tokens, 1.63 at 2,116, sampling), so it is only known while decoding."""
    return switching(spec, losing, lambda last, k: (plain(last, k), None), stats=stats)


def switching(spec, losing, to_plain, to_spec=None, stats: "Stats | None" = None, limit: int = 8):
    """with_fallback both ways. `spec` runs while losing() (asked after every token)
    says no; then it is closed and to_plain(last, k) -> (stream, regained) goes on
    from its last token (k tokens yielded so far), while regained() says no; then
    to_spec(last, k) -> (stream, losing), and so on. Each check None: that stream
    runs to the end. After `limit` switches the current stream runs to the end.
    stats: fell_back_at, the round of the first switch to plain; switches, (round,
    tokens yielded) at each."""
    cur, check, speculating, emitted, switches = spec, losing, True, 0, 0
    try:
        while True:
            for t in cur:
                yield t
                emitted += 1
                if check is not None and check():
                    break
            else:
                return
            cur.close()
            switches += 1
            if stats is not None:
                if speculating and stats.fell_back_at is None:
                    stats.fell_back_at = stats.rounds
                stats.switches.append((stats.rounds, emitted))
            cur, check = (to_plain if speculating else to_spec)(t, emitted)
            speculating = not speculating
            if switches >= limit or (not speculating and to_spec is None):
                check = None
    finally:
        close = getattr(cur, "close", None)
        if close is not None:
            close()


def round_gain(log: list, r0: float) -> float:
    """Speculation's speed over plain decoding's, from rounds as Stats.round_log
    records them: (1 + a) / (r0 + (1 - a) * p). a: the share of rounds accepted
    (each gives two tokens, a rejected one gives one); r0: a round after an
    acceptance, in plain steps (calibrated: Engine.calibrate); p: the extra a round
    costs after a rejection (the host rebuilds it while the GPU waits), in plain
    steps, measured here. Both times are medians over the rounds and the plain step
    is read off them (median round after an acceptance / r0), so what slows the
    whole machine (the GPU clocking down while a client's tool ran, a stall, other
    work) slows both sides alike and leaves the verdict alone."""
    rounds = list(zip(log, log[1:]))
    a = sum(ok for _, (_, ok) in rounds) / len(rounds)
    after_ok = [t1 - t0 for (t0, prev), (t1, _) in rounds if prev]
    if not after_ok:  # nothing accepted to time a round by: at least r0 per token
        return 1 / r0
    after_miss = [t1 - t0 for (t0, prev), (t1, _) in rounds if not prev]
    A = statistics.median(after_ok)
    R = statistics.median(after_miss) if after_miss else A
    p = max(R - A, 0.0) / (A / r0)
    return (1 + a) / (r0 + (1 - a) * p)
