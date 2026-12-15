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

import time
from dataclasses import dataclass, field

import mlx.core as mx

from breakaway.engine import PREFILL_CHUNK

BLOCK = 128


@dataclass(frozen=True)
class Sampling:
    """How tokens are drawn: temperature, then the top_k most likely, then the
    smallest set of those holding top_p of the probability. Qwen4's checkpoint
    recommends temperature 1.0, top_k 20, top_p 0.95 (generation_config.json)."""

    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95


def candidates(logits: mx.array, s: Sampling) -> tuple[mx.array, mx.array]:
    """Token ids and float32 probabilities (..., n) a draw picks from, by value then lower id."""
    x = logits.astype(mx.float32) / s.temperature
    V = x.shape[-1]
    if not s.top_k or s.top_k >= V:
        return mx.broadcast_to(mx.arange(V), x.shape), _top_p(mx.softmax(x, axis=-1), s.top_p)
    n = min(2 * s.top_k, V)
    b = max(1, min(BLOCK, V // n))
    lead = x.shape[:-1]
    if V % b:
        x = mx.pad(x, [(0, 0)] * len(lead) + [(0, b - V % b)], constant_values=-mx.inf)
    blocks = x.reshape(*lead, -1, b)
    # MLX's argpartition sorts the whole row. A token at or above the k-th value lies in a block
    # whose largest entry is too, so the n best blocks hold every such token.
    best = mx.argpartition(-blocks.max(axis=-1), n - 1, axis=-1)[..., :n]
    near = mx.take_along_axis(blocks, best[..., None], axis=-2).reshape(*lead, n * b)
    j = mx.argpartition(-near, n - 1, axis=-1)[..., :n]
    idx = mx.take_along_axis(best, j // b, axis=-1) * b + j % b
    cand = mx.take_along_axis(near, j, axis=-1)
    a, c = cand[..., None, :], cand[..., :, None]
    rank = ((a > c) | ((a == c) & (idx[..., None, :] < idx[..., :, None]))).sum(axis=-1)
    idx = mx.put_along_axis(mx.zeros_like(idx), rank, idx, axis=-1)
    cand = mx.put_along_axis(mx.zeros_like(cand), rank, cand, axis=-1)
    kth = cand[..., s.top_k - 1 : s.top_k]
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
    accepted: int = 0  # guesses accepted (one a round at most at depth 1)
    tokens: list = field(default_factory=list)
    # The head's pending row (see feed) once the stream is closed: what feeding the
    # tokens after the last one yielded pairs with that token.
    pending: object = None
    # When a list: (time.perf_counter(), accepted) appended as each round's result is read.
    round_log: list | None = None

    @property
    def acceptance(self) -> float:
        return self.accepted / self.rounds if self.rounds else 0.0


def greedy_stream(
    model, prompt: mx.array, cache=None, chunk: int = PREFILL_CHUNK, n: int | None = None
):
    """Plain greedy decoding, pipelined (the next step is queued before the host
    reads this one): yields the tokens after `prompt` (1, P), n of them or until
    closed. Ending at n, the cache holds the prompt and every token but the last;
    closed before that, it holds the last one too (its step was already queued)."""
    cache = cache or model.make_cache()
    last = None
    for s in range(0, prompt.shape[1], chunk):
        last = model.forward(prompt[:, s : s + chunk], cache)
        mx.eval(last)
    y = mx.argmax(last[:, -1], axis=-1)[:, None]
    emitted = 0
    while n is None or emitted < n:
        if n is not None and emitted + 1 == n:  # the last token: nothing to queue
            yield y.item()
            return
        nxt = mx.argmax(model.forward(y, cache)[:, -1], axis=-1)[:, None]
        mx.async_eval(nxt)
        yield y.item()
        emitted += 1
        y = nxt


def greedy(model, prompt: mx.array, n: int, cache=None, chunk: int = PREFILL_CHUNK) -> list[int]:
    """n tokens after `prompt` (1, P) by plain greedy decoding."""
    return list(greedy_stream(model, prompt, cache, chunk, n))


def sample_stream(
    model, prompt: mx.array, sampling: Sampling = Sampling(), cache=None, chunk: int = PREFILL_CHUNK, seed=0,
    n: int | None = None,
):
    """Plain sampling, pipelined: yields the tokens after `prompt` (1, P), n of them
    or until closed. The cache afterwards as in greedy_stream."""
    cache = cache or model.make_cache()
    key = mx.random.key(seed)
    for s in range(0, prompt.shape[1], chunk):
        last = model.forward(prompt[:, s : s + chunk], cache)
        mx.eval(last)
    key, k = mx.random.split(key)
    y = draw_candidate(*candidates(last[:, -1], sampling), k)[:, None]
    emitted = 0
    while n is None or emitted < n:
        if n is not None and emitted + 1 == n:
            yield y.item()
            return
        key, k = mx.random.split(key)
        nxt = draw_candidate(*candidates(model.forward(y, cache)[:, -1], sampling), k)[:, None]
        mx.async_eval(nxt)
        yield y.item()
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


def _drop(cache, n: int) -> None:
    """Forget the last n rows of a cache that only has positional fields (the head's):
    later calls rewrite them."""
    if n:
        cache.position -= n
        cache.restores.append(cache.position)


@dataclass
class _DeepRound:
    wait: list
    d: mx.array  # the D chained guesses (1, D)
    nexts: mx.array  # (1, D + 1): the token that follows when k guesses are accepted, at k
    hidden: mx.array  # the main model's hidden states for [t, guesses] (1, D + 1, H)
    read: object  # () -> (k accepted guesses, the k + 1 tokens the round yields) as Python values
    fill: object = lambda: None
    depth: int = 0  # D


def _speculate_deep(model, head, cache, head_cache, round_, next_keys, t, pending, stats, n, depth):
    """_speculate for D = depth >= 2 chained guesses per round. A round of k accepted
    guesses yields k + 1 tokens: the guesses, then nexts[k]. The round after is built
    before this one is read, as if all D are accepted (its inputs: nexts[D] and the
    D + 1 hidden rows); any other outcome rolls both caches back, keeps k + 1 rows of
    the checking call and builds the round from there, with the same keys. The head's
    chained guesses write rows a later round rewrites: each round drops them right
    after building (_drop), so between rounds the head holds only rows that pair the
    main model's hidden state with the real next token.
    Closed (or ending at n) after yielding the j-th token of a round, the cache keeps
    t and the j guesses before it, and the head gets their rows (as feed would)."""
    if n is not None and n < 1:
        return
    stats.pending = pending
    if n == 1:
        yield t.item()
        return
    defer = getattr(model, "deferring", None)
    if defer is not None:
        build = round_

        def round_(*a):
            r, r.fill = defer(lambda: build(*a))
            return r

    def settle(cur, j):
        """After yielding token j (0-based) of cur's round and stopping there: keep t and
        the j guesses before it, give the head their rows."""
        model.keep(cache, j + 1)
        if j:
            mx.eval(head.forward(cur.d[:, :j], head_cache, inputs=(cur.hidden[:, :j],)))
        stats.pending = cur.hidden[:, j : j + 1]

    def back(mark):
        _back(cache, mark[0])
        _back(head_cache, mark[1])

    D = depth
    mark = _mark(cache), _mark(head_cache)
    cur = round_(t, pending, t, next_keys(D), D)
    cur.fill()
    mx.async_eval(cur.wait)
    try:
        yield t.item()
    except GeneratorExit:
        back(mark)
        raise
    emitted = 1
    while True:
        mark = nxt = keys = None
        chosen = False
        c = cur.depth
        if n is None or emitted + c + 1 < n:
            chosen = True
            mark = _mark(cache), _mark(head_cache)
            keys = next_keys(D)
            nxt = round_(cur.nexts[:, c:], cur.hidden, mx.concatenate([cur.d, cur.nexts[:, c:]], axis=1), keys, D)
        mx.eval(cur.wait)
        k, out = cur.read()
        if stats.round_log is not None:
            stats.round_log.append((time.perf_counter(), k))
        stats.rounds += 1
        stats.accepted += k
        if k < c and nxt is not None:
            back(mark)
            nxt = mark = None  # drop its graph before the next KV write (see _speculate)
        for j, tok in enumerate(out):
            try:
                yield tok
            except GeneratorExit:
                if nxt is not None:
                    back(mark)
                settle(cur, j)
                raise
            emitted += 1
            if n is not None and emitted == n:
                if nxt is not None:
                    back(mark)
                settle(cur, j)
                return
        # No rollback from here: drop the second reference to every cache array before
        # the next round is dispatched (an array with two is copied, not written in place).
        mark = None
        if nxt is None:
            model.keep(cache, k + 1)
            if not chosen:  # (greedy's keys are None either way)
                keys = next_keys(D)
            last = cur.nexts[:, k : k + 1]
            nxt = round_(last, cur.hidden[:, : k + 1], mx.concatenate([cur.d[:, :k], last], axis=1), keys, D)
        cur = nxt
        cur.fill()
        mx.async_eval(cur.wait)


def _chained_guesses(head, head_cache, pending_ids, pending_h, depth, pick):
    """depth guesses: the first from the head's rows for pending_ids, each next one
    from the head's own hidden state and the guess before (pick(scores, i) -> (1, 1)).
    The chained rows are dropped from the head's cache once built (_drop)."""
    q, hh = head.forward(pending_ids, head_cache, inputs=(pending_h,), with_hidden=True)
    ds = [pick(q[:, -1], 0)]
    for i in range(1, depth):
        q, hh = head.forward(ds[-1], head_cache, inputs=(hh[:, -1:],), with_hidden=True)
        ds.append(pick(q[:, -1], i))
    _drop(head_cache, depth - 1)
    return mx.concatenate(ds, axis=1)


def _accepted(ok: list, depth: int) -> int:
    k = 0
    while k < depth and ok[k]:
        k += 1
    return k


def speculative_greedy_stream(
    model, head, prompt: mx.array, cache=None, head_cache=None, chunk: int = PREFILL_CHUNK,
    stats: "Stats | None" = None, n: int | None = None, pending=None, depth: int = 1,
):
    """Greedy speculative decoding: yields the tokens after `prompt` (1, P), n of
    them or until closed. `pending`: the head's pending row from an earlier feed
    when the caches already hold tokens (see feed).
    Counts rounds in `stats`; once closed, stats.pending is the head's pending row."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    stats = stats if stats is not None else Stats()
    logits, pending = feed(model, head, prompt, cache, head_cache, pending, chunk)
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

    if depth == 1:
        yield from _speculate(model, head, cache, head_cache, round_, lambda: None, t, pending, stats, n)
        return

    def deep_round(t, pending_h, pending_ids, keys, depth):
        """Guess depth chained tokens, then check [t, guesses] in one call: built, not evaluated."""
        d = _chained_guesses(head, head_cache, pending_ids, pending_h, depth,
                             lambda scores, i: mx.argmax(scores, axis=-1)[:, None])
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        picks = mx.argmax(logits, axis=-1)  # (1, depth + 1)

        def read():
            dv, pv = d[0].tolist(), picks[0].tolist()
            k = _accepted([a == b for a, b in zip(pv, dv)], depth)
            return k, dv[:k] + [pv[k]]

        return _DeepRound([d, picks], d, picks, hidden, read, depth=depth)

    yield from _speculate_deep(model, head, cache, head_cache, deep_round, lambda D: None, t, pending, stats, n, depth)


def speculative_greedy(model, head, prompt: mx.array, n: int, cache=None, head_cache=None, chunk: int = PREFILL_CHUNK,
                       depth: int = 1):
    """n tokens after `prompt` (1, P) by greedy speculative decoding, depth chained
    guesses a round. Returns (tokens, Stats)."""
    stats = Stats()
    stats.tokens = list(speculative_greedy_stream(model, head, prompt, cache, head_cache, chunk, stats, n, depth=depth))
    return stats.tokens, stats


def speculative_sample_stream(
    model, head, prompt: mx.array, sampling: Sampling = Sampling(), cache=None, head_cache=None,
    chunk: int = PREFILL_CHUNK, seed=0, stats: "Stats | None" = None, n: int | None = None, pending=None,
    depth: int = 1,
):
    """Speculative sampling with one guess per round (depth: that many chained): yields the tokens after
    `prompt` (1, P), each distributed exactly as plain sampling's, n of them or
    until closed. The head proposes d ~ q; the main model's two-token call gives p
    after t and after d; accept_or_resample decides; on acceptance a bonus token is
    drawn from p after d. Each round draws its keys from one split of the seed's
    key, whichever way the round goes, so a seed gives the same tokens however the
    rounds are pipelined. `pending` and `stats` as in speculative_greedy_stream."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    stats = stats if stats is not None else Stats()
    key = mx.random.key(seed)
    logits, pending = feed(model, head, prompt, cache, head_cache, pending, chunk)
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

    if depth == 1:
        yield from _speculate(model, head, cache, head_cache, round_, next_keys, t, pending, stats, n)
        return

    def deep_next_keys(depth):
        nonlocal key
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        return mx.random.split(k_draft, depth), k_check, k_bonus

    def deep_round(t, pending_h, pending_ids, keys, depth):
        """Draw depth chained guesses, each from the head's distribution after the one
        before; check [t, guesses] in one call; accept or resample at every position
        (the first rejection ends the round: its replacement is the next token); the
        bonus after the last guess. Chained guesses keep speculative sampling exact:
        each guess's q is its own head distribution given the guesses before it."""
        k_draft, k_check, k_bonus = keys
        qs = []

        def pick(scores, i):
            q_idx, q = candidates(scores, sampling)
            qs.append((q_idx, q))
            return draw_candidate(q_idx, q, k_draft[i])[:, None]

        d = _chained_guesses(head, head_cache, pending_ids, pending_h, depth, pick)
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        p_idx, p = candidates(logits, sampling)  # (1, depth + 1, n)
        q_idx = mx.stack([a for a, _ in qs], axis=1)  # (1, depth, m)
        q = mx.stack([b for _, b in qs], axis=1)
        if dense:
            accepted, replacement = accept_or_resample(p[:, :depth], q, d, k_check)
        else:
            accepted, replacement = accept_or_resample_candidates(p_idx[:, :depth], p[:, :depth], q_idx, q, d, k_check)
        bonus = draw_candidate(p_idx[:, depth], p[:, depth], k_bonus)
        nexts = mx.concatenate([replacement, bonus[:, None]], axis=1)  # (1, depth + 1)

        def read():
            ok, dv, nv = accepted[0].tolist(), d[0].tolist(), nexts[0].tolist()
            k = _accepted(ok, depth)
            return k, dv[:k] + [nv[k]]

        return _DeepRound([accepted, d, nexts], d, nexts, hidden, read, depth=depth)

    yield from _speculate_deep(model, head, cache, head_cache, deep_round, deep_next_keys, t, pending, stats, n, depth)


def speculative_sample(
    model, head, prompt: mx.array, n: int, sampling: Sampling = Sampling(), cache=None, head_cache=None,
    chunk: int = PREFILL_CHUNK, seed=0, depth: int = 1,
):
    """n tokens after `prompt` (1, P) by speculative sampling. Returns (tokens, Stats)."""
    stats = Stats()
    stats.tokens = list(speculative_sample_stream(model, head, prompt, sampling, cache, head_cache, chunk, seed, stats, n,
                                                  depth=depth))
    return stats.tokens, stats
