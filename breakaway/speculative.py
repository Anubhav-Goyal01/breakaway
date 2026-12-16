"""Speculative decoding with a draft head: the head guesses the next token from the main model's
hidden state, and the main model checks that guess and its own next token in one call.

Row p of the head's cache pairs the main model's hidden state at p with the token at p + 1. With
the model's exact_short_calls, greedy output equals plain greedy decoding token for token."""

import time
from dataclasses import dataclass, field

import mlx.core as mx

from breakaway.engine import PREFILL_CHUNK, prefill

BLOCK = 128


@dataclass(frozen=True)
class Sampling:
    """Temperature, then the top_k most likely tokens, then the smallest set of those holding top_p."""

    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95


def candidates(logits: mx.array, s: Sampling) -> tuple[mx.array, mx.array]:
    """Token ids and float32 probabilities (..., 2 * top_k) a draw picks from, by value then lower id."""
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
    """Keep guess d ~ q with probability min(1, p(d) / q(d)), else draw from max(0, p - q): exact for p."""
    k1, k2 = mx.random.split(key) if key is not None else (None, None)
    pd = mx.take_along_axis(p, d[..., None], axis=-1)[..., 0]
    qd = mx.take_along_axis(q, d[..., None], axis=-1)[..., 0]
    accepted = mx.random.uniform(shape=pd.shape, key=k1) * qd < pd
    residual = mx.maximum(p - q, 0)
    total = residual.sum(axis=-1, keepdims=True)
    residual = mx.where(total > 0, residual / mx.maximum(total, 1e-30), p)  # p == q: nothing left to correct
    return accepted, draw(residual, k2)


def accept_or_resample_candidates(p_idx, p, q_idx, q, d, key=None):
    """accept_or_resample on candidate ids and probabilities, never the whole vocabulary."""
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
    pending: object = None  # the head's pending row (see feed) once the stream is closed
    round_log: list | None = None  # when a list: (time.perf_counter(), accepted) per round


def _step_after(model, cache, y, pick):
    """Dispatch the step after token y; returns (y read on the host, the next token)."""

    if getattr(model, "splits_steps", False):
        # Layer 0 runs behind the step in flight, so the GPU has work while the host reads y and gathers.
        carry = model.begin_step(y, cache)
        mx.async_eval(carry)

        def step():
            return pick(model.finish_step(carry, y, cache)[:, -1])[:, None]

    else:

        def step():
            return pick(model.forward(y, cache)[:, -1])[:, None]

    if not getattr(model, "gathers_on_host", False):
        nxt = step()
        mx.async_eval(nxt)
        return y.item(), nxt
    # Built before y is ready, so only the n-gram gather waits for it.
    nxt, fill = model.deferring(step)
    tok = y.item()
    fill()
    mx.async_eval(nxt)
    return tok, nxt


def greedy_stream(model, prompt: mx.array, cache=None, chunk: int = PREFILL_CHUNK, n: int | None = None):
    """Plain greedy decoding, pipelined: the tokens after `prompt` (1, P), n of them or until closed."""
    cache = cache or model.make_cache()
    y = mx.argmax(prefill(model, prompt, cache, chunk, wait=False)[:, -1], axis=-1)[:, None]
    mx.async_eval(y)  # runs while the next step is built
    emitted = 0
    while n is None or emitted < n:
        if n is not None and emitted + 1 == n:  # the last token: nothing to queue
            yield y.item()
            return
        tok, y = _step_after(model, cache, y, lambda logits: mx.argmax(logits, axis=-1))
        yield tok
        emitted += 1


def greedy(model, prompt: mx.array, n: int, cache=None, chunk: int = PREFILL_CHUNK) -> list[int]:
    """n tokens after `prompt` (1, P) by plain greedy decoding."""
    return list(greedy_stream(model, prompt, cache, chunk, n))


def sample_stream(
    model,
    prompt: mx.array,
    sampling: Sampling = Sampling(),
    cache=None,
    chunk: int = PREFILL_CHUNK,
    seed=0,
    n: int | None = None,
):
    """Plain sampling, pipelined: the tokens after `prompt` (1, P), n of them or until closed."""
    cache = cache or model.make_cache()
    key = mx.random.key(seed)
    last = prefill(model, prompt, cache, chunk, wait=False)
    key, k = mx.random.split(key)
    y = draw_candidate(*candidates(last[:, -1], sampling), k)[:, None]
    mx.async_eval(y)  # runs while the next step is built
    emitted = 0
    while n is None or emitted < n:
        if n is not None and emitted + 1 == n:
            yield y.item()
            return
        key, k = mx.random.split(key)
        tok, y = _step_after(model, cache, y, lambda logits, k=k: draw_candidate(*candidates(logits, sampling), k))
        yield tok
        emitted += 1


def _mark(cache):
    """What a rollback needs: the cache's arrays (references), position and pending kept steps."""
    return cache.arrays(), cache.position, cache.pending


def _back(cache, mark) -> None:
    arrays, cache.position, cache.pending = mark
    cache.set_arrays(arrays)


def feed(model, head, tokens: mx.array, cache, head_cache, pending=None, chunk: int = PREFILL_CHUNK):
    """Run tokens (1, S) through the model and the head; returns the last logits and the head's pending row."""
    S = tokens.shape[1]
    for s in range(0, S, chunk):
        logits, hidden = model.forward(tokens[:, s : s + chunk], cache, with_hidden=True, last_logits=True)
        rows = min(s + chunk, S - 1) - s  # row p needs token p + 1
        ids, h = tokens[:, s + 1 : s + 1 + rows], hidden[:, :rows]
        if pending is not None:  # the row left over from the last call, paired with this call's first token
            ids, h = mx.concatenate([tokens[:, :1], ids], axis=1), mx.concatenate([pending, h], axis=1)
            pending = None
        if ids.shape[1] > 0:
            # Only the head's cache is read later: evaluating it alone skips attention, the MoE and lm_head.
            head.forward(ids, head_cache, inputs=(h,))
            mx.eval(head_cache.arrays())
        mx.eval(logits, hidden)
    return logits[:, -1:], hidden[:, -1:]


def _speculate(model, head, cache, head_cache, round_, next_keys, t, pending, stats, n):
    """The pipelined round loop at depth 1, after the first token t; rolls back whatever a close leaves queued."""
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

    def give_guess_row(cur):
        """The head's row for an accepted guess, which the next round would have written."""
        mx.eval(head.forward(cur.d, head_cache, inputs=(cur.hidden[:, :1],)))

    defer = getattr(model, "deferring", None)
    if defer is not None:
        # A model that gathers rows on the host defers that work to fill(), so a round
        # that is built but then discarded costs nothing on the host.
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
                give_guess_row(cur)
                raise
            emitted += 1
            if nxt is None:
                give_guess_row(cur)
                return
            mark = None  # no rollback: drop the second reference to every cache array
            cur = nxt
        else:
            if nxt is None:
                keys = next_keys()
            undo(mark, keep=True)
            mark = None
            # Drop the discarded round first: MLX writes a cache array in place only when
            # nothing else holds it, otherwise the next write copies the whole buffer.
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
    """Forget the last n rows of the head's cache; later calls rewrite them."""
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
    """The round loop for depth >= 2 chained guesses: k accepted guesses yield k + 1 tokens."""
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
        """Stop after token j of cur's round: keep t and the j guesses before it, and give the head their rows."""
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
        # No rollback from here: drop the mark's references so the next round writes in place.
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
    """depth guesses, each from the head's hidden state and the guess before; their rows are dropped."""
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
    model,
    head,
    prompt: mx.array,
    cache=None,
    head_cache=None,
    chunk: int = PREFILL_CHUNK,
    stats: "Stats | None" = None,
    n: int | None = None,
    pending=None,
    depth: int = 1,
):
    """Greedy speculative decoding: the tokens after `prompt` (1, P), n of them or until closed."""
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
        packet = mx.concatenate([d, picks], axis=1)

        def read():
            d_val, a0, a1 = packet[0].tolist()
            return a0 == d_val, d_val, a0, a1

        return _Round([d, picks, packet], d, picks[:, :1], picks[:, 1:], hidden, read)

    if depth == 1:
        yield from _speculate(model, head, cache, head_cache, round_, lambda: None, t, pending, stats, n)
        return

    def deep_round(t, pending_h, pending_ids, keys, depth):
        """Guess depth chained tokens, then check [t, guesses] in one call: built, not evaluated."""
        d = _chained_guesses(
            head, head_cache, pending_ids, pending_h, depth, lambda scores, i: mx.argmax(scores, axis=-1)[:, None]
        )
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        picks = mx.argmax(logits, axis=-1)  # (1, depth + 1)
        packet = mx.concatenate([d, picks], axis=1)

        def read():
            row = packet[0].tolist()
            dv, pv = row[:depth], row[depth:]
            k = _accepted([a == b for a, b in zip(pv, dv)], depth)
            return k, dv[:k] + [pv[k]]

        return _DeepRound([d, picks, packet], d, picks, hidden, read, depth=depth)

    yield from _speculate_deep(model, head, cache, head_cache, deep_round, lambda D: None, t, pending, stats, n, depth)


def speculative_greedy(
    model, head, prompt: mx.array, n: int, cache=None, head_cache=None, chunk: int = PREFILL_CHUNK, depth: int = 1
):
    """n tokens after `prompt` (1, P) by greedy speculative decoding; returns (tokens, Stats)."""
    stats = Stats()
    stats.tokens = list(speculative_greedy_stream(model, head, prompt, cache, head_cache, chunk, stats, n, depth=depth))
    return stats.tokens, stats


def speculative_sample_stream(
    model,
    head,
    prompt: mx.array,
    sampling: Sampling = Sampling(),
    cache=None,
    head_cache=None,
    chunk: int = PREFILL_CHUNK,
    seed=0,
    stats: "Stats | None" = None,
    n: int | None = None,
    pending=None,
    depth: int = 1,
):
    """Speculative sampling: tokens after `prompt` (1, P), each distributed exactly as plain sampling's."""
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
        """Draw a guess, check [t, guess] in one call, accept or resample, draw the bonus: built, not run."""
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
        packet = mx.concatenate([x.reshape(-1).astype(mx.int32) for x in (accepted, d, replacement, bonus)])

        def read():
            ok, d_val, r_val, b_val = packet.tolist()
            return bool(ok), d_val, r_val, b_val

        return _Round([accepted, d, replacement, bonus, packet], d, replacement[:, None], bonus[:, None], hidden, read)

    if depth == 1:
        yield from _speculate(model, head, cache, head_cache, round_, next_keys, t, pending, stats, n)
        return

    def deep_next_keys(depth):
        nonlocal key
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        return mx.random.split(k_draft, depth), k_check, k_bonus

    def deep_round(t, pending_h, pending_ids, keys, depth):
        """Draw depth chained guesses, check [t, guesses] in one call, accept or resample each: built, not run."""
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
        packet = mx.concatenate([accepted.astype(mx.int32), d.astype(mx.int32), nexts.astype(mx.int32)], axis=1)

        def read():
            row = packet[0].tolist()
            ok, dv, nv = row[:depth], row[depth : 2 * depth], row[2 * depth :]
            k = _accepted(ok, depth)
            return k, dv[:k] + [nv[k]]

        return _DeepRound([accepted, d, nexts, packet], d, nexts, hidden, read, depth=depth)

    yield from _speculate_deep(model, head, cache, head_cache, deep_round, deep_next_keys, t, pending, stats, n, depth)


def speculative_sample(
    model,
    head,
    prompt: mx.array,
    n: int,
    sampling: Sampling = Sampling(),
    cache=None,
    head_cache=None,
    chunk: int = PREFILL_CHUNK,
    seed=0,
    depth: int = 1,
):
    """n tokens after `prompt` (1, P) by speculative sampling. Returns (tokens, Stats)."""
    stats = Stats()
    stats.tokens = list(
        speculative_sample_stream(model, head, prompt, sampling, cache, head_cache, chunk, seed, stats, n, depth=depth)
    )
    return stats.tokens, stats
