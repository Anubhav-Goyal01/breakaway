"""Speculative decoding with a draft head: the head guesses the next token from the main model's
hidden state, and the main model checks that guess and its own next token in one call.

Row p of the head's cache pairs the main model's hidden state at p with the token at p + 1. With
the model's exact_short_calls, greedy output equals plain greedy decoding token for token."""

import time
from dataclasses import dataclass, field

import mlx.core as mx

from breakaway.copy_drafts import COPIED, CopyDrafts
from breakaway.engine import PREFILL_CHUNK, builds_ahead, prefill
from breakaway.prefix_cache import DEPTH
from breakaway.runtime import shortlisting
from breakaway.switches import on

BLOCK = 128
MISS_LIMIT = 0.03  # below the estimated break-even, 4.5 to 6%: a token the head cannot guess costs about a guess
MISS_WINDOW = 128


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


def accept_block(p_idx, p, q_idx, q, d, key=None):
    """Accept or reject a round's chained guesses together: exact for p, and never fewer accepted on average than one
    by one (block verification, algorithm 2 of https://arxiv.org/abs/2403.10444).

    d (..., W): guess i drawn from q[..., i, :] over the ids q_idx; p (..., W + 1, n) over p_idx has a row more, for
    the token after them all. q_idx None: p and q are over every token in order.
    Returns (accepted (..., W), true up to the last guess kept; the token that follows k kept guesses (..., W + 1))."""
    k1, k2 = mx.random.split(key) if key is not None else (None, None)
    W = d.shape[-1]
    before = p[..., :W, :]
    if q_idx is None:
        pd = mx.take_along_axis(before, d[..., None], axis=-1)[..., 0]
        qd = mx.take_along_axis(q, d[..., None], axis=-1)[..., 0]
        q_at_p = q
    else:
        ids = p_idx[..., :W, :]
        pd = mx.where(ids == d[..., None], before, 0).sum(axis=-1)
        qd = mx.where(q_idx == d[..., None], q, 0).sum(axis=-1)
        q_at_p = mx.where(ids[..., :, None] == q_idx[..., None, :], q[..., None, :], 0).sum(axis=-1)
    # keep[i]: the probability that at least the first i guesses are kept, given those guesses.
    ratio = pd / qd
    keep = [mx.ones_like(ratio[..., 0])]
    for i in range(W):
        keep.append(mx.minimum(keep[-1] * ratio[..., i], 1))
    keep = mx.stack(keep, axis=-1)
    # Nothing was guessed after the last guess: with q = 0 there, its row gives keep[W] and a draw from p.
    q_at_p = mx.concatenate([q_at_p, mx.zeros_like(p[..., W:, :])], axis=-2)
    residual = mx.maximum(keep[..., None] * p - q_at_p, 0)
    total = residual.sum(axis=-1, keepdims=True)
    # Guess i ends the block with probability total / (total + 1 - keep); the last one that passes counts.
    s, r = keep[..., 1:], total[..., 1:, 0]
    passed = (mx.random.uniform(shape=r.shape, key=k1) * (r + 1 - s) < r) | (s >= 1)
    accepted = mx.cummax(passed.astype(mx.int32), axis=-1, reverse=True) > 0
    residual = mx.where(total > 0, residual / mx.maximum(total, 1e-30), p)  # p == q: nothing left to correct
    return accepted, draw_candidate(p_idx, residual, k2)


@dataclass
class Stats:
    rounds: int = 0
    accepted: int = 0  # guesses accepted (one a round at most at depth 1)
    copy_rounds: int = 0  # the rounds that checked a copy, their guesses and those accepted: counted above too
    copy_offered: int = 0
    copy_accepted: int = 0
    tokens: list = field(default_factory=list)
    pending: object = None  # the head's pending row (see feed) once the stream is closed
    round_log: list | None = None  # when a list: (time.perf_counter(), accepted, whether a copy) per round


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


def greedy_stream(model, prompt: mx.array, cache=None, chunk: int = PREFILL_CHUNK, n: int | None = None, on_step=None):
    """Plain greedy decoding, pipelined: the tokens after `prompt` (1, P), n of them or until closed.
    on_step: called before each step is built, when nothing built is left unfilled."""
    cache = cache or model.make_cache()
    y = mx.argmax(prefill(model, prompt, cache, chunk, wait=False)[:, -1], axis=-1)[:, None]
    mx.async_eval(y)  # runs while the next step is built
    emitted = 0
    while n is None or emitted < n:
        if n is not None and emitted + 1 == n:  # the last token: nothing to queue
            yield y.item()
            return
        if on_step is not None:
            on_step()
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
    on_step=None,
):
    """Plain sampling, pipelined: the tokens after `prompt` (1, P), n of them or until closed (on_step: as
    greedy_stream's)."""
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
        if on_step is not None:
            on_step()
        tok, y = _step_after(model, cache, y, lambda logits, k=k: draw_candidate(*candidates(logits, sampling), k))
        yield tok
        emitted += 1


def _mark(cache):
    """What a rollback needs: the cache's arrays (references), position and pending kept steps."""
    return cache.arrays(), cache.position, cache.pending


def _back(cache, mark) -> None:
    arrays, cache.position, cache.pending = mark
    cache.set_arrays(arrays)


def _has_room(cache, rows: int) -> bool:
    """Whether a call that adds this many rows leaves the cache's buffers their size."""
    return min(cache.position + rows, cache.max_len) <= cache.capacity


def feed(model, head, tokens: mx.array, cache, head_cache, pending=None, chunk: int = PREFILL_CHUNK, then: int = 0):
    """Run tokens (1, S) through the model and the head; returns the last logits and the head's pending row.
    then: as in engine.prefill."""
    if getattr(model, "layer_major", False):
        return _feed_by_layer(model, head, tokens, cache, head_cache, pending, chunk)
    S = tokens.shape[1]
    chunks = [tokens[:, s : s + chunk] for s in range(0, S, chunk)]
    if on("prefill-ahead"):
        mx.eval(chunks)  # as in engine.prefill
    for s, part in zip(range(0, S, chunk), chunks):
        logits, hidden = model.forward(part, cache, with_hidden=True, last_logits=True)
        rows = min(s + chunk, S - 1) - s  # row p needs token p + 1
        ids, h = tokens[:, s + 1 : s + 1 + rows], hidden[:, :rows]
        if pending is not None:  # the row left over from the last call, paired with this call's first token
            ids, h = mx.concatenate([tokens[:, :1], ids], axis=1), mx.concatenate([pending, h], axis=1)
            pending = None
        if ids.shape[1] > 0:
            head.forward(ids, head_cache, inputs=(h,))
        if on("prefill-ahead"):
            mx.synchronize()  # as in engine.prefill
        # Only the head's cache is read later: evaluating it alone skips attention, the MoE and lm_head.
        after = min(chunk, S - s - chunk) if s + chunk < S else then
        if after and builds_ahead(model, cache, after) and builds_ahead(head, head_cache, after):
            mx.async_eval(head_cache.arrays(), logits, hidden)
        else:
            mx.eval(head_cache.arrays())
            mx.eval(logits, hidden)
    return logits[:, -1:], hidden[:, -1:]


def _feed_by_layer(model, head, tokens: mx.array, cache, head_cache, pending, chunk: int):
    """feed for a model that runs a prompt a layer at a time: it has the hidden states only once a pass ends."""
    at = 0

    def read(hidden):
        """Give the head the pending row and all of hidden's but the last, which waits for the token after it."""
        nonlocal at, pending
        R = hidden.shape[1]
        ids, h = tokens[:, at + 1 : at + R], hidden[:, :-1]
        if pending is not None:
            ids, h = tokens[:, at : at + R], mx.concatenate([pending, h], axis=1)
        if ids.shape[1] > 0:
            head.forward(ids, head_cache, inputs=(h,))
        pending = hidden[:, mx.array([R - 1])]  # a copy: a slice would keep all of hidden in memory
        mx.eval(head_cache.arrays(), pending)
        at += R

    logits = model.prefill(tokens, cache, chunk, on_hidden=read)
    mx.eval(logits)
    return logits, pending


def _drop(cache, n: int) -> None:
    """Forget the last n rows of the head's cache; later calls rewrite them."""
    if n:
        cache.position -= n
        cache.restores.append(cache.position)


@dataclass
class _Round:
    wait: list  # what the host waits for
    tokens: mx.array  # what the round checks, [t, d]
    d: mx.array  # the guesses (1, W): depth chained ones, or COPIED copied ones
    nexts: mx.array  # (1, W + 1): the token that follows when k guesses are accepted, at k
    hidden: mx.array  # the main model's hidden states for [t, guesses] (1, W + 1, H)
    read: object  # () -> (k accepted guesses, the k + 1 tokens the round yields) as Python values, once waited for
    fill: object = lambda: None  # deferred host gathers (Qwen4.deferring), run before the round is dispatched


def _speculate(
    model,
    head,
    cache,
    head_cache,
    round_,
    copy_round,
    next_keys,
    t,
    pending,
    stats,
    n,
    depth,
    shortlist,
    copies,
    on_step=None,
):
    """The pipelined round loop after the first token t: of a round's guesses, k accepted yield k + 1 tokens.
    on_step: called before each round after the first is built, when the round in flight is filled and nothing
    else built is held."""
    if n is not None and n < 1:
        return
    stats.pending = pending
    first = t.item()
    if copies is not None:
        copies.append(first)
    if n == 1:
        yield first
        return
    defer = getattr(model, "deferring", None)
    if defer is not None:
        # A model that gathers rows on the host defers that work to fill(), so a round
        # that is built but then discarded costs nothing on the host.
        def deferred(build):
            def run(*a):
                r, r.fill = defer(lambda: build(*a))
                return r

            return run

        round_, copy_round = deferred(round_), deferred(copy_round)

    def settle(cur, j):
        """Stop after token j of cur's round: keep t and the j guesses before it, and give the head their rows."""
        model.keep(cache, j + 1)
        if j:
            mx.eval(head.forward(cur.d[:, :j], head_cache, inputs=(cur.hidden[:, :j],)))
        stats.pending = cur.hidden[:, j : j + 1]

    def kept(cur, k):
        """Keep t and k guesses of cur's round; returns the token after them, and the head's next ids."""
        model.keep(cache, k + 1)
        last = cur.nexts[:, k : k + 1]
        return last, last if k == 0 else mx.concatenate([cur.d[:, :k], last], axis=1)

    def back(mark):
        """Undo a round built ahead. Once its guesses are sent, the mark has only the position of the head's cache."""
        _back(cache, mark[0])
        if isinstance(mark[1], int):
            _drop(head_cache, head_cache.position - mark[1])
        else:
            _back(head_cache, mark[1])

    # t goes out before the first round is built: a rollback mark held while that round ran would make its first
    # write copy every cache array.
    shortlist.saw([first])
    yield first
    cur = round_(t, pending, t, next_keys())
    cur.fill()
    mx.async_eval(cur.wait)
    emitted, copying = 1, False
    while True:
        mark = nxt = None
        if on_step is not None:
            on_step()
        keys = next_keys()
        # Copies stay within the rows allocated, so they never grow the cache.
        room = copies is not None and cache.capacity - cache.position > COPIED
        # A mark holds every buffer, so a cache that grew while one is held would be in memory twice.
        # A round adds depth + 1 rows to the model's cache and up to 2 * depth to the head's.
        fits = not on("grow") or _has_room(cache, depth + 1) and _has_room(head_cache, 2 * depth)
        # Experts read from the file make a round run while it is built: ahead, its writes would copy every buffer
        # the mark holds, and a discarded round would have read the disk for nothing.
        fits = fits and not getattr(model, "layer_major", False)
        if not copying and fits and (n is None or emitted + depth + 1 < n):
            mark = _mark(cache), _mark(head_cache)
            nxt = round_(cur.nexts[:, depth:], cur.hidden, mx.concatenate([cur.d, cur.nexts[:, depth:]], axis=1), keys)
        mx.eval(cur.wait)
        k, out = cur.read()
        if stats.round_log is not None:
            stats.round_log.append((time.perf_counter(), k, copying))
        stats.rounds += 1
        stats.accepted += k
        if copying:
            stats.copy_rounds += 1
            stats.copy_offered += cur.d.shape[1]
            stats.copy_accepted += k
            copies.observe(k)
        shortlist.saw(out)
        # A round built ahead means that another one follows and that no cache grows for it. Copies are looked up
        # after the tokens are out, so with them a round can't be sent before.
        late = on("late-yield") and copies is None and nxt is not None
        if k < depth and nxt is not None:
            back(mark)
            # Drop the discarded round first: MLX writes a cache array in place only when
            # nothing else holds it, otherwise the next write copies the whole buffer.
            nxt = mark = None
        if late:
            # The guesses run while the tokens are handed out. The check stays unsent: its gather would hold the
            # tokens back until the guesses are done, and a stream closed here could not undo it.
            # The mark lets go of the head's arrays first, or the guesses' first write would copy them.
            if nxt is None:
                mark = _mark(cache), head_cache.position
                last, ids = kept(cur, k)
                nxt = round_(last, cur.hidden[:, : k + 1], ids, keys, on("early-head"))
            else:
                mark = mark[0], mark[1][1]
            mx.async_eval(nxt.tokens)
        for j, tok in enumerate(out):
            if copies is not None:
                copies.append(tok)
            try:
                yield tok
            except GeneratorExit:
                if nxt is not None:
                    back(mark)
                settle(cur, j)
                raise
            emitted += 1
            if n is not None and emitted == n:  # nxt was not built
                settle(cur, j)
                return
        copied = copies.propose() if room else []
        if copied and nxt is not None:
            back(mark)
            nxt = None
        # No rollback from here: drop the mark's references so the next round writes in place.
        mark = None
        if nxt is None:
            last, ids = kept(cur, k)
            if copied:
                nxt = copy_round([out[-1], *copied], keys)
                # The head guesses nothing this round, but its cache still needs the rows of these tokens.
                head.forward(ids, head_cache, inputs=(cur.hidden[:, : k + 1],))
            else:
                # The GPU is idle, so the head's guesses run while the check is built. A round built ahead can't send
                # them while its mark holds the head's cache: their write would copy it.
                nxt = round_(last, cur.hidden[:, : k + 1], ids, keys, on("early-head"))
        cur, copying = nxt, bool(copied)
        cur.fill()
        mx.async_eval(cur.wait)
        if copying:
            mx.async_eval(head_cache.arrays())


class _Shortlist:
    """Whether a round scores only the head's draft_ids: not while many of the stream's recent tokens are outside."""

    def __init__(self, head, allowed: bool = True):
        self.ids = getattr(head, "draft_ids", None) if allowed else None
        self.known = getattr(head, "shortlisted", b"")
        self.misses = MISS_LIMIT  # running share of tokens outside draft_ids; at the limit, so an early one stops it

    @property
    def on(self) -> bool:
        return self.ids is not None and self.misses < MISS_LIMIT

    def saw(self, tokens: list) -> None:
        if self.ids is not None:
            for t in tokens:
                self.misses += (1 - self.known[t] - self.misses) / MISS_WINDOW


def _chained_guesses(head, head_cache, pending_ids, pending_h, depth, pick, shortlist):
    """depth guesses, each from the head's hidden state and the guess before; their rows are dropped.

    pick(scores, ids, i) draws guess i; ids are the tokens the scores are for (None: every token in order)."""
    # Growing between guesses would keep the old buffers: a guess not evaluated yet still reads them.
    rows = pending_ids.shape[1] + depth - 1
    if on("grow") and not _has_room(head_cache, rows):
        head.grow(head_cache, head_cache.position + rows)
    ds, ids = [], shortlist.ids if shortlist.on else None
    with shortlisting(ids is not None):
        for i in range(depth):
            q, hh = head.forward(pending_ids, head_cache, inputs=(pending_h,), with_hidden=True)
            ds.append(pick(q[:, -1], ids, i))
            pending_ids, pending_h = ds[-1], hh[:, -1:]
    _drop(head_cache, depth - 1)
    return mx.concatenate(ds, axis=1)


def _accepted(ok: list) -> int:
    k = 0
    while k < len(ok) and ok[k]:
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
    depth: int = DEPTH,
    copies: CopyDrafts | None = None,
    on_step=None,
):
    """Greedy speculative decoding: the tokens after `prompt` (1, P), n of them or until closed.

    copies: the text to copy from, up to the end of `prompt`; a round checks its proposal, if any, not the head's."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    stats = stats if stats is not None else Stats()
    logits, pending = feed(model, head, prompt, cache, head_cache, pending, chunk)
    t = mx.argmax(logits[:, -1], axis=-1)[:, None]
    shortlist = _Shortlist(head)

    def pick(scores, ids, i):
        best = mx.argmax(scores, axis=-1)[:, None]
        return best if ids is None else ids[best]

    def round_(t, pending_h, pending_ids, keys, send=False):
        """Guess depth chained tokens, then check [t, guesses] in one call: built, not evaluated (send: the guesses are)."""
        d = _chained_guesses(head, head_cache, pending_ids, pending_h, depth, pick, shortlist)
        tokens = mx.concatenate([t, d], axis=1)
        if send:
            mx.async_eval(tokens)
        return check(tokens, d)

    def copy_round(ids, keys):
        return check(mx.array([ids], dtype=mx.int32), mx.array([ids[1:]], dtype=mx.uint32))

    def check(tokens, d):
        """Check guesses d (1, W) in tokens, [t, d]."""
        logits, hidden = model.forward(tokens, cache, keep_steps=True, with_hidden=True)
        picks = mx.argmax(logits, axis=-1)  # (1, W + 1)
        packet = mx.concatenate([d, picks], axis=1)

        def read():
            row = packet[0].tolist()
            dv, pv = row[: d.shape[1]], row[d.shape[1] :]
            k = _accepted([a == b for a, b in zip(pv, dv)])
            return k, dv[:k] + [pv[k]]

        return _Round([d, picks, packet], tokens, d, picks, hidden, read)

    no_keys = lambda: None
    yield from _speculate(
        model,
        head,
        cache,
        head_cache,
        round_,
        copy_round,
        no_keys,
        t,
        pending,
        stats,
        n,
        depth,
        shortlist,
        copies,
        on_step,
    )


def speculative_greedy(
    model, head, prompt: mx.array, n: int, cache=None, head_cache=None, chunk: int = PREFILL_CHUNK, depth: int = DEPTH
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
    depth: int = DEPTH,
    copies: CopyDrafts | None = None,
    on_step=None,
):
    """Speculative sampling: tokens after `prompt` (1, P), each distributed exactly as plain sampling's.

    copies: as in speculative_greedy_stream."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    stats = stats if stats is not None else Stats()
    key = mx.random.key(seed)
    logits, pending = feed(model, head, prompt, cache, head_cache, pending, chunk)
    key, k = mx.random.split(key)
    t = draw_candidate(*candidates(logits[:, -1], sampling), k)[:, None]
    dense = not (sampling.top_k and sampling.top_k < logits.shape[-1])
    shortlist = _Shortlist(head, allowed=not dense)  # the dense step needs a guess probability for every token

    def next_keys():
        nonlocal key
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        return mx.random.split(k_draft, depth), k_check, k_bonus

    def round_(t, pending_h, pending_ids, keys, send=False):
        """Draw depth chained guesses, check [t, guesses] in one call, accept or resample each: built, not run
        (send: the guesses are)."""
        k_draft, *k_check = keys
        qs = []

        def pick(scores, ids, i):
            q_idx, q = candidates(scores, sampling)
            if ids is not None:
                q_idx = ids[q_idx]
            qs.append((q_idx, q))
            return draw_candidate(q_idx, q, k_draft[i])[:, None]

        d = _chained_guesses(head, head_cache, pending_ids, pending_h, depth, pick, shortlist)
        tokens = mx.concatenate([t, d], axis=1)
        if send:
            mx.async_eval(tokens)
        q_idx = mx.stack([a for a, _ in qs], axis=1)  # (1, depth, m)
        q = mx.stack([b for _, b in qs], axis=1)
        return check(tokens, d, None if dense else q_idx, q, k_check, on("block-verify") and depth > 1)

    def copy_round(ids, keys):
        """A copied token is a guess drawn with probability 1; as a block, such guesses are kept no more often."""
        d = mx.array([ids[1:]], dtype=mx.uint32)
        return check(mx.array([ids], dtype=mx.int32), d, d[..., None], mx.ones((*d.shape, 1)), keys[1:])

    def check(tokens, d, q_idx, q, keys, block=False):
        """Check guesses d (1, W) in tokens, [t, d]; each was drawn from q over the ids q_idx (None: every token)."""
        k_check, k_bonus = keys
        W = d.shape[1]
        logits, hidden = model.forward(tokens, cache, keep_steps=True, with_hidden=True)
        p_idx, p = candidates(logits, sampling)  # (1, W + 1, n)
        if block:
            accepted, nexts = accept_block(p_idx, p, q_idx, q, d, k_check)
        else:
            if q_idx is None:
                accepted, replacement = accept_or_resample(p[:, :W], q, d, k_check)
            else:
                accepted, replacement = accept_or_resample_candidates(p_idx[:, :W], p[:, :W], q_idx, q, d, k_check)
            bonus = draw_candidate(p_idx[:, W], p[:, W], k_bonus)
            nexts = mx.concatenate([replacement, bonus[:, None]], axis=1)  # (1, W + 1)
        packet = mx.concatenate([accepted.astype(mx.int32), d.astype(mx.int32), nexts.astype(mx.int32)], axis=1)

        def read():
            row = packet[0].tolist()
            ok, dv, nv = row[:W], row[W : 2 * W], row[2 * W :]
            k = _accepted(ok)
            return k, dv[:k] + [nv[k]]

        return _Round([accepted, d, nexts, packet], tokens, d, nexts, hidden, read)

    yield from _speculate(
        model,
        head,
        cache,
        head_cache,
        round_,
        copy_round,
        next_keys,
        t,
        pending,
        stats,
        n,
        depth,
        shortlist,
        copies,
        on_step,
    )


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
    depth: int = DEPTH,
):
    """n tokens after `prompt` (1, P) by speculative sampling. Returns (tokens, Stats)."""
    stats = Stats()
    stats.tokens = list(
        speculative_sample_stream(model, head, prompt, sampling, cache, head_cache, chunk, seed, stats, n, depth=depth)
    )
    return stats.tokens, stats
