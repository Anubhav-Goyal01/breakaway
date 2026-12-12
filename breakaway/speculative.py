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

    @property
    def acceptance(self) -> float:
        return self.accepted / self.rounds if self.rounds else 0.0


def greedy(model, prompt: mx.array, n: int, cache=None, chunk: int = PREFILL_CHUNK) -> list[int]:
    """Plain greedy decoding, pipelined (the next step is queued before waiting):
    n tokens after `prompt` (1, P)."""
    cache = cache or model.make_cache()
    last = None
    for s in range(0, prompt.shape[1], chunk):
        last = model.forward(prompt[:, s : s + chunk], cache)
        mx.eval(last)
    y = mx.argmax(last[:, -1], axis=-1)[:, None]
    out = []
    for _ in range(n - 1):
        nxt = mx.argmax(model.forward(y, cache)[:, -1], axis=-1)[:, None]
        mx.async_eval(nxt)
        out.append(y.item())
        y = nxt
    out.append(y.item())
    return out


def _mark(cache):
    """What a rollback needs: the cache's arrays (references, not copies), position
    and pending kept steps."""
    return cache.arrays(), cache.position, cache.pending


def _back(cache, mark) -> None:
    arrays, cache.position, cache.pending = mark
    cache.set_arrays(arrays)


def speculative_greedy(model, head, prompt: mx.array, n: int, cache=None, head_cache=None, chunk: int = PREFILL_CHUNK):
    """n tokens after `prompt` (1, P) by greedy speculative decoding. Returns
    (tokens, Stats)."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    P = prompt.shape[1]
    # Prompt: the main model's hidden states feed the head's rows 0..P-2.
    for s in range(0, P, chunk):
        logits, hidden = model.forward(prompt[:, s : s + chunk], cache, with_hidden=True)
        rows = min(s + chunk, P - 1) - s  # row p needs token p + 1
        if rows > 0:
            mx.eval(head.forward(prompt[:, s + 1 : s + 1 + rows], head_cache, inputs=(hidden[:, :rows],)))
        mx.eval(logits, hidden)
    t = mx.argmax(logits[:, -1], axis=-1)[:, None]
    stats = Stats()
    out = [t.item()]

    def round_(t, pending_h, pending_ids):
        """Guess one token, then check [t, guess] in one call: built, not evaluated."""
        d = mx.argmax(head.forward(pending_ids, head_cache, inputs=(pending_h,))[:, -1], axis=-1)[:, None]
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        return d, mx.argmax(logits, axis=-1), hidden  # picks (1, 2): after t, after d

    # Pipelined: while the GPU runs a round, the host builds the round that follows
    # if the guess is accepted (most rounds); on a reject it rolls both caches back
    # and builds the other one. The host waits once per round.
    cur = round_(t, hidden[:, -1:], t)  # the head's pending row: the prompt's last
    mx.async_eval(cur[:2])
    while len(out) < n:
        d, picks, hidden = cur
        nxt = None
        if len(out) + 2 < n:
            mark = _mark(cache), _mark(head_cache)
            t2 = picks[:, 1:]
            nxt = round_(t2, hidden, mx.concatenate([d, t2], axis=1))
        mx.eval(d, picks)  # the one wait per round
        d_val, (a0, a1) = d.item(), picks[0].tolist()
        stats.rounds += 1
        if a0 == d_val:
            stats.accepted += 1
            out += [d_val, a1]
            if nxt is None:
                break
            mark = None  # no rollback: drop the second reference to every cache array
            cur = nxt
        else:
            out.append(a0)
            if nxt is not None:
                _back(cache, mark[0])
                _back(head_cache, mark[1])
            if len(out) >= n:
                break
            model.keep(cache, 1)
            t1 = picks[:, :1]
            cur = round_(t1, hidden[:, :1], t1)
        mx.async_eval(cur[:2])
    stats.tokens = out[:n]
    return stats.tokens, stats


def sample(model, prompt: mx.array, n: int, sampling: Sampling = Sampling(), cache=None, chunk: int = PREFILL_CHUNK, seed=0):
    """Plain sampling, pipelined: n tokens after `prompt` (1, P)."""
    cache = cache or model.make_cache()
    key = mx.random.key(seed)
    for s in range(0, prompt.shape[1], chunk):
        last = model.forward(prompt[:, s : s + chunk], cache)
        mx.eval(last)
    key, k = mx.random.split(key)
    y = draw_candidate(*candidates(last[:, -1], sampling), k)[:, None]
    out = []
    for _ in range(n - 1):
        key, k = mx.random.split(key)
        nxt = draw_candidate(*candidates(model.forward(y, cache)[:, -1], sampling), k)[:, None]
        mx.async_eval(nxt)
        out.append(y.item())
        y = nxt
    out.append(y.item())
    return out


def speculative_sample(
    model, head, prompt: mx.array, n: int, sampling: Sampling = Sampling(), cache=None, head_cache=None,
    chunk: int = PREFILL_CHUNK, seed=0,
):
    """n tokens after `prompt` (1, P) by speculative sampling with one guess per
    round: each emitted token is distributed exactly as plain sampling's. The head
    proposes d ~ q; the main model's two-token call gives p after t and after d;
    accept_or_resample decides; on acceptance a bonus token is drawn from p after d.
    Returns (tokens, Stats)."""
    cache = cache or model.make_cache()
    head_cache = head_cache or head.make_cache(cache.max_len)
    key = mx.random.key(seed)
    P = prompt.shape[1]
    for s in range(0, P, chunk):
        logits, hidden = model.forward(prompt[:, s : s + chunk], cache, with_hidden=True)
        rows = min(s + chunk, P - 1) - s
        if rows > 0:
            mx.eval(head.forward(prompt[:, s + 1 : s + 1 + rows], head_cache, inputs=(hidden[:, :rows],)))
        mx.eval(logits, hidden)
    key, k = mx.random.split(key)
    t = draw_candidate(*candidates(logits[:, -1], sampling), k)[:, None]
    pending_h, pending_ids = hidden[:, -1:], t
    stats = Stats()
    out = [t.item()]
    while len(out) < n:
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        q_idx, q = candidates(head.forward(pending_ids, head_cache, inputs=(pending_h,))[:, -1], sampling)
        d = draw_candidate(q_idx, q, k_draft)[:, None]
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        p_idx, p = candidates(logits, sampling)  # (1, 2, n): after t, after d
        if sampling.top_k and sampling.top_k < logits.shape[-1]:
            accepted, replacement = accept_or_resample_candidates(p_idx[:, 0], p[:, 0], q_idx, q, d[:, 0], k_check)
        else:  # candidates span the vocabulary: matching ids pairwise would be vocab x vocab
            accepted, replacement = accept_or_resample(p[:, 0], q, d[:, 0], k_check)
        bonus = draw_candidate(p_idx[:, 1], p[:, 1], k_bonus)
        mx.eval(accepted, d, replacement, bonus)  # the one wait per round (each .item() alone evaluates its own graph)
        ok, d_val, r_val, b_val = accepted.item(), d.item(), replacement.item(), bonus.item()
        stats.rounds += 1
        if ok:
            stats.accepted += 1
            out += [d_val, b_val]
            t = bonus[:, None]
            pending_h, pending_ids = hidden, mx.concatenate([d, t], axis=1)
        else:
            model.keep(cache, 1)
            out.append(r_val)
            t = replacement[:, None]
            pending_h, pending_ids = hidden[:, :1], t
    stats.tokens = out[:n]
    return stats.tokens, stats
