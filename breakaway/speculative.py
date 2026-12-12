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


@dataclass(frozen=True)
class Sampling:
    """How tokens are drawn: temperature, then the top_k most likely, then the
    smallest set of those holding top_p of the probability. Qwen4's checkpoint
    recommends temperature 1.0, top_k 20, top_p 0.95 (generation_config.json)."""

    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95


def probabilities(logits: mx.array, s: Sampling) -> mx.array:
    """The distribution tokens are drawn from, float32 (..., vocab)."""
    x = logits.astype(mx.float32) / s.temperature
    if s.top_k and s.top_k < x.shape[-1]:
        kth = mx.sort(x, axis=-1)[..., -s.top_k][..., None]
        x = mx.where(x < kth, -mx.inf, x)
    p = mx.softmax(x, axis=-1)
    if s.top_p < 1.0:
        order = mx.argsort(-p, axis=-1)
        sorted_p = mx.take_along_axis(p, order, axis=-1)
        before = mx.cumsum(sorted_p, axis=-1) - sorted_p  # mass of the tokens ahead of each
        keep_sorted = before < s.top_p
        keep = mx.put_along_axis(mx.zeros(p.shape, dtype=mx.bool_), order, keep_sorted, axis=-1)
        p = mx.where(keep, p, 0)
        p = p / p.sum(axis=-1, keepdims=True)
    return p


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


@dataclass
class Stats:
    rounds: int = 0
    accepted: int = 0  # rounds whose guess matched
    tokens: list = field(default_factory=list)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.rounds if self.rounds else 0.0


def greedy(model, prompt: mx.array, n: int, cache=None, chunk: int = 512) -> list[int]:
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


def speculative_greedy(model, head, prompt: mx.array, n: int, cache=None, head_cache=None, chunk: int = 512):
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
    pending_h, pending_ids = hidden[:, -1:], t  # head rows not written yet
    stats = Stats()
    out = [t.item()]
    while len(out) < n:
        d = mx.argmax(head.forward(pending_ids, head_cache, inputs=(pending_h,))[:, -1], axis=-1)[:, None]
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        picks = mx.argmax(logits, axis=-1)  # (1, 2): after t, after d
        d_val, (a0, a1) = d.item(), picks[0].tolist()  # the one wait per round
        stats.rounds += 1
        if a0 == d_val:
            stats.accepted += 1
            out += [d_val, a1]
            t = picks[:, 1:]
            pending_h, pending_ids = hidden, mx.concatenate([d, t], axis=1)
        else:
            model.keep(cache, 1)
            out.append(a0)
            t = picks[:, :1]
            pending_h, pending_ids = hidden[:, :1], t
    stats.tokens = out[:n]
    return stats.tokens, stats


def sample(model, prompt: mx.array, n: int, sampling: Sampling = Sampling(), cache=None, chunk: int = 512, seed=0):
    """Plain sampling, pipelined: n tokens after `prompt` (1, P)."""
    cache = cache or model.make_cache()
    key = mx.random.key(seed)
    for s in range(0, prompt.shape[1], chunk):
        last = model.forward(prompt[:, s : s + chunk], cache)
        mx.eval(last)
    key, k = mx.random.split(key)
    y = draw(probabilities(last[:, -1], sampling), k)[:, None]
    out = []
    for _ in range(n - 1):
        key, k = mx.random.split(key)
        nxt = draw(probabilities(model.forward(y, cache)[:, -1], sampling), k)[:, None]
        mx.async_eval(nxt)
        out.append(y.item())
        y = nxt
    out.append(y.item())
    return out


def speculative_sample(
    model, head, prompt: mx.array, n: int, sampling: Sampling = Sampling(), cache=None, head_cache=None,
    chunk: int = 512, seed=0,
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
    t = draw(probabilities(logits[:, -1], sampling), k)[:, None]
    pending_h, pending_ids = hidden[:, -1:], t
    stats = Stats()
    out = [t.item()]
    while len(out) < n:
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        q = probabilities(head.forward(pending_ids, head_cache, inputs=(pending_h,))[:, -1], sampling)
        d = draw(q, k_draft)[:, None]
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        p = probabilities(logits, sampling)  # (1, 2, vocab): after t, after d
        accepted, replacement = accept_or_resample(p[:, 0], q, d[:, 0], k_check)
        bonus = draw(p[:, 1], k_bonus)
        ok, d_val, r_val, b_val = accepted.item(), d.item(), replacement.item(), bonus.item()  # one wait per round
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
