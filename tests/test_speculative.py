"""Speculative decoding's sampling math, on small vocabularies: no checkpoint needed."""

import mlx.core as mx
import numpy as np
import pytest

from breakaway.speculative import (
    Sampling,
    _top_p,
    accept_or_resample,
    accept_or_resample_candidates,
    candidates,
    draw_candidate,
    probabilities,
)


def test_accepted_or_resampled_token_is_distributed_as_p():
    """Whatever the draft distribution q, the emitted token (d if accepted, else
    the replacement) follows the main model's distribution p."""
    V, N = 6, 200_000
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(V)).astype(np.float32)
    q = rng.dirichlet(np.ones(V) * 0.3).astype(np.float32)
    P, Q = mx.broadcast_to(mx.array(p), (N, V)), mx.broadcast_to(mx.array(q), (N, V))
    d = mx.random.categorical(mx.log(Q), key=mx.random.key(1))
    accepted, replacement = accept_or_resample(P, Q, d, mx.random.key(2))
    emitted = np.array(mx.where(accepted, d, replacement))
    freq = np.bincount(emitted, minlength=V) / N
    assert np.abs(freq - p).max() < 4 * np.sqrt(p.max() / N) + 1e-3, (freq, p)
    # acceptance is sum(min(p, q)), as the method promises
    assert abs(float(np.array(accepted).mean()) - np.minimum(p, q).sum()) < 0.01


def test_equal_distributions_always_accept():
    p = mx.array([[0.1, 0.6, 0.3]] * 1000)
    d = mx.random.categorical(mx.log(p), key=mx.random.key(3))
    accepted, _ = accept_or_resample(p, p, d, mx.random.key(4))
    assert np.array(accepted).all()


@pytest.mark.parametrize("top_k,top_p,expect", [(0, 1.0, 5), (3, 1.0, 3), (0, 0.5, 2), (3, 0.5, 2)])
def test_probabilities_keep_top_k_then_top_p(top_k, top_p, expect):
    logits = mx.log(mx.array([[0.05, 0.4, 0.1, 0.3, 0.15]]))
    p = probabilities(logits, Sampling(temperature=1.0, top_k=top_k, top_p=top_p))
    assert int((np.array(p) > 0).sum()) == expect
    assert abs(float(p.sum()) - 1) < 1e-6


@pytest.mark.parametrize("V", [4096, 248320])
def test_candidates_equal_a_full_sort_bit_for_bit(V):
    """Candidates found block by block equal the top of the whole vocabulary sorted by value
    then id, bit for bit, ties included (bf16 logits tie often): the same key draws the same token."""

    def full_sort(logits, s):
        x = logits.astype(mx.float32) / s.temperature
        x = mx.where(x < mx.sort(x, axis=-1)[..., -s.top_k][..., None], -mx.inf, x)
        p = mx.softmax(x, axis=-1)
        order = mx.argsort(-p, axis=-1)
        sp = mx.take_along_axis(p, order, axis=-1)
        keep = mx.put_along_axis(
            mx.zeros(p.shape, dtype=mx.bool_), order, mx.cumsum(sp, axis=-1) - sp < s.top_p, axis=-1
        )
        p = mx.where(keep, p, 0)
        return p / p.sum(axis=-1, keepdims=True)

    mx.random.seed(0)
    ties = 0
    for top_p in (1.0, 0.95, 0.5):
        s = Sampling(temperature=1.0, top_k=20, top_p=top_p)
        x = (mx.random.normal((4, 2, V)) * 4).astype(mx.bfloat16)  # coarse values: ties at the 20th
        x32 = np.array(x.astype(mx.float32)).reshape(-1, V)
        ref = np.stack([np.lexsort((np.arange(V), -row))[:40] for row in x32]).reshape(4, 2, 40)
        kth = mx.sort(x.astype(mx.float32), axis=-1)[..., -20:-19]
        ties += int(((x.astype(mx.float32) >= kth).sum(axis=-1) > 20).sum().item())
        idx, p = candidates(x, s)
        ref_cand = mx.take_along_axis(x.astype(mx.float32), mx.array(ref), axis=-1)
        ref_p = _top_p(mx.softmax(mx.where(ref_cand < kth, -mx.inf, ref_cand), axis=-1), top_p)
        support = np.array(ref_cand >= kth)  # below the k-th value the pool's ids may differ; their p is 0
        assert np.array_equal(np.array(idx)[support], ref[support])
        assert np.array_equal(np.array(p), np.array(ref_p))
        assert mx.allclose(probabilities(x, s), full_sort(x, s), atol=1e-6)
        for key in range(8):
            k = mx.random.key(key)
            assert np.array_equal(
                np.array(draw_candidate(idx, p, k)), np.array(draw_candidate(mx.array(ref), ref_p, k))
            )
    assert ties > 0  # the case this test is for happened


def test_accept_or_resample_on_candidates_is_distributed_as_p():
    """The candidate form, with p and q on different, partly overlapping token sets in no order.
    Emitted tokens still follow p, and acceptance is sum(min(p, q))."""
    V, N = 12, 200_000
    rng = np.random.default_rng(1)
    p_ids, q_ids = np.array([7, 2, 9, 4, 11, 0]), np.array([4, 3, 7, 10, 2, 5, 8])  # overlap: 7, 2, 4
    p = rng.dirichlet(np.ones(len(p_ids))).astype(np.float32)
    q = rng.dirichlet(np.ones(len(q_ids)) * 0.5).astype(np.float32)
    bc = lambda a: mx.broadcast_to(mx.array(a), (N, len(a)))
    P_ids, P, Q_ids, Q = bc(p_ids), bc(p), bc(q_ids), bc(q)
    d = mx.take_along_axis(Q_ids, mx.random.categorical(mx.log(Q), key=mx.random.key(1))[:, None], axis=-1)[:, 0]
    accepted, replacement = accept_or_resample_candidates(P_ids, P, Q_ids, Q, d, mx.random.key(2))
    emitted = np.array(mx.where(accepted, d, replacement))
    dense_p = np.zeros(V, np.float32)
    dense_p[p_ids] = p
    dense_q = np.zeros(V, np.float32)
    dense_q[q_ids] = q
    freq = np.bincount(emitted, minlength=V) / N
    assert np.abs(freq - dense_p).max() < 4 * np.sqrt(dense_p.max() / N) + 1e-3, (freq, dense_p)
    assert abs(float(np.array(accepted).mean()) - np.minimum(dense_p, dense_q).sum()) < 0.01


def test_speculative_sample_without_top_k_uses_the_dense_step(monkeypatch):
    """top_k=0: candidates are the whole vocabulary, so the round must not match ids
    pairwise (vocab x vocab). A stub model and head with a small vocabulary."""
    import breakaway.speculative as sp

    def refuse(*args, **kwargs):
        raise AssertionError("pairwise candidate step used without top_k")

    monkeypatch.setattr(sp, "accept_or_resample_candidates", refuse)

    m, h = _Counting(), _Counting()
    tokens, stats = sp.speculative_sample(
        m, h, mx.array([[1, 2, 3]]), 6, Sampling(1.0, 0, 1.0), m.make_cache(), h.make_cache()
    )
    assert len(tokens) == 6


class _CountingCache:
    max_len = 64

    def __init__(self):
        self.position, self.pending, self.restores = 0, None, []

    def arrays(self):
        return []

    def set_arrays(self, arrays):
        pass


class _Counting:
    """Each row picks its token + 1, so the head always guesses what the model picks."""

    def make_cache(self, max_len=None):
        return _CountingCache()

    def forward(self, ids, cache, keep_steps=False, with_hidden=False, inputs=(), last_logits=False):
        if keep_steps:
            cache.pending = cache.position
        cache.position += ids.shape[1]
        logits = 10 * (((ids + 1) % 11)[..., None] == mx.arange(11)).astype(mx.float32)
        if last_logits:
            logits = logits[:, -1:]
        return (logits, mx.zeros((1, ids.shape[1], 4))) if with_hidden else logits

    def keep(self, cache, n):
        cache.position, cache.pending = cache.pending + n, None


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("n, close", [(n, False) for n in range(1, 9)] + [(n, True) for n in range(1, 9)])
def test_the_head_has_a_row_for_every_kept_token_but_the_last(depth, n, close):
    """Stopped after n tokens or closed after them, the head's cache is one row behind the model's: the last row
    waits as the pending one, paired with the next token."""
    import breakaway.speculative as sp

    m, h = _Counting(), _Counting()
    cache, head_cache = m.make_cache(), h.make_cache()
    stream = sp.speculative_greedy_stream(
        m, h, mx.array([[1, 2, 3]]), cache, head_cache, n=None if close else n, depth=depth
    )
    tokens = [next(stream) for _ in range(n)] if close else list(stream)
    stream.close()
    assert tokens == [(4 + i) % 11 for i in range(n)]
    assert cache.position == 3 + n - 1
    assert head_cache.position == cache.position - 1


def test_the_first_round_runs_without_copying_the_cache():
    """A rollback mark holds the cache's arrays, and MLX copies an array it writes while another reference holds
    it. The first round must not run while one is held: at 64K rows that copy was 1.6 GiB."""
    import breakaway.speculative as sp
    from breakaway.models.qwen4 import Options, build
    from breakaway.models.qwen4.config import Qwen4Config
    from breakaway.models.qwen4.mtp import Qwen4MTP

    from .test_ngram import _TINY_DEFAULTS

    c = Qwen4Config(**{**_TINY_DEFAULTS, "layer_types": ("full_attention",) * 2, "ple_layer_ids": ()})
    m = build(c, Options(use_kernels=False))
    h = Qwen4MTP(m)
    cache, head_cache = m.make_cache(65536), h.make_cache(65536)
    m.grow(cache, 65536)
    prompt = mx.random.randint(0, c.vocab_size, (1, 256))
    _, pending = sp.feed(m, h, prompt[:, :-1], cache, head_cache)
    mx.eval(pending, cache.arrays(), head_cache.arrays())
    size = sum(a.nbytes for a in cache.arrays())
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    stream = sp.speculative_greedy_stream(m, h, prompt[:, -1:], cache, head_cache, n=8, pending=pending)
    assert len(list(stream)) == 8
    assert mx.get_peak_memory() - before < size / 2
