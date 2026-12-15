"""Speculative decoding's sampling math, on small vocabularies: no checkpoint needed."""

import mlx.core as mx
import numpy as np
import pytest

from breakaway.speculative import Sampling, accept_or_resample, accept_or_resample_candidates, probabilities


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


def test_probabilities_match_a_full_sort_with_ties():
    """The pooled top-k equals masking the whole vocabulary at the k-th value,
    ties included (bf16 logits tie often)."""
    def full_sort(logits, s):
        x = logits.astype(mx.float32) / s.temperature
        x = mx.where(x < mx.sort(x, axis=-1)[..., -s.top_k][..., None], -mx.inf, x)
        p = mx.softmax(x, axis=-1)
        order = mx.argsort(-p, axis=-1)
        sp = mx.take_along_axis(p, order, axis=-1)
        keep = mx.put_along_axis(mx.zeros(p.shape, dtype=mx.bool_), order, mx.cumsum(sp, axis=-1) - sp < s.top_p, axis=-1)
        p = mx.where(keep, p, 0)
        return p / p.sum(axis=-1, keepdims=True)

    mx.random.seed(0)
    ties = 0
    for top_p in (1.0, 0.95, 0.5):
        s = Sampling(temperature=1.0, top_k=20, top_p=top_p)
        x = (mx.random.normal((8, 2, 4096)) * 4).astype(mx.bfloat16)  # coarse values: ties at the 20th
        kth = mx.sort(x.astype(mx.float32), axis=-1)[..., -20:-19]
        ties += int(((x.astype(mx.float32) >= kth).sum(axis=-1) > 20).sum().item())
        assert mx.allclose(probabilities(x, s), full_sort(x, s), atol=1e-6)
    assert ties > 0  # the case this test is for happened


def test_accept_or_resample_on_candidates_is_distributed_as_p():
    """The candidate form: p and q on different, partly overlapping token sets, in
    no particular order. Emitted tokens still follow p; acceptance is sum(min(p, q))."""
    V, N = 12, 200_000
    rng = np.random.default_rng(1)
    p_ids, q_ids = np.array([7, 2, 9, 4, 11, 0]), np.array([4, 3, 7, 10, 2, 5, 8])  # overlap: 7, 2, 4
    p = rng.dirichlet(np.ones(len(p_ids))).astype(np.float32)
    q = rng.dirichlet(np.ones(len(q_ids)) * 0.5).astype(np.float32)
    bc = lambda a: mx.broadcast_to(mx.array(a), (N, len(a)))  # noqa: E731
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

    class Cache:
        max_len = 64
        position, pending = 0, None

        def arrays(self):
            return []

        def set_arrays(self, arrays):
            pass

    class Stub:
        def make_cache(self, max_len=None):
            return Cache()

        def forward(self, ids, cache, keep_steps=False, with_hidden=False, inputs=(), last_logits=False):
            logits = mx.broadcast_to(mx.arange(7, dtype=mx.float32), (1, ids.shape[1], 7))
            return (logits, mx.zeros((1, ids.shape[1], 4))) if with_hidden else logits

        def keep(self, cache, n):
            pass

    m, h = Stub(), Stub()
    tokens, stats = sp.speculative_sample(m, h, mx.array([[1, 2, 3]]), 6, Sampling(1.0, 0, 1.0), m.make_cache(), h.make_cache())
    assert len(tokens) == 6


def test_switching_one_way_when_plain_has_no_check():
    """When losing() first says so, the speculative stream is closed and the plain
    one continues from its last token, for the rest of n; with no regained check
    it runs to the end, never asked again."""
    from breakaway import speculative as sp

    stats = sp.Stats()
    closed, asked = [], []

    def spec():
        try:
            for r in range(1, 100):
                stats.rounds += 1
                yield 1000 + r
        finally:
            closed.append(True)

    def plain(last, done):
        assert last == got[-1] and done == len(got)
        return iter(range(done, 40))

    def losing():
        asked.append(True)
        return len(asked) == 28

    got = []
    for t in sp.switching(spec(), losing, lambda last, k: (plain(last, k), None), stats=stats):
        got.append(t)
    assert closed and stats.fell_back_at == 28 and len(asked) == 28
    assert got[:28] == [1000 + r for r in range(1, 29)] and got[28:] == list(range(28, 40))


def test_switching_goes_back_and_forth_up_to_the_limit():
    """switching: spec until losing(), plain until regained(), spec again; each
    switch passes on the last token and the count so far; after `limit` switches
    the stream runs to the end, never asked again."""
    from breakaway import speculative as sp

    stats = sp.Stats()
    calls, closed = [], []

    def stream(base, total):
        def gen():
            try:
                for i in range(total):
                    stats.rounds += 1
                    yield base + i
            finally:
                closed.append(base)
        return gen()

    def every(k):  # a check that says yes every k-th time it is asked
        asked = []
        return lambda: asked.append(1) or len(asked) % k == 0

    def to_plain(last, done):
        calls.append(("plain", last, done))
        return stream(2000 + done, 100), every(5)

    def to_spec(last, done):
        calls.append(("spec", last, done))
        return stream(1000 + done, 100), every(4)

    got = list(sp.switching(stream(1000, 100), every(4), to_plain, to_spec, stats, limit=3))
    assert calls == [("plain", 1003, 4), ("spec", 2008, 9), ("plain", 1012, 13)]
    assert got[:4] == [1000, 1001, 1002, 1003] and got[4:9] == list(range(2004, 2009))
    assert got[9:13] == list(range(1009, 1013)) and got[13:] == list(range(2013, 2113))
    assert stats.fell_back_at == 4 and [k for _, k in stats.switches] == [4, 9, 13]
    assert closed == [1000, 2004, 1009, 2013]


def test_round_gain_reads_acceptance_not_the_clock():
    """round_gain: (1 + a) / (r0 + (1 - a) * p). Slowing every round alike (the
    GPU clocked down after an idle) or one round by 2 s (a stall) leaves it alone."""
    from breakaway.speculative import round_gain

    def log(times, oks):
        t, out = 0.0, [(0.0, True)]
        for dt, ok in zip(times, oks):
            t += dt
            out.append((t, ok))
        return out

    oks = [i % 10 != 9 for i in range(64)]  # 6 rejected: a = 58 / 64
    # after an acceptance 20 ms, after a rejection 24 ms; r0 1.6: a plain step 12.5 ms, p 0.32
    times = [0.024 if not prev else 0.020 for prev in [True] + oks[:-1]]
    a = 58 / 64
    want = (1 + a) / (1.6 + (1 - a) * 0.32)
    assert abs(round_gain(log(times, oks), 1.6) - want) < 1e-9
    assert abs(round_gain(log([t * 1.3 for t in times], oks), 1.6) - want) < 1e-9
    stalled = list(times)
    stalled[30] += 2.0
    assert abs(round_gain(log(stalled, oks), 1.6) - want) < 1e-9
    half = [i % 2 == 0 for i in range(64)]  # a = 0.5: below break-even at r0 1.6
    assert round_gain(log([0.02] * 64, half), 1.6) < 1
    assert abs(round_gain(log([0.02] * 64, [False] * 64), 1.6) - 1 / 1.6) < 1e-9
