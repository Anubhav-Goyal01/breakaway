"""Speculative decoding's sampling math, on small vocabularies: no checkpoint needed."""

import mlx.core as mx
import numpy as np
import pytest

from breakaway.speculative import Sampling, accept_or_resample, probabilities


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
