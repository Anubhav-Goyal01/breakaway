"""Short calls that check guessed tokens (speculative decoding): with
exact_short_calls, a call of S tokens gives every token exactly what one-token
calls give, and keep(cache, n) leaves the cache exactly where n one-token calls
would. Bit for bit, so nothing hides behind rounding."""

import json
import os
from pathlib import Path

import mlx.core as mx
import pytest

from breakaway.engine import prefill

from .reference import DATA


@pytest.fixture(scope="module")
def exact(qwen4_with):
    return qwen4_with(exact_short_calls=True)


@pytest.fixture(scope="module")
def ids():
    return json.loads((DATA / "eval_ids.json").read_text())


def _cache_at(model, ids, start):
    cache = model.make_cache(4096)
    mx.eval(prefill(model, mx.array(ids[:start])[None], cache))
    return cache


@pytest.mark.parametrize("start", [1500, 2100, 2400, 2401, 2402, 2403])  # below, across and past the budget; every block offset
@pytest.mark.parametrize("S", [2, 4])
def test_short_call_equals_one_token_calls(exact, ids, start, S):
    a = _cache_at(exact, ids, start)
    b = _cache_at(exact, ids, start)
    multi = exact.forward(mx.array([ids[start : start + S]]), a)
    single = mx.concatenate([exact.forward(mx.array([[t]]), b) for t in ids[start : start + S]], axis=1)
    mx.eval(multi, single)
    assert mx.array_equal(multi, single).item()
    for x, y in zip(a.arrays(), b.arrays()):
        assert mx.array_equal(x, y).item()


@pytest.mark.parametrize("start", [1500, 2400, 2403])
@pytest.mark.parametrize("S,n", [(2, 1), (4, 1), (4, 3), (4, 4)])
def test_keep_equals_one_token_calls(exact, ids, start, S, n):
    """Check S tokens, keep the first n: recurrent state, position and the next
    call's logits equal n one-token calls."""
    a = _cache_at(exact, ids, start)
    b = _cache_at(exact, ids, start)
    mx.eval(exact.forward(mx.array([ids[start : start + S]]), a, keep_steps=True))
    exact.keep(a, n)
    for t in ids[start : start + n]:
        mx.eval(exact.forward(mx.array([[t]]), b))
    assert a.position == b.position == start + n
    for x, y in zip(a.kept_arrays(), b.kept_arrays()):
        assert mx.array_equal(x, y).item()
    nxt = ids[start + n]
    x, y = exact.forward(mx.array([[nxt]]), a), exact.forward(mx.array([[nxt]]), b)
    assert mx.array_equal(x, y).item()


@pytest.fixture(scope="module")
def mtp_head(exact):
    path = os.environ.get("BREAKAWAY_QWEN4_MTP")
    if not path:
        pytest.skip("set BREAKAWAY_QWEN4_MTP to Qwen's mtp.* tensors (safetensors file or directory)")
    from breakaway.models.qwen4.mtp import load_mtp

    return load_mtp(exact, Path(path), bits=4)


@pytest.mark.parametrize("text", ["eval_ids.json", "long_eval_ids.json"])
def test_speculative_greedy_equals_greedy(exact, mtp_head, text):
    """With exact short calls, speculative decoding emits plain greedy's tokens,
    whatever the head guesses: accepted rounds and rejected ones (keep)."""
    from breakaway.speculative import greedy, speculative_greedy

    prompt = mx.array(json.loads((DATA / text).read_text())[:2116])[None]
    plain = greedy(exact, prompt, 96, exact.make_cache(8192))
    spec, stats = speculative_greedy(exact, mtp_head, prompt, 96, exact.make_cache(8192))
    assert stats.rounds > stats.accepted > 0  # both kinds of round happened
    assert spec == plain


@pytest.fixture(scope="module")
def batched_head(pair):
    path = os.environ.get("BREAKAWAY_QWEN4_MTP")
    if not path:
        pytest.skip("set BREAKAWAY_QWEN4_MTP to Qwen's mtp.* tensors (safetensors file or directory)")
    from breakaway.models.qwen4.mtp import load_mtp

    return load_mtp(pair[1], Path(path), bits=4)


@pytest.mark.parametrize("text", ["eval_ids.json", "long_eval_ids.json"])
def test_speculative_greedy_leaves_greedy_only_at_near_ties(pair, batched_head, text):
    """Without exact_short_calls, checking calls round differently from one-token
    calls. Speculative greedy may then leave plain greedy, but only where plain
    greedy's top two logits were within the frozen margin
    (data/guess_check_margin.json)."""
    from breakaway.speculative import greedy, speculative_greedy

    ours = pair[1]
    allowed = json.loads((DATA / "guess_check_margin.json").read_text())["allowed_margin"]
    prompt = mx.array(json.loads((DATA / text).read_text())[:2116])[None]
    plain = greedy(ours, prompt, 128, ours.make_cache(8192))
    spec, _ = speculative_greedy(ours, batched_head, prompt, 128, ours.make_cache(8192))
    i = next((i for i, (a, b) in enumerate(zip(plain, spec)) if a != b), None)
    if i is None:
        return
    # plain greedy's margin at the first token that differs
    cache = ours.make_cache(8192)
    for s in range(0, 2116, 512):
        last = ours.forward(prompt[:, s : s + 512], cache)
    for t in plain[:i]:
        last = ours.forward(mx.array([[t]]), cache)
    top2 = mx.topk(last[0, -1].astype(mx.float32), 2)
    margin = (top2.max() - top2.min()).item()
    print(f"\n{text}: first difference at token {i}, plain margin {margin:.4f} (allowed {allowed})")
    assert margin <= allowed
