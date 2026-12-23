"""Short calls that check guessed tokens (speculative decoding): with
exact_short_calls, a call of S tokens gives every token exactly what one-token
calls give, and keep(cache, n) leaves the cache exactly where n one-token calls
would. Bit for bit, so nothing hides behind rounding."""

import json

import mlx.core as mx
import pytest

from breakaway.engine import prefill

from .conftest import kept_arrays
from .reference import DATA, eval_ids, floor_dir


@pytest.fixture(scope="module")
def exact(qwen4_with):
    """Stacked, as the served model runs (conftest.qwen4_with)."""
    model = qwen4_with(exact_short_calls=True)
    mlp = model.model.layers[0].mlp
    assert "_gate_up" in mlp.switch_mlp.__dict__ and "_shared_in" in mlp.__dict__
    return model


def test_an_instance_on_shared_weights_runs_every_stack(exact, qwen4):
    """The exact-mode instance holds every stack the served model holds, so the tests run the served paths."""
    from .conftest import assert_same_stacks, layer_stacks

    assert_same_stacks(exact, qwen4)
    kinds = {
        (type(src).__name__, attr)
        for layer in qwen4.model.layers
        for src, attr in layer_stacks(layer)
        if attr in src.__dict__
    }
    assert ("Attention", "_in") in kinds and ("GatedDeltaNet", "_in") in kinds, kinds


@pytest.fixture(scope="module")
def ids():
    return eval_ids()


def _cache_at(model, ids, start):
    cache = model.make_cache(4096)
    mx.eval(prefill(model, mx.array(ids[:start])[None], cache))
    return cache


@pytest.mark.parametrize(
    "start", [1500, 2100, 2400, 2401, 2402, 2403]
)  # below, across and past the budget; every block offset
@pytest.mark.parametrize("S", [2, 4])
def test_short_call_equals_one_token_calls(exact, ids, start, S):
    a = _cache_at(exact, ids, start)
    b = _cache_at(exact, ids, start)
    multi = exact.forward(mx.array([ids[start : start + S]]), a)
    single = mx.concatenate([exact.forward(mx.array([[t]]), b) for t in ids[start : start + S]], axis=1)
    mx.eval(multi, single)
    assert mx.array_equal(multi, single).item()
    for (_, name), x, y in zip(a._all, a.arrays(), b.arrays(), strict=True):
        if name == "block_keys":  # an open block's row is written by some paths only, and never read
            x, y = x[:, : a.position // 4], y[:, : a.position // 4]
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
    for x, y in zip(kept_arrays(a), kept_arrays(b), strict=True):
        assert mx.array_equal(x, y).item()
    nxt = ids[start + n]
    x, y = exact.forward(mx.array([[nxt]]), a), exact.forward(mx.array([[nxt]]), b)
    assert mx.array_equal(x, y).item()


@pytest.fixture(scope="module")
def mtp_head(exact, mtp_path):
    from breakaway.models.qwen4.mtp import load_mtp

    return load_mtp(exact, mtp_path, bits=4)


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("start", [1500, 2400, 2401, 2402, 2403])  # below and past the budget; every block offset
def test_a_token_kept_beside_the_cache_scores_as_a_written_one(exact, mtp_head, ids, monkeypatch, start, compiled):
    """rows_beside: the same logits and hidden state bit for bit, and the cache as it was."""
    from dataclasses import replace

    from breakaway.runtime import rows_beside

    monkeypatch.setattr(mtp_head, "options", replace(mtp_head.options, compile_decode=compiled))
    main, cache = exact.make_cache(4096), mtp_head.make_cache(4096)
    _, h = exact.forward(mx.array(ids[: start + 1])[None], main, with_hidden=True)
    mx.eval(mtp_head.forward(mx.array(ids[1 : start + 1])[None], cache, inputs=(h[:, :start],)))
    before = [mx.array(a) for a in cache.arrays()]
    mx.eval(before)
    row = mx.array([[ids[start + 1]]])
    with rows_beside():
        got = mtp_head.forward(row, cache, inputs=(h[:, start:],), with_hidden=True)
    mx.eval(got)
    assert cache.position == start
    assert all(mx.array_equal(a, b).item() for a, b in zip(cache.arrays(), before, strict=True))
    want = mtp_head.forward(row, cache, inputs=(h[:, start:],), with_hidden=True)
    assert all(mx.array_equal(a, b).item() for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("text", ["eval_ids.json", "long_eval_ids.json"])
def test_speculative_greedy_equals_greedy(exact, mtp_head, text, depth):
    """With exact short calls, speculative decoding emits plain greedy's tokens whatever the head
    guesses, over accepted and rejected rounds, one guess a round or several chained."""
    from breakaway.speculative import greedy, speculative_greedy

    prompt = mx.array(json.loads((DATA / text).read_text())[:2116])[None]
    plain = greedy(exact, prompt, 96, exact.make_cache(8192))
    spec, stats = speculative_greedy(exact, mtp_head, prompt, 96, exact.make_cache(8192), depth=depth)
    assert stats.rounds * depth > stats.accepted > 0  # both kinds of round happened
    assert spec == plain


def test_the_head_drafts_with_a_4bit_lm_head_only_when_the_main_one_has_more_bits(exact, mtp_head):
    """load_mtp(draft_lm_head_bits=4) scores guesses with a 4-bit copy of a wider lm_head and
    leaves the main one untouched. On a 4-bit file it uses the main lm_head. The shortlist copies that head's rows."""
    from mlx.utils import tree_flatten

    lm = exact.lm_head
    draft = mtp_head.__dict__.get("_draft_lm_head")
    names = {k for k, _ in tree_flatten(mtp_head.parameters())}
    assert not any("draft" in k or "short" in k for k in names)
    ids, short = mtp_head.draft_ids, mtp_head._short_lm_head
    for name in ("weight", "scales", "biases"):
        assert mx.array_equal(short[name], (draft or lm)[name][ids]).item()
    if lm.bits <= 4:
        assert draft is None
        return
    assert draft is not None and draft.bits == 4 and draft.group_size == 64
    full = mx.dequantize(lm.weight, lm.scales, lm.biases, group_size=lm.group_size, bits=lm.bits)
    for got, want in zip((draft.weight, draft.scales, draft.biases), mx.quantize(full, group_size=64, bits=4)):
        assert mx.array_equal(got, want).item()
    assert lm.bits > 4 and exact.lm_head is lm


@pytest.fixture(scope="module")
def batched_head(qwen4, mtp_path):
    from breakaway.models.qwen4.mtp import load_mtp

    return load_mtp(qwen4, mtp_path, bits=4)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("text", ["eval_ids.json", "long_eval_ids.json"])
def test_speculative_greedy_leaves_greedy_only_at_near_ties(qwen4, batched_head, text, qwen4_path, depth):
    """Without exact_short_calls, speculative greedy may leave plain greedy only where greedy's
    top two logits were within the frozen margin (data/guess_check_margin.json)."""
    from breakaway.speculative import greedy, speculative_greedy

    ours = qwen4
    allowed = json.loads((floor_dir(qwen4_path) / "guess_check_margin.json").read_text())["allowed_margin"]
    prompt = mx.array(json.loads((DATA / text).read_text())[:2116])[None]
    plain = greedy(ours, prompt, 128, ours.make_cache(8192))
    spec, _ = speculative_greedy(ours, batched_head, prompt, 128, ours.make_cache(8192), depth=depth)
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


@pytest.mark.parametrize("S", [2, 3])
def test_checking_calls_flip_only_within_margin(qwen4, qwen4_path, S):
    """Without exact_short_calls, wherever the top token of a checking call of S tokens differs from
    the one-token call's, the one-token top-1 minus top-2 logit must be within the frozen margin."""
    spec = json.loads((floor_dir(qwen4_path) / "guess_check_margin.json").read_text())
    ids = eval_ids("long_eval_ids.json")
    flipped = []
    for start, n in spec["windows"]:
        a, b = qwen4.make_cache(), qwen4.make_cache()
        for c in (a, b):
            mx.eval(prefill(qwen4, mx.array(ids[:start])[None], c))
        for p in range(start, start + n, S):
            call = ids[p : min(p + S, start + n)]
            va = qwen4.forward(mx.array([call]), a, keep_steps=True)[0].astype(mx.float32)
            vb = mx.concatenate([qwen4.forward(mx.array([[t]]), b) for t in call], axis=1)[0].astype(mx.float32)
            top2 = mx.topk(vb, 2, axis=-1)
            flip = mx.argmax(va, -1) != mx.argmax(vb, -1)
            margins = (top2.max(-1) - top2.min(-1)).tolist()
            flipped += [(p + i, margins[i]) for i, f in enumerate(flip.tolist()) if f]
        del a, b
        mx.clear_cache()
    worst = max(flipped, key=lambda f: f[1], default=(None, 0.0))
    print(f"\n{len(flipped)} flips; largest margin {worst[1]:.4f} at {worst[0]} (allowed {spec['allowed_margin']})")
    assert worst[1] <= spec["allowed_margin"], worst


def _sample_one_round_at_a_time(model, head, prompt, n, sampling, seed, depth):
    """speculative_sample as a straight loop, each round built after the last one's result is
    read. The reference for the pipelined loop: same keys per round, so the same tokens."""
    from breakaway.speculative import _drop, accept_or_resample_candidates, candidates, draw_candidate

    cache, head_cache = model.make_cache(8192), head.make_cache(8192)
    key = mx.random.key(seed)
    P = prompt.shape[1]
    for s in range(0, P, 2048):
        logits, hidden = model.forward(prompt[:, s : s + 2048], cache, with_hidden=True)
        rows = min(s + 2048, P - 1) - s
        if rows > 0:
            mx.eval(head.forward(prompt[:, s + 1 : s + 1 + rows], head_cache, inputs=(hidden[:, :rows],)))
        mx.eval(logits, hidden)
    key, k = mx.random.split(key)
    t = draw_candidate(*candidates(logits[:, -1], sampling), k)[:, None]
    pending_h, pending_ids, out = hidden[:, -1:], t, [t.item()]
    while len(out) < n:
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        draft_keys = mx.random.split(k_draft, depth)
        h, last, guesses, qs = pending_h, pending_ids, [], []
        for i in range(depth):
            scores, h = head.forward(last, head_cache, inputs=(h,), with_hidden=True)
            h = h[:, -1:]
            qs.append(candidates(scores[:, -1], sampling))
            last = draw_candidate(*qs[-1], draft_keys[i])[:, None]
            guesses.append(last)
        _drop(head_cache, depth - 1)  # the rows of chained guesses
        d = mx.concatenate(guesses, axis=1)
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        p_idx, p = candidates(logits, sampling)
        q_idx, q = (mx.stack(part, axis=1) for part in zip(*qs))
        accepted, replacement = accept_or_resample_candidates(p_idx[:, :depth], p[:, :depth], q_idx, q, d, k_check)
        bonus = draw_candidate(p_idx[:, depth], p[:, depth], k_bonus)
        k = 0
        while k < depth and accepted[0, k].item():
            k += 1
        if k < depth:
            model.keep(cache, k + 1)
        t = replacement[:, k : k + 1] if k < depth else bonus[:, None]
        out += [*d[0].tolist()[:k], t.item()]
        pending_h, pending_ids = hidden[:, : k + 1], mx.concatenate([d[:, :k], t], axis=1) if k else t
    return out[:n]


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("seed", [0, 1])
def test_pipelined_speculative_sample_draws_the_same_tokens(qwen4, batched_head, seed, depth):
    """speculative_sample builds the next round before reading this one's result
    and rolls back on a reject: the same tokens as one round at a time."""
    from breakaway.speculative import Sampling, speculative_sample

    ours = qwen4
    prompt = mx.array(eval_ids()[:2116])[None]
    want = _sample_one_round_at_a_time(ours, batched_head, prompt, 64, Sampling(), seed, depth)
    got, stats = speculative_sample(
        ours,
        batched_head,
        prompt,
        64,
        Sampling(),
        ours.make_cache(8192),
        batched_head.make_cache(8192),
        seed=seed,
        depth=depth,
    )
    assert 0 < stats.accepted < stats.rounds * depth  # guesses accepted and rejected
    assert got == want


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8, 13])
def test_closing_a_speculative_stream_rolls_back_to_the_tokens_yielded(exact, mtp_head, k, depth):
    """Closed after k tokens, speculative_greedy_stream rolls back queued rounds to the prompt
    and first k - 1 tokens. Greedy and speculative decoding from there continue plain greedy."""
    from breakaway.speculative import Stats, greedy, greedy_stream, speculative_greedy_stream

    prompt = mx.array(eval_ids()[:2116])[None]
    plain = greedy(exact, prompt, k + 24, exact.make_cache(8192))
    cache, head_cache, stats = exact.make_cache(8192), mtp_head.make_cache(8192), Stats()
    stream = speculative_greedy_stream(exact, mtp_head, prompt, cache, head_cache, stats=stats, depth=depth)
    got = [next(stream) for _ in range(k)]
    stream.close()
    assert got == plain[:k]
    assert cache.position == prompt.shape[1] + k - 1
    assert head_cache.position == cache.position - 1  # every row but the pending one
    snap = exact.snapshot(cache)
    assert list(greedy_stream(exact, mx.array([[got[-1]]]), cache, n=8)) == plain[k : k + 8]
    exact.restore(cache, snap)
    again = speculative_greedy_stream(
        exact, mtp_head, mx.array([[got[-1]]]), cache, head_cache, n=16, pending=stats.pending, depth=depth
    )
    assert list(again) == plain[k : k + 16]


def _greedy_after(model, ids, n):
    from breakaway.engine import prefill
    from breakaway.speculative import greedy_stream

    cache = model.make_cache(4096)
    prefill(model, mx.array(ids[:-1])[None], cache)
    return list(greedy_stream(model, mx.array(ids[-1:])[None], cache, n=n))


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("depth", [1, 2])
def test_server_path_keeps_the_head_aligned(exact, mtp_head, depth, sampled):
    """The server's prompt pieces and snapshot restores give the stream functions' tokens, rounds
    and acceptances, so the head's pending row stays aligned."""
    from breakaway.prefix_cache import PrefixCache
    from breakaway.speculative import Sampling, Stats, feed, speculative_greedy_stream, speculative_sample_stream

    ids = eval_ids()[:40]
    x = mx.array(ids)[None]
    for first in (None, ids[:24]):
        cache, head_cache, pending = exact.make_cache(4096), mtp_head.make_cache(4096), None
        for a, b in [(0, 23), (23, 39)] if first else [(0, 39)]:
            _, pending = feed(exact, mtp_head, x[:, a:b], cache, head_cache, pending)
        want, sampling = Stats(), Sampling() if sampled else None
        kw = dict(stats=want, n=48, pending=pending, depth=depth)
        if sampled:
            stream = speculative_sample_stream(exact, mtp_head, x[:, 39:], sampling, cache, head_cache, seed=5, **kw)
        else:
            stream = speculative_greedy_stream(exact, mtp_head, x[:, 39:], cache, head_cache, **kw)
        tokens = list(stream)
        engine = PrefixCache(exact, mtp_head, max_len=4096, depth=depth)
        if first:
            s, _ = engine.start(first, 32, None, 0)
            list(s)
        s, hit = engine.start(ids, 48, sampling, 5)
        assert hit == (23 if first else 0)
        assert list(s) == tokens
        assert (engine.stats.rounds, engine.stats.accepted) == (want.rounds, want.accepted) and want.accepted > 0


@pytest.mark.parametrize("position", [0, 2116])
def test_short_calls_are_row_by_row(exact, ids, position):
    """With exact_short_calls, a call of 2 to 4 tokens gives each row's logits bit for bit as
    one-token calls do. A guess check is 2 tokens and a depth-2 check is 3."""
    cache = exact.make_cache(4096)
    if position:
        mx.eval(prefill(exact, mx.array(ids[:position])[None], cache))
    snap = exact.snapshot(cache)
    for S in (2, 3, 4):
        x = mx.array(ids[position : position + S])[None]
        exact.restore(cache, snap)
        together = exact.forward(x, cache)
        exact.restore(cache, snap)
        apart = mx.concatenate([exact.forward(x[:, i : i + 1], cache) for i in range(S)], axis=1)
        assert mx.array_equal(together, apart).item(), S


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_chained_speculative_sample_draws_the_same_tokens_however_it_ends(qwen4, batched_head, depth):
    """Chained sampled guesses take keys from the seed in round order, so an early stop draws a
    prefix of a longer stream. Closing mid-round leaves the cache at the tokens yielded."""
    from breakaway.speculative import Sampling, Stats, speculative_sample, speculative_sample_stream

    ours = qwen4
    prompt = mx.array(eval_ids()[:2116])[None]
    long, stats = speculative_sample(
        ours,
        batched_head,
        prompt,
        80,
        Sampling(),
        ours.make_cache(8192),
        batched_head.make_cache(8192),
        seed=3,
        depth=depth,
    )
    short, _ = speculative_sample(
        ours,
        batched_head,
        prompt,
        48,
        Sampling(),
        ours.make_cache(8192),
        batched_head.make_cache(8192),
        seed=3,
        depth=depth,
    )
    assert 0 < stats.accepted < stats.rounds * depth
    assert short == long[:48]
    cache, head_cache = ours.make_cache(8192), batched_head.make_cache(8192)
    stream = speculative_sample_stream(
        ours, batched_head, prompt, Sampling(), cache, head_cache, seed=3, stats=Stats(), depth=depth
    )
    got = [next(stream) for _ in range(29)]
    stream.close()
    assert got == long[:29]
    assert cache.position == prompt.shape[1] + 28
    assert head_cache.position == cache.position - 1


def test_the_server_at_depth_2_emits_plain_greedys_tokens(exact, mtp_head):
    """PrefixCache(depth=2), two chained guesses a round, replies with plain greedy's tokens."""
    from breakaway.prefix_cache import PrefixCache

    engine = PrefixCache(exact, mtp_head, max_len=4096, depth=2)
    ids = eval_ids()[:2116]
    stream, _ = engine.start(ids, 96, None, 0)
    assert list(stream) == _greedy_after(exact, ids, 96)
    assert 0 < engine.stats.accepted < engine.stats.rounds * 2  # guesses accepted and rejected


def test_the_server_takes_depth_1_or_2():
    from breakaway.prefix_cache import PrefixCache

    for bad in (3, "auto"):
        with pytest.raises(ValueError):
            PrefixCache(None, None, depth=bad)
