"""The engine interface (breakaway.engine) on Qwen4: compiled decode, snapshots,
cache limits. Tokens come from the frozen evaluation text."""

import json

import mlx.core as mx
import pytest

from .reference import DATA
from .tolerance import assert_close


@pytest.fixture(scope="module")
def ids():
    return mx.array(json.loads((DATA / "eval_ids.json").read_text()))[None]


@pytest.fixture(scope="module")
def plain(qwen4_with):
    """Our model with compiled decode off: one-token calls take the prompt path."""
    return qwen4_with(compile_decode=False)


def _decode(model, ids, prompt, steps, max_len=512):
    """Logits for the last prompt position and each of `steps` single tokens."""
    cache = model.make_cache(max_len)
    out = [model.forward(ids[:, :prompt], cache)[:, -1:]]
    for t in range(prompt, prompt + steps):
        out.append(model.forward(ids[:, t : t + 1], cache))
        mx.eval(out[-1])  # one graph per step: 160 steps in one graph swapped a 48 GB machine
    out = mx.concatenate(out, axis=1)
    mx.eval(out)
    return out, cache


@pytest.mark.parametrize("layer", [3, 39])
def test_attention_decode_path_matches_uncompiled(qwen4, capture, layer):
    """The fixed-shape decode path (position as an array) against the uncompiled path,
    one token at a time from the same state, on recorded hidden states: buffers
    exactly equal, outputs within tolerance above the budget. Below it, see
    _check_dense_rounding. With the long capture this crosses the indexer budget."""
    import copy

    from breakaway.models.qwen4.cache import AttentionState

    att = qwen4.model.layers[layer].self_attn
    x = capture[f"prefill/layers.{layer}.mixer/call/in.x"]
    T = x.shape[1]
    st = AttentionState()
    att(x[:, : T - 12], st, 0)
    for L in range(T - 12, T):
        a, b = copy.copy(st), copy.copy(st)
        above = L + 1 > att.indexer.budget
        ya = att(x[:, L : L + 1], a, L)
        yb = att(x[:, L : L + 1], b, mx.array([L], dtype=mx.int32), st.max_len // 4 if above else 0)
        mx.eval(ya, yb, a.arrays(), b.arrays())
        if above:
            assert_close(yb, ya, f"layer {layer} position {L}")
        else:
            _check_dense_rounding(att, x[:, L : L + 1], a, L, yb)
        for name in ("keys", "values", "index_keys", "block_keys"):
            assert mx.array_equal(getattr(a, name), getattr(b, name)).item(), f"{name} at {L}"
        st = a


def _check_dense_rounding(att, x, st, L, got):
    """Below the budget the compiled step attends over a fixed number of rows with the
    rest masked; the plain path attends over exactly L + 1 rows. Same math, different
    summation order.
    1. `got`, the decode path's real output, must equal the module output built here
       from that masked attention, bit for bit (catches a wrong mask or row count).
    2. Against attention computed in float32, the masked way must be no further off
       than the plain way (with a little slack for ties in rounding)."""
    q, _, _, gate = att._qkv(x, L)
    n = min(att.indexer.budget, st.max_len)
    k, v = st.keys[:, :, :n], st.values[:, :, :n]
    sdpa = mx.fast.scaled_dot_product_attention
    dense = sdpa(q, k, v, scale=att.scale, mask=(mx.arange(n) <= L)[None, None, None])
    expected = att.o_proj(dense.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate))
    assert mx.array_equal(got, expected).item(), f"position {L}: decode output is not the masked attention"
    plain = sdpa(q, k[:, :, : L + 1], v[:, :, : L + 1], scale=att.scale)
    f32 = lambda t: t.astype(mx.float32)  # noqa: E731
    exact = sdpa(f32(q), f32(k[:, :, : L + 1]), f32(v[:, :, : L + 1]), scale=att.scale)
    err = lambda t: mx.abs(f32(t) - exact).mean().item()  # noqa: E731
    assert err(dense) <= 1.25 * err(plain), f"position {L}: compiled {err(dense):.2e} vs plain {err(plain):.2e}"


@pytest.mark.parametrize("layer", [3, 39])
def test_attention_decode_band_size(qwen4, capture, layer):
    """How many key blocks the decode step scores (its band) must not change which
    past positions it attends to: the smallest band that covers the position against
    the whole cache, compared as sets of selected positions, exactly."""
    import copy

    from breakaway.models.qwen4.cache import AttentionState

    att = qwen4.model.layers[layer].self_attn
    x = capture[f"prefill/layers.{layer}.mixer/call/in.x"]
    T = x.shape[1]
    st = AttentionState()
    att.allocate(st, 4 * T, 1, x.dtype)
    att(x[:, : T - 4], st, 0)
    for L in range(T - 4, T):
        picked = []
        for n_blocks in (-(-(L + 1) // 64) * 64 // 4, st.max_len // 4):
            s2 = copy.copy(st)
            tok, valid = att.indexer.decode(x[:, L : L + 1], s2, mx.array([L], dtype=mx.int32), n_blocks)
            picked.append(sorted(set(mx.where(valid, tok, -1).flatten().tolist()) - {-1}))
        assert picked[0] == picked[1], f"layer {layer} position {L}"
        att(x[:, L : L + 1], st, L)


def test_compiled_decode_across_bands_above_the_budget(qwen4_with, plain, ids):
    """Whole model through forward(): from 2,040 across the budget (2,048) and three
    64-position bands, compiled against uncompiled: bit-identical above the budget."""
    banded = qwen4_with(decode_band=64)
    a, ca = _decode(banded, ids, 2040, 160, max_len=2560)
    b, _ = _decode(plain, ids, 2040, 160, max_len=2560)
    assert ca.position == 2200
    assert len(banded.__dict__["_compiled_steps"]) >= 4  # within-budget variant + 3 bands
    assert mx.array_equal(a[:, 9:], b[:, 9:]).item()  # positions 2048+
    for t in range(9):  # below the budget: rounding only
        assert_close(a[:, t], b[:, t], f"logits at step {t}")


@pytest.mark.parametrize("layer", [3, 39])
@pytest.mark.parametrize("S", [2, 3, 4, 8, 16])
def test_attention_multi_token_decode_path(qwen4, capture, layer, S):
    """S tokens at once through the decode path (position as an array: checking
    guesses) against the prompt path, on recorded hidden states, past the indexer
    budget. Buffers exactly equal. Outputs: the two paths attend in different
    orders (fixed masked rows or a per-token gather vs one causal or selection-masked
    pass), so, as in _check_dense_rounding, both are measured against the same layer
    run in float32 and the decode path may be no further off than the prompt path."""
    import copy

    from breakaway.models.qwen4.cache import AttentionState

    att = qwen4.model.layers[layer].self_attn
    x = capture[f"prefill/layers.{layer}.mixer/call/in.x"]
    T = x.shape[1]
    for L in (T - S,):  # past the budget (several tokens within it take the prompt path)
        st = AttentionState()
        att.allocate(st, 4096, 1, x.dtype)
        att(x[:, :L], st, 0)
        a, b = copy.copy(st), copy.copy(st)
        last = L + S - 1
        n_blocks = st.max_len // 4 if last + 1 > att.indexer.budget else 0
        ya = att(x[:, L : L + S], a, L)
        yb = att(x[:, L : L + S], b, mx.array([L], dtype=mx.int32), n_blocks)
        mx.eval(ya, yb, a.arrays(), b.arrays())
        f32 = lambda t: t.astype(mx.float32)  # noqa: E731
        sf = AttentionState()
        att.allocate(sf, 4096, 1, mx.float32)
        att(f32(x[:, :L]), sf, 0)
        exact = att(f32(x[:, L : L + S]), sf, L)
        err = lambda t: mx.abs(f32(t) - exact).mean().item()  # noqa: E731
        print(f"layer {layer} S={S} at {L}: decode {err(yb):.3e}, prompt path {err(ya):.3e}")
        assert err(yb) <= 1.25 * err(ya), f"layer {layer} S={S} at {L}: decode {err(yb):.2e} vs prompt {err(ya):.2e}"
        for name in ("keys", "values", "index_keys", "block_keys"):
            assert mx.array_equal(getattr(a, name), getattr(b, name)).item(), f"{name} S={S} at {L}"


@pytest.mark.parametrize("start", [1000, 2100], ids=["below_budget", "above_budget"])
def test_compiled_multi_token_steps(qwen4_with, ids, start):
    """Calls of 2, 3, 4, 8 and 16 tokens past the indexer budget use compiled steps
    (position as data), equal bit for bit to the same step run uncompiled, logits and
    every state array; within the budget they take the prompt path. (The
    whole model's logits differ from the prompt path's by rounding amplified through
    40 layers; each part is held to the tolerance in the test above and the kernel
    tests, and the whole model by test_quality.)"""
    from breakaway.runtime import _empty_like, set_state_arrays, state_arrays

    model = qwen4_with(decode_band=1024)
    for S in (2, 3, 4, 8, 16):
        cache = model.make_cache(4096)
        model.forward(ids[:, :start], cache)
        mx.eval(cache.arrays())
        tokens = ids[:, start : start + S].astype(mx.int32)
        plain_states = _empty_like(cache.states)  # same state arrays, separate objects
        set_state_arrays(plain_states, cache.arrays())
        if start + S <= 2048:  # within the indexer budget: the prompt path, not compiled
            expected = model(tokens, plain_states, start)
        else:
            pos = mx.array([start], dtype=mx.int32)
            expected = model(tokens, plain_states, pos, model.decode_variant(start + S - 1, cache.capacity))
        got = model.forward(tokens, cache)
        mx.eval(expected, got, cache.arrays())
        compiled = any(k[2] == S for k in model.__dict__.get("_compiled_steps", {}))
        assert compiled == (start + S > 2048), S
        assert mx.array_equal(got, expected).item(), f"S={S} logits"
        for x, y in zip(cache.arrays(), state_arrays(plain_states)):
            assert mx.array_equal(x, y).item(), f"S={S} state"


def test_growing_cache_matches_full_allocation(qwen4_with, ids):
    """Buffers grown by the runtime mid-run (2,048 -> 3,072 rows, during decode
    above the budget) give the same logits, bit for bit, as buffers allocated for
    the whole run up front."""
    model = qwen4_with(decode_band=1024)  # shared instance: grow_by is reset below
    model.grow_by = 1024
    try:
        a, ca = _decode(model, ids, 2000, 160, max_len=4096)
    finally:
        del model.grow_by
    b, cb = _decode(model, ids, 2000, 160, max_len=4096)
    assert (ca.capacity, cb.capacity) == (3072, 4096)
    assert mx.array_equal(a, b).item()


def test_decode_memory_stays_bounded(qwen4, ids):
    """Every decode step's peak memory stays small, including the step that crosses
    the indexer budget. Guards against state the logits don't read (block keys below
    the budget) being left queued: each queued step held its own copy of the buffers
    (84 MB per step at this size) until the crossing step ran the whole backlog."""
    cache = qwen4.make_cache(32768)
    y = mx.argmax(qwen4.forward(ids[:, :2000], cache)[:, -1:], -1)
    mx.eval(y)
    worst = (0, 0)
    while cache.position < 2064:
        mx.synchronize()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        pos = cache.position
        y = mx.argmax(qwen4.forward(y, cache), -1)
        mx.eval(y)
        mx.synchronize()
        worst = max(worst, ((mx.get_peak_memory() - base) / 1e6, pos))
    print(f"\nworst step: {worst[0]:.0f} MB at position {worst[1]}")
    assert worst[0] < 64, worst


def test_prompt_memory_does_not_grow_with_length(qwen4, ids):
    """Through engine.prefill (chunks of 512), the prompt pass's memory high-water mark
    must not grow with prompt length: 4,096 tokens may use at most 25% more than
    1,024. (In one call it grows ~1 MB per token: 2,048 tokens took 2.2 GB.)"""
    from breakaway.engine import prefill

    text = ids[0].tolist()
    mx.eval(qwen4.forward(ids[:, :64], qwen4.make_cache(64)))  # weights resident first
    growth = {}
    for n in (1024, 4096):
        tokens = mx.array((text * (n // len(text) + 1))[:n])[None]
        cache = qwen4.make_cache(8192)
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        prefill(qwen4, tokens, cache, chunk=512)
        mx.synchronize()
        growth[n] = (mx.get_peak_memory() - base) / 1e6
        del cache
    print(f"\nprompt peak growth: {growth[1024]:.0f} MB at 1,024 tokens, {growth[4096]:.0f} MB at 4,096")
    assert growth[4096] <= 1.25 * growth[1024], growth


@pytest.mark.parametrize("compiled", [True, False])
def test_guess_restore_then_decode(qwen4, plain, ids, compiled):
    """Phase 4's pattern above the budget: run several guessed tokens in one call,
    restore, then decode one token at a time. Must equal never having guessed."""
    model = qwen4 if compiled else plain

    def run(guess):
        cache = model.make_cache(2560)
        model.forward(ids[:, :2100], cache)
        if guess:
            snap = model.snapshot(cache)
            model.forward(ids[:, 2300:2306], cache)  # wrong guesses
            model.restore(cache, snap)
        out = [model.forward(ids[:, t : t + 1], cache) for t in range(2100, 2110)]
        mx.eval(out)
        return out

    for a, b in zip(run(False), run(True)):
        assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("compiled", [True, False])
def test_snapshot_restore_replays_exactly(qwen4, plain, ids, compiled):
    model = qwen4 if compiled else plain
    cache = model.make_cache(256)
    model.forward(ids[:, :50], cache)
    snap = model.snapshot(cache)
    first = [model.forward(ids[:, t : t + 1], cache) for t in range(50, 60)]
    model.forward(ids[:, 60:70], cache)  # move further, several tokens at once
    model.restore(cache, snap)
    assert cache.position == 50
    model.forward(ids[:, 100:105], cache)  # different tokens over the same positions
    model.restore(cache, snap)
    assert cache.position == 50
    again = [model.forward(ids[:, t : t + 1], cache) for t in range(50, 60)]
    for a, b in zip(first, again):
        assert mx.array_equal(a, b).item()


def test_stale_snapshot_is_refused(qwen4, ids):
    cache = qwen4.make_cache(128)
    qwen4.forward(ids[:, :30], cache)
    early = qwen4.snapshot(cache)
    qwen4.forward(ids[:, 30:50], cache)
    late = qwen4.snapshot(cache)
    qwen4.restore(cache, early)
    qwen4.forward(ids[:, 60:90], cache)  # rewrites positions 30-59
    with pytest.raises(ValueError, match="stale"):
        qwen4.restore(cache, late)
    qwen4.restore(cache, early)  # still fine


def test_cache_full_is_an_error(qwen4, ids):
    cache = qwen4.make_cache(16)
    qwen4.forward(ids[:, :16], cache)
    with pytest.raises(ValueError, match="cache full"):
        qwen4.forward(ids[:, 16:17], cache)
