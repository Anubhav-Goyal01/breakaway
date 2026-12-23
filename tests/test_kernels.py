"""Our Metal kernels, each against the reference on recorded real inputs.

A kernel's limit, in tests/data/part_limits.json, is the gap between the reference's plain ops
and the reference's own kernel on that part (tools/measure_part_limit.py)."""

import functools
import json

import mlx.core as mx
import pytest

from .reference import DATA
from .tolerance import assert_close, errors

PHASES = ["prefill", "decode0", "decode1", "decode2"]


def limit(part):
    return json.loads((DATA / "part_limits.json").read_text())[part]["limit"]


def test_delta_rule_kernel_matches_plain_ops():
    """Direct check on random inputs, several token counts: same math as delta_rule."""
    from breakaway.kernels.delta_rule import delta_rule_kernel
    from breakaway.models.qwen4.model import delta_rule

    mx.random.seed(0)
    for T in (1, 3, 64):
        q = (mx.random.normal((1, T, 16, 128)) * 0.01).astype(mx.bfloat16)
        k = (mx.random.normal((1, T, 16, 128)) / 128).astype(mx.bfloat16)
        v = mx.random.normal((1, T, 32, 128)).astype(mx.bfloat16)
        decay = mx.random.uniform(0.9, 1.0, (1, T, 32))
        beta = mx.random.uniform(0, 1, (1, T, 32)).astype(mx.bfloat16)
        state = mx.random.normal((1, 32, 128, 128)) * 0.1
        y0, s0 = delta_rule(q, k, v, decay, beta, state)
        y1, s1 = delta_rule_kernel(q, k, v, decay, beta, state)
        lim = limit("deltanet")
        for what, a, b in [("y", y1, y0), ("state", s1, s0)]:
            mx_rel, mean_rel = errors(a, b)
            assert mx_rel <= lim["max_rel"] and mean_rel <= lim["mean_rel"], (T, what, mx_rel, mean_rel)


@pytest.mark.parametrize("layer", [0, 1, 20])
def test_deltanet_kernel_vs_reference_kernel(pair, capture, layer):
    from breakaway.models.qwen4.cache import DeltaNetState

    ref, ours, _ = pair
    lim = limit("deltanet")
    ref_layer = ref.model.layers[layer].linear_attn
    ref_layer._training = False  # reference kernel on
    ref_cache, state = ref.make_cache()[layer], DeltaNetState()
    for phase in PHASES:
        x = capture[f"{phase}/layers.{layer}.mixer/call/in.x"]
        a = ours.model.layers[layer].linear_attn(x, state)
        b = ref_layer(x, cache=ref_cache)
        mx.eval(a, b)
        mx_rel, mean_rel = errors(a, b)
        assert mx_rel <= lim["max_rel"] and mean_rel <= lim["mean_rel"], (
            f"{phase} layer {layer}: max {mx_rel:.2e} (limit {lim['max_rel']:.2e}), "
            f"mean {mean_rel:.2e} (limit {lim['mean_rel']:.2e})"
        )


def test_delta_rule_kernel_bf16_state_storage():
    """state_dtype=bfloat16 only changes how the state is stored between calls: same
    as the float32 path fed the bf16-rounded state, with the result rounded to bf16."""
    from breakaway.kernels.delta_rule import delta_rule_kernel
    from breakaway.models.qwen4.model import delta_rule

    mx.random.seed(1)
    q = (mx.random.normal((1, 1, 16, 128)) * 0.01).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, 16, 128)) / 128).astype(mx.bfloat16)
    v = mx.random.normal((1, 1, 32, 128)).astype(mx.bfloat16)
    decay = mx.random.uniform(0.9, 1.0, (1, 1, 32))
    beta = mx.random.uniform(0, 1, (1, 1, 32)).astype(mx.bfloat16)
    state = (mx.random.normal((1, 32, 128, 128)) * 0.1).astype(mx.bfloat16)
    y1, s1 = delta_rule_kernel(q, k, v, decay, beta, state, state_dtype=mx.bfloat16)
    assert s1.dtype == mx.bfloat16
    y0, s0 = delta_rule(q, k, v, decay, beta, state.astype(mx.float32))
    lim = limit("deltanet")
    for what, a, b in [("y", y1, y0), ("state", s1, s0.astype(mx.bfloat16))]:
        mx_rel, mean_rel = errors(a, b)
        assert mx_rel <= lim["max_rel"] and mean_rel <= lim["mean_rel"], (what, mx_rel, mean_rel)


def test_packed_kernel_is_the_references():
    """Every call, one-token calls included, uses the packed layout ported from the pinned
    mlx-lm. y and state equal its packed kernel bit for bit, at several lengths."""
    from mlx_lm.kernels.gated_delta import gated_delta_kernel

    from breakaway.kernels.delta_rule import delta_rule_kernel

    mx.random.seed(2)
    for T in (1, 2, 3, 64, 513):
        q = (mx.random.normal((1, T, 16, 128)) * 0.01).astype(mx.bfloat16)
        k = (mx.random.normal((1, T, 16, 128)) / 128).astype(mx.bfloat16)
        v = mx.random.normal((1, T, 32, 128)).astype(mx.bfloat16)
        decay = mx.random.uniform(0.9, 1.0, (1, T, 32))
        beta = mx.random.uniform(0, 1, (1, T, 32)).astype(mx.bfloat16)
        state = mx.random.normal((1, 32, 128, 128)) * 0.1
        y1, s1 = delta_rule_kernel(q, k, v, decay, beta, state)
        y2, s2 = gated_delta_kernel(q, k, v, decay, beta, state)
        assert mx.array_equal(y1, y2).item() and mx.array_equal(s1, s2).item(), T


@pytest.mark.parametrize("lanes", [1, 2, 4, 8, 16, 32])
def test_packed_kernel_at_every_lanes_setting(lanes):
    """Every LANES value that fits computes delta_rule's math within the deltanet limit, y and
    state. LANES is a per-shape tuning setting, so each value must stay correct."""
    from breakaway.kernels.delta_rule import delta_rule_kernel, lanes_fit
    from breakaway.models.qwen4.model import delta_rule

    assert lanes_fit(lanes, 128, 128)
    mx.random.seed(lanes)
    T = 33
    q = (mx.random.normal((1, T, 16, 128)) * 0.01).astype(mx.bfloat16)
    k = (mx.random.normal((1, T, 16, 128)) / 128).astype(mx.bfloat16)
    v = mx.random.normal((1, T, 32, 128)).astype(mx.bfloat16)
    decay = mx.random.uniform(0.9, 1.0, (1, T, 32))
    beta = mx.random.uniform(0, 1, (1, T, 32)).astype(mx.bfloat16)
    state = mx.random.normal((1, 32, 128, 128)) * 0.1
    y0, s0 = delta_rule(q, k, v, decay, beta, state)
    y1, s1 = delta_rule_kernel(q, k, v, decay, beta, state, lanes=lanes)
    lim = limit("deltanet")
    for what, a, b in [("y", y1, y0), ("state", s1, s0)]:
        mx_rel, mean_rel = errors(a, b)
        assert mx_rel <= lim["max_rel"] and mean_rel <= lim["mean_rel"], (lanes, what, mx_rel, mean_rel)


def _tensor_ops_or_skip():
    from breakaway.kernels.indexed_attention import is_available

    if mx.default_device() != mx.gpu or not is_available("tensor_ops"):
        pytest.skip("tensor_ops not available on this device")


@pytest.mark.parametrize("T", [128, 300, 2048])
def test_mlx_delta_kernel_is_close_to_ours(T):
    """MLX's kernel takes 16 tokens at a time, so it rounds differently: output and final state within tolerance.py's
    limits of ours, from a zero state and from the state a first call left."""
    from breakaway.kernels.delta_rule import delta_rule_kernel

    _tensor_ops_or_skip()
    mx.random.seed(T)
    unit = lambda x: x / mx.linalg.norm(x, axis=-1, keepdims=True)
    ours = theirs = None
    for call in range(2):
        q = (unit(mx.random.normal((1, T, 16, 128))) * 128**-0.5).astype(mx.bfloat16)
        k = unit(mx.random.normal((1, T, 16, 128))).astype(mx.bfloat16)
        v = mx.random.normal((1, T, 32, 128)).astype(mx.bfloat16)
        decay = mx.random.uniform(0.9, 1.0, (1, T, 32))
        beta = mx.random.uniform(0, 1, (1, T, 32)).astype(mx.bfloat16)
        y0, ours = delta_rule_kernel(q, k, v, decay, beta, ours)
        y1, theirs = mx.fast.gated_delta_update(q, k, v, decay, beta, theirs)
        assert (y1.dtype, theirs.dtype) == (mx.bfloat16, mx.float32)
        assert_close(y1, y0, f"y, call {call}")
        assert_close(theirs, ours, f"state, call {call}")


@pytest.mark.parametrize("T, switched, mlx", [(128, True, True), (127, True, False), (128, False, False)])
def test_only_prompt_chunks_use_mlx_delta(monkeypatch, T, switched, mlx):
    from breakaway.models.qwen4 import model as qwen4_model
    from breakaway.models.qwen4.cache import DeltaNetState
    from breakaway.models.qwen4.config import Qwen4Config

    from .test_ngram import _TINY_DEFAULTS

    _tensor_ops_or_skip()
    heads = dict(linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128)
    layer = qwen4_model.GatedDeltaNet(Qwen4Config(**{**_TINY_DEFAULTS, **heads}))
    used, theirs, ours = [], mx.fast.gated_delta_update, qwen4_model.delta_rule_kernel
    monkeypatch.setattr(qwen4_model, "on", lambda name: switched and name == "mlx-delta")
    monkeypatch.setattr(mx.fast, "gated_delta_update", lambda *a: used.append(True) or theirs(*a))
    monkeypatch.setattr(qwen4_model, "delta_rule_kernel", lambda *a: used.append(False) or ours(*a))
    state = DeltaNetState()
    y = layer(mx.zeros((1, T, 64), dtype=mx.bfloat16), state)
    mx.eval(y, state.state)
    assert used == [mlx]
    assert y.shape == (1, T, 64) and state.state.shape == (1, 32, 128, 128)


def test_lanes_that_do_not_fit_are_refused():
    from breakaway.kernels.delta_rule import delta_rule_kernel, lanes_fit

    assert not lanes_fit(3, 128, 128) and not lanes_fit(64, 128, 128) and not lanes_fit(4, 96, 128)
    x = mx.zeros((1, 2, 1, 128))
    with pytest.raises(ValueError, match="do not fit"):
        delta_rule_kernel(x, x, x, mx.ones((1, 2, 1)), mx.ones((1, 2, 1)), None, lanes=3)


@pytest.mark.parametrize("variant", ["tensor_ops", "simdgroup_matrix"])
@pytest.mark.parametrize("L,N,topk", [(1, 300, 64), (17, 4096, 2048), (512, 9000, 2048), (64, 70000, 2048)])
def test_indexed_attention_is_the_references(variant, L, N, topk):
    """Our port of the sparse attention kernel against mlx-lm's own, bit for bit, at
    Qwen4's QSA sizes (16 heads over 2 kv heads, head_dim 256), with skipped (-1) slots."""
    ref_kernels = pytest.importorskip("mlx_lm.kernels.sparse_attention")
    from breakaway.kernels import indexed_attention as ours

    if not ours.is_available(variant):
        pytest.skip(f"{variant} not available on this device")
    mx.random.seed(L + N)
    q = (mx.random.normal((16, L, 256)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((2, N, 256)) * 0.5).astype(mx.bfloat16)
    v = mx.random.normal((2, N, 256)).astype(mx.bfloat16)
    idx = mx.random.randint(0, N, (L, topk))
    idx = mx.where(mx.random.uniform(shape=(L, topk)) < 0.1, -1, idx)  # skipped slots
    a = ours.indexed_attention(q, k, v, idx, 0.0625, variant=variant)
    b = ref_kernels.indexed_attention(q, k, v, idx, 0.0625, variant=variant)
    assert a is not None and b is not None
    assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("T", [2, 3, 4, 16])
def test_steps_kernel_equals_chained_one_token_calls(T):
    """The stepped kernel's output, final state and per-token states equal T chained one-token
    calls, bit for bit, on the packed layout at Qwen4's shape."""
    from breakaway.kernels.delta_rule import delta_rule_kernel, delta_rule_steps_kernel

    mx.random.seed(T)
    q = (mx.random.normal((1, T, 16, 128)) * 0.1).astype(mx.bfloat16)
    k = (mx.random.normal((1, T, 16, 128)) / 128).astype(mx.bfloat16)
    v = mx.random.normal((1, T, 32, 128)).astype(mx.bfloat16)
    g = mx.random.uniform(0.9, 1.0, (1, T, 32))
    b = mx.random.uniform(0, 1, (1, T, 32)).astype(mx.bfloat16)
    s0 = mx.random.normal((1, 32, 128, 128)) * 0.1
    y, final, steps = delta_rule_steps_kernel(q, k, v, g, b, s0)
    y_all, final_all = delta_rule_kernel(q, k, v, g, b, s0)
    s, ys, states = s0, [], []
    for t in range(T):
        yt, s = delta_rule_kernel(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], g[:, t : t + 1], b[:, t : t + 1], s
        )
        ys.append(yt)
        states.append(s)
    assert mx.array_equal(y, mx.concatenate(ys, axis=1)).item()
    assert mx.array_equal(final, states[-1]).item()
    # one call of T tokens (prompt passes, exact short calls) equals them too
    assert mx.array_equal(y_all, y).item() and mx.array_equal(final_all, final).item()
    for t in range(T - 1):
        assert mx.array_equal(steps[t], states[t]).item(), t


@pytest.mark.parametrize("rows", [1, 2, 5])
@pytest.mark.parametrize("compiled", [False, True])
def test_streams_add_norm_is_the_separate_ops(rows, compiled):
    """The fused residual add + grouped norm equals _add_to_streams then Norm, bit
    for bit, in and out of mx.compile (the decode step is compiled)."""
    from breakaway.kernels.streams import add_and_norm_streams
    from breakaway.models.qwen4.model import _add_to_streams
    from breakaway.nn import Norm

    mx.random.seed(rows)
    S, d, eps = 4, 2048, 1e-6
    norm = Norm(S * d, eps, group_size=d)
    norm.weight = (1 + 0.1 * mx.random.normal((S * d,))).astype(mx.bfloat16)
    h = (4 * mx.random.normal((1, rows, S * d))).astype(mx.bfloat16)
    x = (2 * mx.random.normal((1, rows, d))).astype(mx.bfloat16)
    inject = (2 * mx.sigmoid(mx.random.normal((1, rows, S)))).astype(mx.bfloat16)

    def separate(h, x, inject):
        h = _add_to_streams(h, x, inject)
        return h, norm(h), norm(h)

    def fused(h, x, inject):
        h2, normed = add_and_norm_streams(h, norm.weight, eps, d, x, inject)
        _, only = add_and_norm_streams(h2, norm.weight, eps, d)
        return h2, normed, only

    if compiled:
        separate, fused = mx.compile(separate), mx.compile(fused)
    for a, b in zip(separate(h, x, inject), fused(h, x, inject)):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("rows", [1, 2, 5])
@pytest.mark.parametrize("compiled", [False, True])
def test_streams_mix_is_the_separate_ops(rows, compiled):
    """sigmoid(gate) * streams, averaged over streams, bit for bit as
    GatedResidual.read's separate ops."""
    from breakaway.kernels.streams import mix_streams

    mx.random.seed(10 + rows)
    S, d = 4, 2048
    gate = (3 * mx.random.normal((1, rows, S * d))).astype(mx.bfloat16)
    normed = (2 * mx.random.normal((1, rows, S * d))).astype(mx.bfloat16)

    def separate(gate, normed):
        w = mx.sigmoid(gate).reshape(1, rows, S, d)
        return (w * normed.reshape(1, rows, S, d)).mean(axis=-2)

    def fused(gate, normed):
        return mix_streams(gate, normed, d)

    if compiled:
        separate, fused = mx.compile(separate), mx.compile(fused)
    a, b = separate(gate, normed), fused(gate, normed)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert mx.array_equal(a, b).item(), mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max()


@pytest.mark.parametrize("rows", [1, 2, 7])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_route_is_the_separate_ops(rows, ties, compiled):
    """Top 8 of 256 expert scores and their softmax weights equal MoE.__call__'s argpartition,
    take_along_axis and softmax bit for bit, order included, also with stacked=True."""
    from breakaway.kernels.router import route

    mx.random.seed(30 + rows)
    scores = mx.random.normal((1, rows, 256)) * 3
    if ties:  # coarse values: equal scores among the top
        scores = mx.round(scores)

    def separate(scores):
        idx = mx.argpartition(-scores, 7, axis=-1)[..., :8]
        return idx, mx.softmax(mx.take_along_axis(scores, idx, axis=-1), axis=-1)

    def fused(scores):
        return route(scores, 8)

    if compiled:
        separate, fused = mx.compile(separate), mx.compile(fused)
    for a, b in zip(separate(scores), fused(scores)):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert mx.array_equal(a, b).item(), (a, b)
    # stacked=True: the same experts and weights, plus the experts then the experts + E
    # (the up half of stacked gate and up).
    idx, w = separate(scores)
    idx2, w2, both = route(scores, 8, stacked=True)
    assert mx.array_equal(idx, idx2).item() and mx.array_equal(w, w2).item()
    assert both.dtype == mx.uint32
    assert mx.array_equal(both, mx.concatenate([idx2, idx2 + 256], axis=-1)).item()


@pytest.mark.parametrize("row", ["all_nan", "all_neg_inf", "some_nan"])
def test_route_never_picks_an_expert_past_the_weights(row):
    """A NaN or -inf router row still gives 8 distinct expert ids below 256, NaN counted as -inf."""
    from breakaway.kernels.router import route

    mx.random.seed(45)
    scores = mx.random.normal((1, 1, 256)) * 3
    nan = mx.array(float("nan"))
    if row == "all_nan":
        scores = mx.full(scores.shape, nan)
    elif row == "all_neg_inf":
        scores = mx.full(scores.shape, -float("inf"))
    else:
        scores = mx.where(mx.arange(256) % 3 == 0, nan, scores)
    idx, _ = route(scores, 8)
    picks = idx[0, 0].tolist()
    assert all(0 <= e < 256 for e in picks) and len(set(picks)) == 8, picks
    if row == "some_nan":
        clean = mx.where(mx.isnan(scores), -float("inf"), scores)
        assert picks == mx.argpartition(-clean, 7, axis=-1)[0, 0, :8].tolist()
    else:
        assert sorted(picks) == list(range(8))


def test_stacked_projections_are_the_separate_ones():
    """stack_in_place keeps parameter values as views of one buffer, and stacked products equal
    the separate ones bit for bit, at Qwen4's shapes and every row count each is used for."""
    from breakaway.nn import QExperts, QLinear, row_ids, stack_in_place

    mx.random.seed(5)
    E, d, w = 256, 2048, 512  # Qwen4's shapes: MLX's kernel choice depends on them

    def fill(m):
        wq, sc, bi = mx.quantize(
            (mx.random.normal((*m.weight.shape[:-1], d)) * 0.05).astype(mx.bfloat16), group_size=64, bits=4
        )
        m.weight, m.scales, m.biases = wq, sc, bi
        return m

    gate, up = fill(QExperts(E, d, w, 64, 4)), fill(QExperts(E, d, w, 64, 4))
    sg, su, sgate = fill(QLinear(d, w, 64, 4)), fill(QLinear(d, w, 64, 4)), fill(QLinear(d, 1, 64, 4))
    before = [mx.array(m.weight) for m in (gate, up, sg, su, sgate)]
    gu, sin = stack_in_place([gate, up]), stack_in_place([sg, su, sgate])
    for m, a in zip((gate, up, sg, su, sgate), before):
        assert mx.array_equal(m.weight, a).item()
    from breakaway.models.qwen4.model import _STACKED_ROWS

    for S in range(1, 8):  # unsorted gathers: up to 7 tokens of 8 picks (Experts.SORT_FROM)
        x = mx.random.normal((1, S, d)).astype(mx.bfloat16)
        idx = mx.random.randint(0, E, (1, S, 4)).astype(mx.uint32)
        xe = mx.expand_dims(x, (-2, -3))
        both = mx.gather_qmm(
            xe,
            *gu,
            lhs_indices=row_ids((1, S, 1)),
            rhs_indices=mx.concatenate([idx, idx + E], -1),
            transpose=True,
            group_size=64,
            bits=4,
        )
        assert mx.array_equal(both[..., :4, :, :], gate(xe, idx)).item()
        assert mx.array_equal(both[..., 4:, :, :], up(xe, idx)).item()
        if S > _STACKED_ROWS:
            continue
        out = mx.quantized_matmul(x, *sin, transpose=True, group_size=64, bits=4)
        assert mx.array_equal(out[..., :w], sg(x)).item() and mx.array_equal(out[..., w : 2 * w], su(x)).item()
        assert mx.array_equal(out[..., 2 * w :], sgate(x)).item()


def test_experts_give_the_default_row_ids_once_per_shape():
    """Unsorted, QExperts passes gather_qmm the lhs_indices MLX would build, same bits as leaving
    them out. Sorted, it leaves them out, since MLX takes another path when they are given."""
    import re
    import tempfile
    from pathlib import Path

    from breakaway.nn import QExperts

    mx.random.seed(0)
    e = QExperts(16, 256, 512, 64, 4)
    e.weight, e.scales, e.biases = mx.quantize(mx.random.normal((16, 512, 256)), group_size=64, bits=4)
    for shape, sort in (((1, 1, 8), False), ((64, 8), False), ((512,), True)):
        x = mx.random.normal((*shape, 1, 256)).astype(mx.bfloat16)
        idx = mx.random.randint(0, 16, shape).astype(mx.uint32)
        if sort:
            idx = mx.sort(idx.flatten()).reshape(shape)
        plain = mx.gather_qmm(
            x, e.weight, e.scales, e.biases, rhs_indices=idx, transpose=True, group_size=64, bits=4, sorted_indices=sort
        )
        out = e(x, idx, sorted_indices=sort)
        assert mx.array_equal(out, plain).item(), shape
    dot = Path(tempfile.mkdtemp()) / "g.dot"
    mx.export_to_dot(str(dot), e(x[:1], idx[:1]))
    assert "Arange" not in re.findall(r'label\s*=\s*"([A-Za-z_]+)', dot.read_text())


@pytest.mark.parametrize("rows", [1, 2, 3, 7, 16, 64, 2048])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_moe_tail_is_the_separate_ops(rows, compiled, grouped):
    """Routed experts' weighted sum plus the gated shared expert equal MoE.__call__'s separate
    ops bit for bit, with the gate read in place from a wider product as stacked models give it,
    and with the routed rows read in place from a shuffled order through its inverse."""
    from breakaway.kernels.moe_tail import moe_tail

    mx.random.seed(60 + rows)
    routed = (mx.random.normal((1, rows, 8, 2048)) * 2).astype(mx.bfloat16)
    weights = mx.softmax(mx.random.normal((1, rows, 8)) * 2, axis=-1)
    wide = (mx.random.normal((1, rows, 1025)) * 3).astype(mx.bfloat16)
    shared = mx.random.normal((1, rows, 2048)).astype(mx.bfloat16)
    order = mx.random.permutation(rows * 8).astype(mx.uint32)
    shuffled, inv = routed.reshape(-1, 1, 2048)[order], mx.argsort(order)

    def separate(routed, weights, wide, shared):
        r = (routed * weights[..., None]).sum(axis=-2).astype(routed.dtype)
        return r + mx.sigmoid(wide[..., 1024:]) * shared

    def fused(routed, weights, wide, shared, shuffled, inv):
        if grouped:
            return moe_tail(shuffled, weights, wide, shared, 1024, inv)
        return moe_tail(routed, weights, wide, shared, 1024)

    if compiled:
        separate, fused = mx.compile(separate), mx.compile(fused)
    a, b = separate(routed, weights, wide, shared), fused(routed, weights, wide, shared, shuffled, inv)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert mx.array_equal(a, b).item(), (a != b).sum()


@pytest.mark.parametrize("scale", [0.1, 1.0, 30.0])
@pytest.mark.parametrize("compiled", [False, True])
def test_router_logits_are_the_float32_matmul(scale, compiled):
    """One token's router scores from the stored bfloat16 weight, bit for bit as
    x.astype(float32) @ w.astype(float32).T (MLX's gemv), at Qwen4's shape."""
    from breakaway.kernels.router import logits, logits_fit

    mx.random.seed(70)
    w = (mx.random.normal((256, 2048)) * 0.02).astype(mx.bfloat16)
    w32 = w.astype(mx.float32).T

    def separate(x):
        return x.astype(mx.float32) @ w32

    def fused(x):
        return logits(x, w)

    if compiled:
        separate, fused = mx.compile(separate), mx.compile(fused)
    for _ in range(20):
        x = (mx.random.normal((1, 1, 2048)) * scale).astype(mx.bfloat16)
        assert logits_fit(x, w)
        a, b = separate(x), fused(x)
        assert a.shape == b.shape and mx.array_equal(a, b).item()


@pytest.mark.parametrize("rows", [2, 3, 16])
def test_router_logits_score_each_token_as_alone(rows):
    """Several tokens: each row's scores bit for bit what a one-token call gives."""
    from breakaway.kernels.router import logits, logits_fit

    mx.random.seed(90 + rows)
    w = (mx.random.normal((256, 2048)) * 0.02).astype(mx.bfloat16)
    w32 = w.astype(mx.float32).T
    x = mx.random.normal((1, rows, 2048)).astype(mx.bfloat16)
    assert logits_fit(x, w)
    alone = mx.concatenate([x[:, i : i + 1].astype(mx.float32) @ w32 for i in range(rows)], axis=1)
    assert mx.array_equal(logits(x, w), alone).item()


@pytest.mark.parametrize("S", [1, 2, 3, 5, 17, 300])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("stacked", [False, True])
def test_deltanet_prep_is_the_separate_ops(S, compiled, stacked):
    """GatedDeltaNet.prep with the kernel equals the separate ops bit for bit, in and out of
    mx.compile, on plain or stacked inputs, from no window and from a past one."""
    import types

    from breakaway.models.qwen4.model import GatedDeltaNet

    mx.random.seed(S)
    c = types.SimpleNamespace(
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        hidden_size=256,
        group_size=64,
        bits=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
    )
    layers = {}
    for kernels in (False, True):
        layer = GatedDeltaNet(c, use_kernels=kernels)
        layer.conv1d.weight = (0.5 * mx.random.normal(layer.conv1d.weight.shape, key=mx.random.key(1))).astype(
            mx.bfloat16
        )
        layers[kernels] = layer
    C = layers[True].conv_dim
    width = C + 4096 + 64 if stacked else C
    src = (3 * mx.random.normal((1, S, width))).astype(mx.bfloat16)
    mixed = src[..., :C] if stacked else src
    for past in (mx.zeros((1, 3, C), dtype=mx.bfloat16), (3 * mx.random.normal((1, 3, C))).astype(mx.bfloat16)):
        runs = []
        for kernels in (False, True):
            f = layers[kernels].prep
            runs.append((mx.compile(f) if compiled else f)(src, mixed, past))
        for a, b in zip(*runs):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("n_sel", [512, 2048, 2052])
@pytest.mark.parametrize("S", [2, 3, 5, 8])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kernels", [False, True])
@pytest.mark.parametrize("kv_bits", [0, 8])
def test_selected_rows_attention_is_one_call_per_row(n_sel, S, compiled, kernels, kv_bits):
    """Attention._attend_selected_rows equals one _attend_selected call per query, bit for bit,
    below and above MLX's 1,024-key kernel switch, in and out of mx.compile, on bfloat16 and on
    kept 8-bit rows. Without the kernels, also MLX attention over rows picked from the values themselves."""
    import types

    from breakaway.models.qwen4.model import Attention

    mx.random.seed(n_sel + S)
    H, n_kv, D, T = 16, 2, 256, 4096  # 2,052: the served selection, (budget / r + 1) * r
    att = types.SimpleNamespace(n_kv=n_kv, head_dim=D, scale=D**-0.5, use_kernels=kernels, kv_bits=kv_bits)
    att._pack, att._unpack = types.MethodType(Attention._pack, att), types.MethodType(Attention._unpack, att)
    q = mx.random.normal((1, H, S, D)).astype(mx.bfloat16)
    full = [mx.random.normal((1, n_kv, T, D)).astype(mx.bfloat16) for _ in range(2)]
    keys, values = (att._pack(x) for x in full)
    tok = mx.random.randint(0, T, (1, S, n_sel))
    valid = mx.random.uniform(shape=(1, S, n_sel)) < 0.9

    def per_row(q, keys, values, tok, valid):
        return mx.concatenate(
            [
                Attention._attend_selected(
                    att, q[:, :, i : i + 1], keys, values, tok[:, i : i + 1], valid[:, i : i + 1]
                )
                for i in range(S)
            ],
            axis=2,
        )

    def rows(q, keys, values, tok, valid):
        return Attention._attend_selected_rows(att, q, keys, values, tok, valid)

    if compiled:
        per_row, rows = mx.compile(per_row), mx.compile(rows)
    a, b = per_row(q, keys, values, tok, valid), rows(q, keys, values, tok, valid)
    assert a.shape == b.shape == (1, H, S, D) and a.dtype == b.dtype
    assert mx.array_equal(a, b).item()
    if kernels:
        return
    if kv_bits:
        full = [mx.dequantize(*mx.quantize(x, group_size=64, bits=8), 64, 8) for x in full]
    for i in range(S):
        k, v = (x[:, :, tok[0, i]] for x in full)
        want = mx.fast.scaled_dot_product_attention(
            q[:, :, i : i + 1], k, v, scale=att.scale, mask=valid[:, None, i : i + 1]
        )
        assert mx.array_equal(a[:, :, i : i + 1], want).item()


@pytest.mark.parametrize("L,S", [(0, 512), (6000, 300)])
def test_prefill_attention_on_8_bit_rows_is_the_kernel_on_their_unpacked_values(L, S):
    """Attention._attend_selections at kv_bits=8 runs indexed_attention on the call's unpacked rows: bit for bit
    the bfloat16 path over a cache holding those same values."""
    import types

    from breakaway.kernels import indexed_attention
    from breakaway.models.qwen4.model import Attention

    if indexed_attention.default_variant() is None:
        pytest.skip("no indexed_attention kernel on this device")
    mx.random.seed(L + S)
    H, n_kv, D, T, topk = 16, 2, 256, 8192, 2048

    def att(kv_bits):
        a = types.SimpleNamespace(n_kv=n_kv, head_dim=D, scale=D**-0.5, use_kernels=True, kv_bits=kv_bits)
        a._pack, a._unpack = types.MethodType(Attention._pack, a), types.MethodType(Attention._unpack, a)
        return a

    a8, a0 = att(8), att(0)
    q = mx.random.normal((1, H, S, D)).astype(mx.bfloat16)
    kept = [a8._pack(mx.random.normal((1, n_kv, T, D)).astype(mx.bfloat16)) for _ in range(2)]
    tok = mx.random.randint(0, L + S, (1, S, topk))
    valid = mx.random.uniform(shape=(1, S, topk)) < 0.9
    st8 = types.SimpleNamespace(keys=kept[0], values=kept[1])
    k8, v8 = (a8._unpack(x[:, :, : L + S]) for x in kept)
    got = Attention._attend_selections(a8, q, st8, k8, v8, tok, valid)
    st0 = types.SimpleNamespace(keys=a8._unpack(kept[0]), values=a8._unpack(kept[1]))
    want = Attention._attend_selections(a0, q, st0, st0.keys[:, :, : L + S], st0.values[:, :, : L + S], tok, valid)
    assert got.shape == (1, H, S, D)
    assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("S", [1, 2, 3, 300])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("stacked", [False, True])
def test_deltanet_norm_gate_is_the_separate_ops(S, compiled, stacked):
    """GatedDeltaNet.norm_gate with the kernel equals rms_norm, float32 sigmoid(z), multiply and
    cast bit for bit, in and out of mx.compile, z alone or inside a stacked output."""
    import types

    from breakaway.models.qwen4.model import GatedDeltaNet

    mx.random.seed(S)
    c = types.SimpleNamespace(
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        hidden_size=256,
        group_size=64,
        bits=4,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
    )
    weight = (1 + 0.2 * mx.random.normal((128,))).astype(mx.bfloat16)
    layers = {}
    for kernels in (False, True):
        layer = GatedDeltaNet(c, use_kernels=kernels)
        layer.norm.weight = weight
        layers[kernels] = layer
    C, V = layers[True].conv_dim, 32 * 128
    y = (0.3 * mx.random.normal((1, S, 32, 128))).astype(mx.bfloat16)
    if stacked:
        z_src, z_offset = (3 * mx.random.normal((1, S, C + V + 64))).astype(mx.bfloat16), C
    else:
        z_src, z_offset = (3 * mx.random.normal((1, S, V))).astype(mx.bfloat16), 0
    z = z_src[..., z_offset : z_offset + V]
    runs = []
    for kernels in (False, True):
        f = layers[kernels].norm_gate
        f = mx.compile(f) if compiled else f
        runs.append(f(y, z, z_src, z_offset))
    a, b = runs
    assert a.shape == b.shape == (1, S, V) and a.dtype == b.dtype
    assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("nb", [600, 2048, 8192, 9000, 13001, 16384, 24576])
@pytest.mark.parametrize("S", [2, 3, 5, 8])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kernels", [False, True])
def test_indexer_select_rows_are_one_call_per_row(nb, S, compiled, kernels):
    """Indexer._select over S rows at once equals one call per row, bit for bit, with many tied
    scores and masked blocks, across MLX's one- and multi-block sorts, in and out of mx.compile."""
    import types

    from breakaway.models.qwen4.model import Indexer

    ix = types.SimpleNamespace(r=4, budget=2048, use_kernels=kernels)
    for seed in range(3):
        mx.random.seed(seed + nb + S)
        raw = mx.maximum(mx.random.normal((1, S, nb)), 0).astype(mx.bfloat16).astype(mx.float32)
        at = mx.array([nb * 4 - S + i for i in range(S)], dtype=mx.int32)
        n_complete = mx.broadcast_to(((at + 1) // 4)[None], (1, S))
        cols = mx.arange(nb)
        scores = mx.where(cols < n_complete[..., None] - 50 * (seed % 2), raw, -mx.inf)
        last = nb * 4 + 100

        def batched(scores, n_complete, at):
            return Indexer._select(ix, scores, cols, n_complete, at[:, None], last)

        def per_row(scores, n_complete, at):
            picks = [
                Indexer._select(ix, scores[:, i : i + 1], cols, n_complete[:, i : i + 1], at[i : i + 1, None], last)
                for i in range(S)
            ]
            return mx.concatenate([t for t, _ in picks], axis=1), mx.concatenate([v for _, v in picks], axis=1)

        if compiled:
            batched, per_row = mx.compile(batched), mx.compile(per_row)
        (tb, vb), (tp, vp) = batched(scores, n_complete, at), per_row(scores, n_complete, at)
        assert mx.array_equal(tb, tp).item() and mx.array_equal(vb, vp).item(), seed


@functools.lru_cache(maxsize=4)
def _moe_block(bits):
    """Qwen4's MoE block at its shapes (256 experts, 8 picked, 2048 wide, 512 inner)
    with random weights quantized at `bits`: (gate_up, down, shared, shared_gate)."""
    from types import SimpleNamespace

    from breakaway.models.qwen4.model import MoE, stack_groups_in_place

    c = SimpleNamespace(
        num_experts=256,
        num_experts_per_tok=8,
        hidden_size=2048,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        group_size=64,
        bits=4,
    )
    m = MoE(c)
    mx.random.seed(80 + sum(bits))
    b_gu, b_d, b_s = bits
    s, e = m.shared_expert, m.switch_mlp
    for layer, b in [
        (e.gate_proj, b_gu),
        (e.up_proj, b_gu),
        (e.down_proj, b_d),
        (s.gate_proj, b_s),
        (s.up_proj, b_s),
        (s.down_proj, b_s),
        (m.shared_expert_gate, b_s),
    ]:
        shape = layer.weight.shape[:-1] + (layer.weight.shape[-1] * 32 // layer.bits,)
        w = (mx.random.normal(shape) * shape[-1] ** -0.5).astype(mx.bfloat16)
        layer.weight, layer.scales, layer.biases = mx.quantize(w, group_size=64, bits=b)
        layer.bits = b
        mx.eval(layer.weight, layer.scales, layer.biases)
        del w
    m.gate.weight = (mx.random.normal((256, 2048)) * 0.02).astype(mx.bfloat16)
    stack_groups_in_place(m.stack_groups())
    mx.eval(m.parameters())
    return m


@pytest.mark.parametrize("bits", [(4, 4, 4), (4, 5, 8), (8, 8, 8), (5, 5, 5), (2, 2, 6), (3, 3, 6)])
@pytest.mark.parametrize("rows", [1, 2, 3, 7])
@pytest.mark.parametrize("compiled", [False, True])
def test_fused_moe_is_the_separate_ops(bits, rows, compiled, monkeypatch):
    """The fused MoE kernels equal MoE.__call__'s separate ops bit for bit, on one-token and
    row-at-a-time calls, at the uniform 4-bit and mixed bit widths the files use."""
    from breakaway.kernels import moe_fused
    from breakaway.runtime import rows_apart

    m = _moe_block(bits)
    mx.random.seed(90 + rows)
    x = mx.random.normal((1, rows, 2048)).astype(mx.bfloat16)
    taken = []
    real_fits = moe_fused.fits

    def counting(*a):
        ok = real_fits(*a)
        taken.append(ok)
        return ok

    def run(fn):
        f = mx.compile(fn) if compiled else fn
        with rows_apart(rows > 1):
            out = f(x)
        mx.eval(out)
        return out

    monkeypatch.setattr(moe_fused, "fits", counting)
    fused = run(lambda x: m(x))
    assert taken and all(taken)
    monkeypatch.setattr(moe_fused, "fits", lambda *a: False)
    separate = run(lambda x: m(x))
    assert fused.dtype == separate.dtype and fused.shape == separate.shape
    assert mx.array_equal(fused, separate).item(), (fused != separate).sum()


@pytest.mark.parametrize("bits", [(4, 4, 4), (4, 5, 8)])
@pytest.mark.parametrize("rows", [127, 128, 129, 1840, 2048])
@pytest.mark.parametrize("skewed", [False, True])
def test_grouped_moe_is_the_separate_ops(bits, rows, skewed, monkeypatch):
    """Prompt-sized MoE calls whose tail reads the expert-grouped rows in place equal the calls
    that copy them back into token order, bit for bit; calls under 128 tokens keep the copy."""
    from breakaway.models.qwen4.model import MoE

    m = _moe_block(bits)
    mx.random.seed(100 + rows)
    x = mx.random.normal((1, rows, 2048))
    if skewed:
        # Most tokens near one point pick the same experts; the rest leave some with a row or two.
        x[:, : rows * 3 // 4] = mx.random.normal((1, 1, 2048)) * 4 + x[:, : rows * 3 // 4] * 0.05
    x = x.astype(mx.bfloat16)
    taken, real = [], MoE.sorts_in_place

    def counting(*a):
        ok = real(*a)
        taken.append(ok)
        return ok

    monkeypatch.setattr(MoE, "sorts_in_place", counting)
    grouped = m(x)
    mx.eval(grouped)
    assert taken == [rows >= 128]
    monkeypatch.setattr(MoE, "sorts_in_place", lambda *a: False)
    copied = m(x)
    assert grouped.dtype == copied.dtype and grouped.shape == copied.shape
    assert mx.array_equal(grouped, copied).item(), (grouped != copied).sum()


@pytest.mark.parametrize("bits", [(4, 4, 4), (4, 5, 8), (8, 8, 8), (2, 2, 6), (3, 3, 6)])
@pytest.mark.parametrize("rows", [128, 129, 512, 1000, 2047, 2048])
@pytest.mark.parametrize("skewed", [False, True])
def test_in_place_gate_up_is_the_separate_ops(bits, rows, skewed, monkeypatch):
    """Prompt-sized MoE calls whose gate and up products run in one kernel on the tensor units
    (kernels.moe_sorted) equal MLX's sorted products and silu(gate) * up bit for bit, also when
    skewed routing leaves experts with no rows."""
    from breakaway.kernels import indexed_attention, moe_sorted

    if not indexed_attention.is_available("tensor_ops"):
        pytest.skip("moe_sorted runs on the tensor units (M5 and later, macOS 26.2+)")
    m = _moe_block(bits)
    mx.random.seed(200 + rows)
    x = mx.random.normal((1, rows, 2048))
    if skewed:
        x[:, : rows * 3 // 4] = mx.random.normal((1, 1, 2048)) * 4 + x[:, : rows * 3 // 4] * 0.05
    x = x.astype(mx.bfloat16)
    taken, real = [], moe_sorted.fits

    def counting(*a):
        ok = real(*a)
        taken.append(ok)
        return ok

    monkeypatch.setattr(moe_sorted, "fits", counting)
    fused = m(x)
    mx.eval(fused)
    assert taken == [True]
    monkeypatch.setattr(moe_sorted, "fits", lambda *a: False)
    separate = m(x)
    assert fused.dtype == separate.dtype and fused.shape == separate.shape
    assert mx.array_equal(fused, separate).item(), (fused != separate).sum()


def _a8_case(bits, group_size=64, dtype=mx.bfloat16):
    """16 experts of 64 outputs, 320 wide, and 150 tokens' rows sorted into uneven runs: (x, row_map, ids, gate, up)."""
    from breakaway.nn import QExperts

    mx.random.seed(300 + bits)
    E, n, K, T = 16, 64, 320, 150
    layers = []
    for _ in range(2):
        layer = QExperts(E, K, n, group_size, bits)
        w = (mx.random.normal((E, n, K)) * K**-0.5).astype(dtype)
        layer.weight, layer.scales, layer.biases = mx.quantize(w, group_size=group_size, bits=bits)
        layers.append(layer)
    x = mx.random.normal((T, 1, K))
    x[1] = 0  # a row with no scale of its own
    x[2, 0, 64:128] = 0
    x[3, 0, 7] = 40  # an outlier
    x[4] *= 1e-3
    runs = [0, 1, 15, 16, 17, 0, 33, 63, 64, 65, 128, 129, 200, 2, 48, 0]  # no rows, partial tiles, several tiles
    ids = mx.array([e for e, rows in enumerate(runs) for _ in range(rows)], dtype=mx.uint32)
    row_map = mx.concatenate([mx.arange(T), mx.random.randint(0, T, (ids.size - T,))]).astype(mx.uint32)
    return x.astype(dtype), row_map, ids, *layers


def _a8_codes(x, per_group):
    """The activations' INT8 codes (T, G, 64) and scales (T, G, 1), in plain ops."""
    groups = x.astype(mx.float32).reshape(x.shape[0], -1, 64)
    most = mx.abs(groups).max(axis=-1 if per_group else (-2, -1), keepdims=True)
    scale = mx.broadcast_to(mx.where(most > 0, most / 127, 1), (*groups.shape[:2], 1))
    return mx.clip(mx.round(groups / scale), -127, 127).astype(mx.int32), scale


def _a8_product(layer, codes, scale, ids):
    """Sorted rows' product with integer sums, in plain ops: codes and scale by sorted row."""
    E, n, words = layer.weight.shape
    s, b = layer.scales.astype(mx.float32), layer.biases.astype(mx.float32)
    qw = mx.dequantize(layer.weight, mx.ones_like(s), mx.zeros_like(b), group_size=64, bits=layer.bits)
    qw = qw.astype(mx.int32).reshape(E, n, -1, 64)
    acc = mx.concatenate([(codes[i : i + 32, None] * qw[ids[i : i + 32]]).sum(-1) for i in range(0, ids.size, 32)])
    sums = codes.sum(-1)[:, None]
    return (scale[:, None, :, 0] * (s[ids] * acc + b[ids] * sums)).sum(-1)


@pytest.fixture
def tensor_ops():
    from breakaway.kernels import indexed_attention

    if not indexed_attention.is_available("tensor_ops"):
        pytest.skip("moe_a8 runs on the tensor units (M5 and later, macOS 26.2+)")


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("per_group", [False, True])
def test_a8_codes_are_the_plain_ops(bits, per_group, tensor_ops):
    """The INT8 activation codes, their scales and their sums equal the plain ops'. For 4-bit weights the
    codes of a group are stored with the even and odd values of each 8 apart."""
    from breakaway.kernels import moe_a8

    x = _a8_case(bits)[0]
    codes, scale = _a8_codes(x, per_group)
    qa, sa, ra = moe_a8.quantized(x, bits, per_group)
    assert mx.array_equal(sa, scale[..., 0]).item()
    assert mx.array_equal(ra.astype(mx.int32), codes.sum(-1)).item()
    stored = codes.reshape(-1, 4, 2).swapaxes(1, 2) if bits == 4 else codes
    assert mx.array_equal(qa.astype(mx.int32), stored.reshape(qa.shape)).item()


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("per_group", [False, True])
def test_a8_gate_up_is_the_plain_ops(bits, per_group, tensor_ops):
    """The gate and up products on INT8 activations, over uneven runs of rows and partial tiles, are those of
    integer sums in plain ops up to float32 rounding, and close to the products on bf16 activations."""
    from breakaway.kernels import moe_a8, moe_sorted

    x, row_map, ids, gate, up = _a8_case(bits)
    assert moe_a8.fits(x, ids, gate, up)
    codes, scale = _a8_codes(x, per_group)
    g, u = (_a8_product(p, codes[row_map], scale[row_map], ids).astype(x.dtype) for p in (gate, up))
    want = (mx.sigmoid(g) * g * u).astype(mx.float32)
    got = moe_a8.gate_up(x, row_map, ids, gate, up, per_group)
    assert got.shape == (ids.size, 1, 64) and got.dtype == x.dtype
    got = got[:, 0].astype(mx.float32)
    # A product that lands next to a tie may round the other way in bf16.
    room = mx.abs(want) / 32 + 1e-5 * mx.abs(want).max()
    assert (mx.abs(got - want) <= room).all().item(), (mx.abs(got - want) > room).sum()
    exact = moe_sorted.gate_up(x, row_map, ids, gate, up)[:, 0].astype(mx.float32)
    usual = row_map != 3  # all but the row with the outlier
    error = (mx.abs(got - exact).mean(-1) * usual).sum() / (mx.abs(exact).mean(-1) * usual).sum()
    assert 0 < error.item() < 0.05


def test_a8_leaves_other_calls_alone(tensor_ops):
    """Calls of under 128 tokens, and widths, groups and types it has no kernel for, are not moe_a8's."""
    from breakaway.kernels import moe_a8, moe_sorted

    x, row_map, ids, gate, up = _a8_case(4)
    assert moe_a8.fits(x[:128], ids, gate, up) and not moe_a8.fits(x[:127], ids, gate, up)
    for case in (_a8_case(6), _a8_case(8), _a8_case(4, group_size=32), _a8_case(4, dtype=mx.float16)):
        x, _, ids, gate, up = case
        assert moe_sorted.fits(x, ids, gate, up) and not moe_a8.fits(x, ids, gate, up)


@pytest.mark.parametrize("rows, switched, taken", [(128, True, "a8"), (127, True, None), (128, False, "sorted")])
def test_a8_runs_only_when_switched_on(rows, switched, taken, monkeypatch, tensor_ops):
    """A prompt-sized MoE call takes moe_a8 with the switch on and moe_sorted with it off, as it is by default."""
    from breakaway.kernels import moe_a8, moe_sorted
    from breakaway.models.qwen4.model import Experts
    from breakaway.switches import NAMES

    assert NAMES["a8-prefill"] is False
    m, calls = _moe_block((4, 4, 4)), []
    for name, kernel in (("a8", moe_a8), ("sorted", moe_sorted)):
        real = kernel.gate_up
        monkeypatch.setattr(kernel, "gate_up", lambda *a, name=name, real=real: calls.append(name) or real(*a))
    monkeypatch.setattr(Experts, "a8", switched)
    mx.eval(m(mx.random.normal((1, rows, 2048)).astype(mx.bfloat16)))
    assert calls == ([taken] if taken else [])


def test_a8_leaves_the_draft_layer_alone(monkeypatch):
    from breakaway.models.qwen4.model import Experts
    from breakaway.models.qwen4.mtp import Qwen4MTP

    from .test_speculative import _random_tiny

    monkeypatch.setattr(Experts, "a8", True)
    model = _random_tiny()
    assert all(layer.mlp.switch_mlp.a8 for layer in model.model.layers)
    assert not Qwen4MTP(model).layers[0].mlp.switch_mlp.a8


def _dense(n, K=320, group_size=64, bits=8, dtype=mx.bfloat16):
    """A projection of K inputs to n outputs with random weights."""
    from breakaway.nn import QLinear

    layer = QLinear(K, n, group_size, bits)
    w = (mx.random.normal((n, K)) * K**-0.5).astype(dtype)
    layer.weight, layer.scales, layer.biases = mx.quantize(w, group_size=group_size, bits=bits)
    return layer


@pytest.mark.parametrize("T", [128, 129, 200, 2048])
def test_dense_a8_is_close_to_float32(T):
    """Matrices of 32, 96 and 512 outputs on one x, with whole and partial tiles of 64 rows: the rms error against
    float32 products is under 1% of the reference's rms. INT8 inputs alone give about 0.6% on normal values."""
    from breakaway.kernels import dense_a8

    _tensor_ops_or_skip()
    mx.random.seed(T)
    layers = [_dense(n) for n in (32, 96, 512)]
    x = mx.random.normal((1, T, 320)).astype(mx.bfloat16)
    x[0, 1] = 0  # a row with no scale of its own
    assert dense_a8.fits(x, layers)
    for layer, y in zip(layers, dense_a8.products(x, layers), strict=True):
        scales, biases = layer.scales.astype(mx.float32), layer.biases.astype(mx.float32)
        want = x.astype(mx.float32) @ mx.dequantize(layer.weight, scales, biases, group_size=64, bits=8).T
        assert y.shape == want.shape and y.dtype == x.dtype
        error = mx.sqrt(mx.square(y.astype(mx.float32) - want).mean() / mx.square(want).mean())
        assert error.item() < 0.01, (layer.weight.shape, error)


def test_dense_a8_leaves_other_calls_alone():
    """Short calls, batches, and types and formats it has no kernel for are not dense_a8's."""
    from breakaway.kernels import dense_a8

    _tensor_ops_or_skip()
    x, layer = mx.zeros((1, 128, 320), dtype=mx.bfloat16), _dense(32)
    assert dense_a8.fits(x, [layer])
    assert not dense_a8.fits(x[:, :127], [layer])
    assert not dense_a8.fits(mx.zeros((2, 128, 320), dtype=mx.bfloat16), [layer])
    assert not dense_a8.fits(x.astype(mx.float16), [_dense(32, dtype=mx.float16)])
    for other in (_dense(32, bits=4), _dense(32, group_size=32), _dense(48)):
        assert not dense_a8.fits(x, [layer, other])


@pytest.mark.parametrize("T, switched, taken", [(128, True, [4, 3]), (127, True, []), (128, False, [])])
def test_dense_a8_runs_only_when_switched_on(T, switched, taken, monkeypatch):
    """With the switch on, a prompt chunk's four DeltaNet input projections and the attention's q, k and v take
    dense_a8, and the indexer's projection does not; shorter calls and the default, off, do not use it."""
    from breakaway.kernels import dense_a8
    from breakaway.models.qwen4 import model as qwen4_model
    from breakaway.models.qwen4.cache import DeltaNetState
    from breakaway.models.qwen4.config import Qwen4Config
    from breakaway.switches import NAMES

    from .test_ngram import _TINY_DEFAULTS

    _tensor_ops_or_skip()
    assert NAMES["dense-a8"] is False
    heads = dict(linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128)
    c = Qwen4Config(**{**_TINY_DEFAULTS, **heads, "bits": 8})
    calls, products = [], dense_a8.products
    monkeypatch.setattr(dense_a8, "products", lambda x, layers: calls.append(len(layers)) or products(x, layers))
    x = mx.zeros((1, T, 64), dtype=mx.bfloat16)
    for kind in (qwen4_model.GatedDeltaNet, qwen4_model.Attention):
        monkeypatch.setattr(kind, "a8", switched)
    y = qwen4_model.GatedDeltaNet(c)(x, DeltaNetState())
    q, k, v, qk = qwen4_model.Attention(c)._projections(x)
    mx.eval(y, q, k, v)
    assert calls == taken
    assert y.shape == x.shape and (q.shape[-1], k.shape[-1], v.shape[-1], qk) == (256, 64, 64, None)


def test_dense_a8_leaves_the_draft_layer_alone(monkeypatch):
    from breakaway.models.qwen4.model import Attention
    from breakaway.models.qwen4.mtp import Qwen4MTP

    from .test_speculative import _random_tiny

    monkeypatch.setattr(Attention, "a8", True)
    assert not Qwen4MTP(_random_tiny()).layers[0].self_attn.a8


def test_fused_moe_leaves_batched_calls_alone(monkeypatch):
    """Calls of several rows not built a row at a time keep the batched ops."""
    from breakaway.kernels import moe_fused

    m = _moe_block((4, 4, 4))
    calls = []
    monkeypatch.setattr(moe_fused, "moe", lambda *a: calls.append(1))
    mx.eval(m(mx.random.normal((1, 2, 2048)).astype(mx.bfloat16)))
    assert not calls


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("lowrank", [256, 64])
def test_fused_hc_read_is_the_separate_ops(bits, inject, residual, rows, compiled, lowrank, monkeypatch):
    """A hyper-connection read in two kernels (kernels.hc_read) equals GatedResidual.read's ops
    bit for bit, at Qwen4's shapes, for both up-product paths MLX takes and the bit widths the files use."""
    from types import SimpleNamespace

    from breakaway.kernels import hc_read
    from breakaway.models.qwen4.model import GatedResidual
    from breakaway.runtime import rows_apart

    c = SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=lowrank, rms_norm_eps=1e-6, group_size=64, bits=bits)
    g = GatedResidual(c, inject=inject)
    mx.random.seed(100 + bits + rows)
    for layer in (g.input_mix_weight_down, g.input_mix_weight_up):
        shape = layer.weight.shape[:-1] + (layer.weight.shape[-1] * 32 // layer.bits,)
        w = (mx.random.normal(shape) * shape[-1] ** -0.5).astype(mx.bfloat16)
        layer.weight, layer.scales, layer.biases = mx.quantize(w, group_size=64, bits=bits)
    g.hc_norm.weight = (1 + 0.1 * mx.random.normal((8192,))).astype(mx.bfloat16)
    h = (mx.random.normal((1, rows, 8192)) * 3).astype(mx.bfloat16)
    pend = (
        mx.random.normal((1, rows, 2048)).astype(mx.bfloat16),
        (2 * mx.sigmoid(mx.random.normal((1, rows, 4)))).astype(mx.bfloat16),
    )
    mx.eval(g.parameters(), h, pend)

    def run():
        def f(h, x, w):
            return g.read(h, (x, w) if residual else None)

        f2 = mx.compile(f) if compiled else f
        with rows_apart(rows > 1):
            out = f2(h, *pend)
        out = [o for o in out if o is not None]
        mx.eval(out)
        return out

    calls = []
    real = hc_read.read
    monkeypatch.setattr(hc_read, "read", lambda *a, **k: calls.append(1) or real(*a, **k))
    fused = run()
    if lowrank % {4: 512, 6: 256, 8: 256}[bits] and (bits == 6 or lowrank not in (64, 128)):
        # 4-bit rows of 256 and 6-bit rows of 64: MLX's plain qmv, which hc_read does not do
        assert not calls  # the up product is outside qmv_fast and qmv_quad: the separate ops run
        return
    assert calls
    monkeypatch.setattr(hc_read, "fits", lambda *a: False)
    separate = run()
    assert len(fused) == len(separate)
    for a, b in zip(fused, separate):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert mx.array_equal(a, b).item(), (a != b).sum()


@pytest.mark.parametrize(
    "S,keep", [(1, False), (2, False), (2, True), (3, False), (3, True), (8, False), (8, True)]
)  # checking calls have 2+ tokens
@pytest.mark.parametrize("rowwise", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("bits", [4, 8])
def test_deltanet_step_is_the_separate_ops(S, keep, rowwise, compiled, bits, monkeypatch):
    """GatedDeltaNet between its projections in one kernel equals the separate kernels bit for
    bit: output, state, window and steps, stacked or not, with or without past state."""
    import types

    from breakaway import runtime
    from breakaway.models.qwen4 import model as qm
    from breakaway.models.qwen4.cache import DeltaNetState

    mx.random.seed(110 + S + bits)
    c = types.SimpleNamespace(
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        hidden_size=2048,
        group_size=64,
        bits=bits,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
    )
    layer = qm.GatedDeltaNet(c)
    for p in (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_a, layer.in_proj_b, layer.out_proj):
        shape = p.weight.shape[:-1] + (p.weight.shape[-1] * 32 // p.bits,)
        p.weight, p.scales, p.biases = mx.quantize(
            (mx.random.normal(shape) * shape[-1] ** -0.5).astype(mx.bfloat16), 64, bits
        )
    layer.conv1d.weight = (0.5 * mx.random.normal(layer.conv1d.weight.shape)).astype(mx.bfloat16)
    layer.A_log = mx.random.normal((32,)).astype(mx.bfloat16)
    layer.dt_bias = mx.random.normal((32,)).astype(mx.bfloat16)
    layer.norm.weight = (1 + 0.1 * mx.random.normal((128,))).astype(mx.bfloat16)
    qm.stack_groups_in_place(layer.stack_groups())
    x = mx.random.normal((1, S, 2048)).astype(mx.bfloat16)
    pasts = [
        (None, None),
        ((3 * mx.random.normal((1, 3, layer.conv_dim))).astype(mx.bfloat16), 0.3 * mx.random.normal((1, 32, 128, 128))),
    ]
    mx.eval(layer.parameters(), x, pasts)

    def run(conv, st):
        def f(x, conv, st):
            state = DeltaNetState(conv=conv, state=st)
            out = layer(x, state)
            rec = state.__dict__.get("_steps", {})
            return [out, state.conv, state.state] + [rec[k] for k in sorted(rec)]

        f2 = mx.compile(f) if compiled else f
        token = runtime._KEEPING.set(keep)
        try:
            with runtime.rows_apart(rowwise and S > 1):
                outs = f2(x, conv, st) if conv is not None else f(x, None, None)
        finally:
            runtime._KEEPING.reset(token)
        mx.eval(outs)
        return outs

    calls = []
    real = qm.deltanet_step
    for conv, st in pasts:
        monkeypatch.setattr(qm, "deltanet_step", lambda *a, **k: calls.append(1) or real(*a, **k))
        one = run(conv, st)
        assert calls
        monkeypatch.setattr(qm, "step_fits", lambda *a: False)
        sep = run(conv, st)
        monkeypatch.undo()
        calls.clear()
        assert len(one) == len(sep)
        for a, b in zip(one, sep):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert mx.array_equal(a, b).item(), (a != b).sum()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("rows", [1, 2, 3])
def test_attention_stack_is_the_four_products(bits, rows):
    """Attention's q, k, v and indexer projections as one stacked product (Attention.stack)
    equal the four products bit for bit up to _STACKED_ROWS rows, at Qwen4's shapes."""
    from breakaway.models.qwen4.model import _STACKED_ROWS
    from breakaway.nn import QLinear, stack_in_place

    assert rows <= _STACKED_ROWS
    mx.random.seed(130 + bits + rows)
    parts = []
    for out in (8192, 512, 512, 640):
        p = QLinear(2048, out, 64, bits)
        p.weight, p.scales, p.biases = mx.quantize((mx.random.normal((out, 2048)) * 0.02).astype(mx.bfloat16), 64, bits)
        parts.append(p)
    x = mx.random.normal((1, rows, 2048)).astype(mx.bfloat16)
    separate = [p(x) for p in parts]
    mx.eval(separate)
    stacked = stack_in_place(parts)
    out = mx.quantized_matmul(x, *stacked, transpose=True, group_size=64, bits=bits)
    split = mx.split(out, [8192, 8704, 9216], axis=-1)
    for a, b in zip(split, separate):
        assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("n", [2052, 1024, 3001, 9000])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_sparse_attend_is_gather_then_attention(n, dtype):
    """kernels.sparse_attend reads selected cache rows in place and equals MLX attention over the
    gathered rows, bit for bit, at Qwen4's shapes, with some rows masked."""
    from breakaway.kernels import sparse_attend

    mx.random.seed(n)
    rows = 40960
    keys = mx.random.normal((1, 2, rows, 256)).astype(dtype)
    values = mx.random.normal((1, 2, rows, 256)).astype(dtype)
    q = (mx.random.normal((1, 16, 1, 256)) * 0.3).astype(dtype)
    tok = mx.random.randint(0, rows, (1, 1, n)).astype(mx.int32)
    valid = mx.random.uniform(shape=(1, 1, n)) > 0.1
    if not sparse_attend.fits(q, keys, tok):
        pytest.skip("MLX runs this attention in one pass on this device")
    first = mx.arange(0, 2 * rows, rows).reshape(1, -1, 1)
    k = mx.take(keys.reshape(-1, 256), first + tok[:, :1], axis=0)
    v = mx.take(values.reshape(-1, 256), first + tok[:, :1], axis=0)
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-0.5, mask=valid[:, None])
    got = sparse_attend.attend(q, keys, values, tok, valid, 256**-0.5)
    assert got.shape == want.shape
    assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("n", [2052, 9000])
def test_sparse_attend_reads_8_bit_rows_as_gather_dequantize_then_attention(n):
    """Kept 8-bit rows (Attention._pack's layout) unpacked in the kernel: MLX attention over the gathered rows after
    mx.dequantize, within bfloat16 rounding of the unpacked values."""
    from breakaway.kernels import sparse_attend

    mx.random.seed(n)
    rows = 40960

    def pack(x):
        w, scales, biases = mx.quantize(x, group_size=64, bits=8)
        pairs = mx.stack([scales, biases], axis=-1).reshape(*scales.shape[:-1], -1).astype(mx.bfloat16)
        return mx.concatenate([w, pairs.view(mx.uint32)], axis=-1)

    def unpack(r):
        pairs = r[..., 64:].view(mx.bfloat16)
        return mx.dequantize(r[..., :64], pairs[..., 0::2], pairs[..., 1::2], group_size=64, bits=8)

    keys = pack(mx.random.normal((1, 2, rows, 256)).astype(mx.bfloat16))
    values = pack(mx.random.normal((1, 2, rows, 256)).astype(mx.bfloat16))
    q = (mx.random.normal((1, 16, 1, 256)) * 0.3).astype(mx.bfloat16)
    tok = mx.random.randint(0, rows, (1, 1, n)).astype(mx.int32)
    valid = mx.random.uniform(shape=(1, 1, n)) > 0.1
    if not sparse_attend.fits(q, keys, tok):
        pytest.skip("MLX runs this attention in one pass on this device")
    first = mx.arange(0, 2 * rows, rows).reshape(1, -1, 1)
    k = unpack(mx.take(keys.reshape(-1, 68), first + tok[:, :1], axis=0))
    v = unpack(mx.take(values.reshape(-1, 68), first + tok[:, :1], axis=0))
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-0.5, mask=valid[:, None])
    got = sparse_attend.attend(q, keys, values, tok, valid, 256**-0.5)
    assert got.shape == want.shape
    assert mx.allclose(got.astype(mx.float32), want.astype(mx.float32), atol=2e-3, rtol=1e-2).item()


def _select_reference(scores, n_complete, last_visible, last_row, r, k):
    """Indexer._select with MLX ops (argpartition), cols = 0..n-1."""
    B, S, n = scores.shape
    cols = mx.arange(n)
    top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
    best = mx.take_along_axis(scores, top, axis=-1)
    ids = mx.take_along_axis(mx.broadcast_to(cols, scores.shape), top, axis=-1)
    ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
    tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
    picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
    valid = mx.repeat(picked, r, axis=-1) & (tok <= last_visible)
    return mx.minimum(tok, last_row), valid


@pytest.mark.parametrize(
    "n,k,S", [(8192, 512, 1), (8192, 512, 3), (600, 512, 1), (512, 512, 2), (20000, 512, 1), (3000, 100, 2)]
)
@pytest.mark.parametrize("ties", [False, True])
def test_block_select_is_argpartition_selection(n, k, S, ties):
    """kernels.block_select equals the argpartition selection bit for bit, order included, with
    masked blocks, NaN, signed zeros and many ties around the k-th score."""
    from breakaway.kernels import block_select

    mx.random.seed(n + k + S)
    r = 4
    scores = mx.random.normal((1, S, n))
    if ties:
        scores = mx.round(scores * 3) / 3  # few distinct values
        scores = mx.where(mx.arange(n) % 97 == 5, mx.array(0.0), scores)
        scores = mx.where(mx.arange(n) % 89 == 7, mx.array(-0.0), scores)
        scores = mx.where(mx.arange(n) == 11, mx.array(float("nan")), scores)
    at = n * r - 5 + mx.arange(S)
    n_complete = mx.broadcast_to(((at + 1) // r)[None], (1, S))
    cut = n - 40  # the last blocks not complete yet: masked
    scores = mx.where(mx.arange(n) < cut, scores, -mx.inf)
    last_visible = at[:, None]
    want = _select_reference(scores, n_complete, last_visible, n * r + 7, r, k)
    got = block_select.select(scores, n_complete, last_visible, n * r + 7, r, k)
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.dtype == w.dtype
        assert mx.array_equal(g, w).item()


@pytest.mark.parametrize("S", [2, 3, 4])
def test_sparse_attend_rows_is_gather_then_attention(S):
    """kernels.sparse_attend.attend_rows, S queries each over its own selection, equals
    Attention._attend_selected_rows bit for bit."""
    from breakaway.kernels import sparse_attend

    mx.random.seed(S)
    rows, n, kv = 40960, 2052, 2
    keys = mx.random.normal((1, kv, rows, 256)).astype(mx.bfloat16)
    values = mx.random.normal((1, kv, rows, 256)).astype(mx.bfloat16)
    q = (mx.random.normal((1, 16, S, 256)) * 0.3).astype(mx.bfloat16)
    tok = mx.random.randint(0, rows, (1, S, n)).astype(mx.int32)
    valid = mx.random.uniform(shape=(1, S, n)) > 0.1
    if not sparse_attend.rows_fit(q, keys, tok):
        pytest.skip("MLX runs this attention in one pass on this device")
    first = mx.arange(0, kv * rows, rows).reshape(1, -1, 1)
    idx = first + tok[0][:, None, :]
    k = mx.take(keys.reshape(-1, 256), idx, axis=0)
    v = mx.take(values.reshape(-1, 256), idx, axis=0)
    want = mx.fast.scaled_dot_product_attention(
        q.transpose(2, 1, 0, 3), k, v, scale=256**-0.5, mask=valid[0][:, None, None, :]
    ).transpose(2, 1, 0, 3)
    got = sparse_attend.attend_rows(q, keys, values, tok, valid, 256**-0.5)
    assert got.shape == want.shape
    assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("S", [1, 3, 17])
@pytest.mark.parametrize("pos", [0, 2047, 32767])
@pytest.mark.parametrize(
    "heads,D,stride,first", [(16, 256, 512, 0), (2, 256, 256, 0), (4, 128, 128, 0), (1, 128, 128, 2048)]
)
def test_norm_rope_is_rms_norm_then_rope(heads, D, stride, first, pos, S, dtype):
    """kernels.norm_rope does rms_norm, transpose and rope in one launch, bit for bit as
    mx.fast.rms_norm then mx.fast.rope, reading heads in place from a wider row."""
    from breakaway.kernels.norm_rope import norm_rope

    mx.random.seed(S + pos)
    x = (mx.random.normal((1, S, first + heads * stride)) * 3).astype(dtype)
    w = (mx.random.normal((D,)) * 0.2 + 1).astype(dtype)
    off = mx.array([pos], mx.int32)
    h = mx.stack([x[0, :, first + j * stride : first + j * stride + D] for j in range(heads)], axis=1)[None]
    want = mx.fast.rope(
        mx.fast.rms_norm(h, w, 1e-6).transpose(0, 2, 1, 3), 64, traditional=False, base=1e7, scale=1.0, offset=off
    )
    got = norm_rope(x, w, 1e-6, off, 64, 1e7, heads, D, stride, first)
    assert got.shape == want.shape and mx.array_equal(got, want).item()
    # a column slice of a wider product, read in place
    wide = mx.concatenate([x, mx.zeros((1, S, 40), dtype)], axis=-1)[..., : x.shape[-1]]
    assert mx.array_equal(norm_rope(wide, w, 1e-6, off, 64, 1e7, heads, D, stride, first), want).item()
