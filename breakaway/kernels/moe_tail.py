"""Mixture-of-experts tail in one kernel: the routed experts' outputs weighted and summed,
plus the gated shared expert. Bit-identical to the separate ops: the float32 products are summed
in order from zero, as MLX's reduction does, and sigmoid is MLX's Sigmoid
(mlx/backend/metal/kernels/unary_ops.h, MLX v0.32.5, MIT, Copyright Apple Inc.).
"""

import mlx.core as mx

# Products first, then the sum: acc += a * b would compile to a fused multiply-add, rounded once.
_SOURCE = """
    uint d = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (d >= uint(D)) {
        return;
    }
    float p[K];
    for (int j = 0; j < K; j++) {
        p[j] = float(routed[size_t(PICK) * D + d]) * weights[size_t(row) * K + j];
    }
    float acc = 0.0f;
    for (int j = 0; j < K; j++) {
        acc += p[j];
    }
    T r = T(acc);
    T g = gate[size_t(row) * GATE_STRIDE + GATE_AT];
    auto s = 1 / (1 + metal::precise::exp(metal::abs(g)));
    T sg = T((g < 0) ? s : 1 - s);
    T sh = T(float(sg) * float(shared[size_t(row) * D + d]));
    out[size_t(row) * D + d] = T(float(r) + float(sh));
"""

# Without inv, pick j of a row is routed row row * K + j; with it, routed is in expert order and inv says where.
_kernels = {
    reads: mx.fast.metal_kernel(
        name="moe_tail_inv" if reads else "moe_tail",
        input_names=["routed", "weights", "gate", "shared"] + (["inv"] if reads else []),
        output_names=["out"],
        source=_SOURCE.replace("PICK", "inv[size_t(row) * K + j]" if reads else "size_t(row) * K + j"),
    )
    for reads in (False, True)
}


def fits(routed: mx.array, weights: mx.array, shared: mx.array) -> bool:
    return weights.dtype == mx.float32 and routed.dtype == shared.dtype and routed.dtype in (mx.bfloat16, mx.float16)


def moe_tail(
    routed: mx.array,
    weights: mx.array,
    gate: mx.array,
    shared: mx.array,
    gate_at: int = 0,
    inv: mx.array | None = None,
) -> mx.array:
    """Routed outputs (..., k, d) weighted by weights (..., k) float32 and summed, plus
    sigmoid(gate[..., gate_at]) * shared (..., d); gate is read in place. Returns routed's dtype.
    With inv, routed is (n, 1, d) in expert order and pick p of the flattened weights is row inv[p]."""
    *lead, K = weights.shape
    D = routed.shape[-1]
    rows = weights.size // K
    return _kernels[inv is not None](
        inputs=[routed, weights, gate, shared] + ([inv] if inv is not None else []),
        template=[("T", routed.dtype), ("K", K), ("D", D), ("GATE_STRIDE", gate.shape[-1]), ("GATE_AT", gate_at)],
        grid=(D, rows, 1),
        threadgroup=(min(256, D), 1, 1),
        output_shapes=[(*lead, D)],
        output_dtypes=[routed.dtype],
    )[0]
