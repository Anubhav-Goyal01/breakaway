"""The end of a mixture-of-experts block in one kernel: the routed experts' outputs
weighted and summed, plus the gated shared expert.

    out = (routed * weights[..., None]).sum(-2).astype(T) + sigmoid(gate) * shared

As separate ops that is a multiply, a sum, a cast and a fused sigmoid-multiply-add:
four launches per layer for a few thousand values per token. This kernel is one
thread per output value.

Bit-identical to the separate ops (measured at 1 to 16, 64, 512 and 2,048 rows,
compiled or not):
- the sum: MLX's reduction over the k experts adds the float32 products in order,
  from zero. The products are computed first: written as acc += a * b, the
  compiler fused a multiply-add, rounded once instead of twice, and about one
  value in 100,000 landed on the other side of a bfloat16 rounding boundary.
- sigmoid: MLX's Sigmoid (mlx/backend/metal/kernels/unary_ops.h, MLX v0.32.5,
  MIT, Copyright Apple Inc.), equal on every bfloat16 value.
- every op rounds to T as the separate ops do (no multiply-add across them).
"""

import mlx.core as mx

_SOURCE = """
    uint d = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (d >= uint(D)) {
        return;
    }
    float p[K];
    for (int j = 0; j < K; j++) {
        p[j] = float(routed[(size_t(row) * K + j) * D + d]) * weights[size_t(row) * K + j];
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

_kernel = mx.fast.metal_kernel(
    name="moe_tail",
    input_names=["routed", "weights", "gate", "shared"],
    output_names=["out"],
    source=_SOURCE,
)


def fits(routed: mx.array, weights: mx.array, shared: mx.array) -> bool:
    return weights.dtype == mx.float32 and routed.dtype == shared.dtype and routed.dtype in (mx.bfloat16, mx.float16)


def moe_tail(routed: mx.array, weights: mx.array, gate: mx.array, shared: mx.array, gate_at: int = 0) -> mx.array:
    """routed (..., k, d), weights (..., k) float32, shared (..., d), gate (..., n):
    the shared expert's gate logit is gate[..., gate_at] (gate may be a wider
    product it sits in, read in place). Returns (..., d) in routed's dtype."""
    *lead, K, D = routed.shape
    rows = routed.size // (K * D)
    return _kernel(
        inputs=[routed, weights, gate, shared],
        template=[("T", routed.dtype), ("K", K), ("D", D), ("GATE_STRIDE", gate.shape[-1]), ("GATE_AT", gate_at)],
        grid=(D, rows, 1),
        threadgroup=(min(256, D), 1, 1),
        output_shapes=[(*lead, D)],
        output_dtypes=[routed.dtype],
    )[0]
