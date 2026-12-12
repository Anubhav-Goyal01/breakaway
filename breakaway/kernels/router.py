"""Mixture-of-experts routing in one kernel: top-k experts and their softmax weights.

Routing a token picks the k highest of its expert scores and normalizes those k
with a softmax. As separate ops that is a partition, a slice, a gather and a
softmax: four launches for a few hundred floats per token at decode time. This
kernel does all of it in one simdgroup per token.

Bit-identical to the separate ops (mx.argpartition(-scores, k - 1)[..., :k],
take_along_axis, mx.softmax):
- order: MLX's argpartition returns the top k in argsort order, largest first,
  equal scores by lower index (measured); this kernel picks in that order.
- softmax: MLX's softmax_single_row (mlx/backend/metal/kernels/softmax.h, MLX
  v0.32.5, MIT, Copyright Apple Inc.) with its thread layout for k values: 4
  per lane, a per-lane sum, simd_sum, fast::exp, times the reciprocal.
"""

import mlx.core as mx

_SOURCE = """
    constexpr int SIMD_SIZE = 32;
    constexpr int PER_LANE = (E + SIMD_SIZE - 1) / SIMD_SIZE;
    constexpr int N_READS = 4;  // as SOFTMAX_N_READS
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;

    // This lane's scores: experts lane, lane + 32, ...
    float v[PER_LANE];
    for (int j = 0; j < PER_LANE; j++) {
        uint e = lane + j * SIMD_SIZE;
        v[j] = e < E ? float(scores[size_t(row) * E + e]) : -INFINITY;
    }

    // Top K in argsort order: the largest left, equal scores by lower index.
    float picked_v = -INFINITY;  // lane i < K keeps pick i
    uint picked_e = 0;
    for (int i = 0; i < K; i++) {
        float best = -INFINITY;
        uint best_e = UINT_MAX;
        for (int j = 0; j < PER_LANE; j++) {
            uint e = lane + j * SIMD_SIZE;
            if (e < E && (v[j] > best || (v[j] == best && e < best_e))) {
                best = v[j];
                best_e = e;
            }
        }
        float top = simd_max(best);
        uint top_e = simd_min(best == top ? best_e : UINT_MAX);
        for (int j = 0; j < PER_LANE; j++) {
            if (lane + j * SIMD_SIZE == top_e) {
                v[j] = -INFINITY;
            }
        }
        if (lane == uint(i)) {
            picked_v = top;
            picked_e = top_e;
        }
    }

    // softmax_single_row over the K picks: lane l holds picks N_READS*l.. (a
    // shuffle brings them over), the rest of the simdgroup pads.
    float ld[N_READS];
    for (int i = 0; i < N_READS; i++) {
        uint src = lane * N_READS + i;
        float x = simd_shuffle(picked_v, ushort(src < uint(K) ? src : 0));
        ld[i] = src < uint(K) ? x : -INFINITY;
    }
    float maxval = -FLT_MAX;
    for (int i = 0; i < N_READS; i++) {
        maxval = (maxval < ld[i]) ? ld[i] : maxval;
    }
    maxval = simd_max(maxval);
    float normalizer = 0;
    for (int i = 0; i < N_READS; i++) {
        float e = fast::exp(ld[i] - maxval);
        ld[i] = e;
        normalizer += e;
    }
    normalizer = simd_sum(normalizer);
    normalizer = simd_sum(lane == 0 ? normalizer : 0.0f);  // the second (threadgroup) level, one simdgroup
    normalizer = 1 / normalizer;
    for (int i = 0; i < N_READS; i++) {
        uint dst = lane * N_READS + i;
        if (dst < uint(K)) {
            weights[size_t(row) * K + dst] = OutT(ld[i] * normalizer);
        }
    }
    if (lane < uint(K)) {
        experts[size_t(row) * K + lane] = picked_e;
    }
"""

_kernel = mx.fast.metal_kernel(
    name="route_top_k",
    input_names=["scores"],
    output_names=["experts", "weights"],
    source=_SOURCE,
)

# Also the picks for two expert stacks held end to end (models' stacked gate and
# up, breakaway.nn.stack_in_place): each pick e, then each e + E.
_kernel_stacked = mx.fast.metal_kernel(
    name="route_top_k_stacked",
    input_names=["scores"],
    output_names=["experts", "weights", "stacked"],
    source=_SOURCE
    + """
    if (lane < uint(K)) {
        stacked[size_t(row) * 2 * K + lane] = picked_e;
        stacked[size_t(row) * 2 * K + K + lane] = picked_e + E;
    }
""",
)


def fits(scores: mx.array, k: int) -> bool:
    """One simdgroup per token: k picks held one per lane, the softmax's k values
    four per lane (as MLX lays them out up to 128)."""
    return k <= 32 and scores.dtype == mx.float32


def route(scores: mx.array, k: int, stacked: bool = False):
    """scores (..., experts), float32. Returns (experts (..., k) uint32, weights
    (..., k) float32): as argpartition top k, take_along_axis, softmax.
    stacked: also (..., 2k) uint32, the experts then the experts + E."""
    E = scores.shape[-1]
    rows = scores.size // E
    lead = scores.shape[:-1]
    out = (_kernel_stacked if stacked else _kernel)(
        inputs=[scores],
        template=[("E", E), ("K", k), ("OutT", scores.dtype)],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*lead, k), (*lead, k)] + ([(*lead, 2 * k)] if stacked else []),
        output_dtypes=[mx.uint32, scores.dtype] + ([mx.uint32] if stacked else []),
    )
    return tuple(out)
