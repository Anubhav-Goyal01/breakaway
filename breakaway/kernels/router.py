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

# One simdgroup routes one token (route_pick, then route_softmax); kernels/
# moe_fused.py runs the same functions inside its own kernel.
HEADER = """
// Top K of row's E scores in argsort order: the largest first, equal scores by
// lower index. Lane i < K ends holding pick i (its score and expert). Always K
// distinct experts below E: a NaN score counts as -inf, and picks are marked taken
// (not set to -inf), so a row of NaN or -inf picks experts 0..K-1 instead of an
// expert id past the weights.
template <int E, int K>
inline void route_pick(const device float* scores, uint lane, thread float& picked_v, thread uint& picked_e) {
    constexpr int SIMD_SIZE = 32;
    constexpr int PER_LANE = (E + SIMD_SIZE - 1) / SIMD_SIZE;
    static_assert(PER_LANE <= 32, "taken is one bit per score a lane holds");
    float v[PER_LANE];
    for (int j = 0; j < PER_LANE; j++) {
        uint e = lane + j * SIMD_SIZE;
        float s = e < E ? float(scores[e]) : -INFINITY;
        v[j] = isnan(s) ? -INFINITY : s;
    }
    uint taken = 0;
    picked_v = -INFINITY;
    picked_e = 0;
    for (int i = 0; i < K; i++) {
        float best = -INFINITY;
        uint best_e = UINT_MAX;
        for (int j = 0; j < PER_LANE; j++) {
            uint e = lane + j * SIMD_SIZE;
            if (e < E && !(taken & (1u << j)) && (v[j] > best || (v[j] == best && e < best_e))) {
                best = v[j];
                best_e = e;
            }
        }
        float top = simd_max(best);
        uint top_e = simd_min(best == top ? best_e : UINT_MAX);
        for (int j = 0; j < PER_LANE; j++) {
            if (lane + j * SIMD_SIZE == top_e) {
                taken |= 1u << j;
            }
        }
        if (lane == uint(i)) {
            picked_v = top;
            picked_e = top_e;
        }
    }
}

// softmax_single_row over the K picks: lane l holds picks N_READS*l.. (a shuffle
// brings them over), the rest of the simdgroup pads. Writes weights[0..K).
template <int K, typename OutT>
inline void route_softmax(float picked_v, uint lane, device OutT* weights) {
    constexpr int N_READS = 4;  // as SOFTMAX_N_READS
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
            weights[dst] = OutT(ld[i] * normalizer);
        }
    }
}
"""

_SOURCE = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    float picked_v;
    uint picked_e;
    route_pick<E, K>(scores + size_t(row) * E, lane, picked_v, picked_e);
    route_softmax<K, OutT>(picked_v, lane, weights + size_t(row) * K);
    if (lane < uint(K)) {
        experts[size_t(row) * K + lane] = picked_e;
    }
"""

_kernel = mx.fast.metal_kernel(
    name="route_top_k",
    input_names=["scores"],
    output_names=["experts", "weights"],
    source=_SOURCE,
    header=HEADER,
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
    header=HEADER,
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


# The router's scores for one token, x (d,) against the router weight (E, d) as
# stored (bfloat16), in float32. The model computes x.astype(float32) @ w32.T with
# w32 = w.astype(float32) converted once: a cast launch per layer and a float32
# copy of the weight read every token. This reads the stored weight and converts
# each value as it goes (exact: every bfloat16 is a float32), in MLX's gemv order
# for that call (mlx/backend/metal/kernels/gemv.h GEMVKernel and its dispatch in
# mlx/backend/metal/matmul.cpp, MLX v0.32.5, MIT, Copyright Apple Inc.): four
# simdgroups per threadgroup, four rows per simdgroup, each lane four columns
# per 128-wide step, accumulated in float, then shuffle-down sums. Several tokens
# (a short checking call) are scored each as its own one-token call would be:
# MLX's matmul takes a matrix-matrix kernel there, slower (a float32 GEMM, about
# 37 us a layer at two rows) and rounded otherwise; per row is what
# exact_short_calls computes (breakaway.runtime.one_row_at_a_time).
_LOGITS_SOURCE = """
    constexpr int TN = 4, SN = 32, BLOCK_N = SN * TN;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int out_row = int(threadgroup_position_in_grid.x) * (BM * TM) + int(sg) * TM;
    if (out_row >= E) {
        return;
    }
    out_row = out_row + TM <= E ? out_row : E - TM;
    const device T* mat = w + size_t(out_row) * D;
    uint tok = threadgroup_position_in_grid.y;
    x += size_t(tok) * D;
    logits += size_t(tok) * E;
    float result[TM] = {0};
    float inter[TN];
    float v_coeff[TN];
    int bn = int(lane) * TN;
    for (int i = 0; i < D / BLOCK_N; ++i) {
        for (int tn = 0; tn < TN; tn++) {
            v_coeff[tn] = float(x[bn + tn]);
        }
        int mat_offset = 0;
        for (int tm = 0; tm < TM; tm++) {
            for (int tn = 0; tn < TN; tn++) {
                inter[tn] = float(mat[mat_offset + bn + tn]);
            }
            for (int tn = 0; tn < TN; tn++) {
                result[tm] += inter[tn] * v_coeff[tn];
            }
            mat_offset += D;
        }
        bn += BLOCK_N;
    }
    for (int tm = 0; tm < TM; tm++) {
        for (ushort sn = SN / 2; sn >= 1; sn >>= 1) {
            result[tm] += simd_shuffle_down(result[tm], sn);
        }
    }
    if (lane == 0) {
        for (int tm = 0; tm < TM; tm++) {
            logits[out_row + tm] = result[tm];
        }
    }
"""

_logits_kernel = mx.fast.metal_kernel(
    name="router_logits",
    input_names=["x", "w"],
    output_names=["logits"],
    source=_LOGITS_SOURCE,
)

# MLX's gemv runs four simdgroups per threadgroup and four rows per simdgroup: for
# 256 experts, 16 threadgroups, too few to keep the GPU's cores busy on 1 MB. Each
# row's arithmetic (a lane's four columns per step, then the shuffle-down sum) does
# not depend on how many rows a simdgroup takes, so one row per simdgroup changes no
# bits and runs 64 threadgroups (40 layers: 431 us vs 490 us back to back, M5 Pro).
_BM = 4  # simdgroups per threadgroup
_TM = 1  # rows per simdgroup


# Calls of up to this many tokens are scored per row (checking calls).
LOGITS_ROWS = 16


def logits_fit(x: mx.array, w: mx.array) -> bool:
    """At most LOGITS_ROWS tokens; MLX's one-token dispatch as above (no leftover
    columns, at least four outputs, the narrow-K and long-K variants excluded)."""
    E, D = w.shape
    return (
        x.shape[-1] == D and x.size // D <= LOGITS_ROWS and D % 128 == 0 and E % 4 == 0 and E % _TM == 0 and 64 < D < 16 * E and E < 4096
        and w.dtype in (mx.bfloat16, mx.float16, mx.float32)
    )


def logits(x: mx.array, w: mx.array) -> mx.array:
    """x (..., d), w (E, d): x.astype(float32) @ w.astype(float32).T, (..., E)
    float32, each token bit for bit as MLX's gemv computes it for that token alone."""
    E, D = w.shape
    return _logits_kernel(
        inputs=[x, w],
        template=[("T", w.dtype), ("E", E), ("D", D), ("BM", _BM), ("TM", _TM)],
        grid=(32 * _BM * -(-E // (_BM * _TM)), x.size // D, 1),
        threadgroup=(32 * _BM, 1, 1),
        output_shapes=[(*x.shape[:-1], E)],
        output_dtypes=[mx.float32],
    )[0]
