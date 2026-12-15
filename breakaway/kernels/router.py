"""Mixture-of-experts routing in one kernel: the top k experts and their softmax weights.
Bit-identical to mx.argpartition(-scores, k - 1)[..., :k], take_along_axis and mx.softmax:
argsort order (largest first, ties by lower index), then MLX's softmax_single_row
(mlx/backend/metal/kernels/softmax.h, MLX v0.32.5, MIT, Copyright Apple Inc.).
"""

import mlx.core as mx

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

# Also writes each pick e and e + E, for experts stacked end to end (breakaway.nn.stack_in_place).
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
    """One simdgroup per token: at most 32 picks, float32 scores."""
    return k <= 32 and scores.dtype == mx.float32


def route(scores: mx.array, k: int, stacked: bool = False):
    """Top k of scores (..., E) float32: (experts (..., k) uint32, weights (..., k) float32), and
    with stacked also (..., 2k) uint32, the experts then the experts + E."""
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


# The router's logits from the stored weight, each token as MLX's one-token gemv computes it
# (mlx/backend/metal/kernels/gemv.h GEMVKernel and its dispatch in mlx/backend/metal/matmul.cpp,
# MLX v0.32.5, MIT, Copyright Apple Inc.); every bfloat16 converts to float32 exactly.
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

# MLX's gemv takes four rows per simdgroup; rows never share partial sums, so one changes no bits.
_BM = 4  # simdgroups per threadgroup
_TM = 1  # rows per simdgroup

LOGITS_ROWS = 16


def logits_fit(x: mx.array, w: mx.array) -> bool:
    """At most LOGITS_ROWS tokens, in shapes MLX runs with the one-token gemv this kernel copies."""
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
