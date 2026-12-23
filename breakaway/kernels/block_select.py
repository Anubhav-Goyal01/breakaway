"""Indexer._select in one launch: per row, a radix select of the k-th key, a prefix scan and a
bitonic sort on (key, index). MLX v0.32.5's argpartition is a stable merge sort (kernels/sort.h,
ThreadSort and merge_step), NaN last, so its first k entries are the k smallest of -scores in
(value, index) order; producing that order gives the same selection, bit for bit.
"""

import mlx.core as mx

TG = 1024

_SOURCE = """
    const uint row = threadgroup_position_in_grid.y;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint simd_gid = simdgroup_index_in_threadgroup;
SCORES_IN

    threadgroup atomic_uint hist[256];
    threadgroup uint sel[3];  // prefix, k left, unused
    threadgroup uint sums_l[32];
    threadgroup uint sums_e[32];
    threadgroup uint tk[KP];
    threadgroup uint ti[KP];

    // The key of -score: its float order as unsigned order, +0 and -0 equal, NaN last.
    uint keys[EPT];
    for (int e = 0; e < EPT; e++) {
        int idx = int(lid) * EPT + e;
        uint key = 0xFFFFFFFFu;
        if (idx < NB) {
            float v = -SCORE;
            if (!metal::isnan(v)) {
                uint b = (v == 0.0f) ? 0u : as_type<uint>(v);
                key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
            }
        }
        keys[e] = key;
    }

    // Radix select: the K-th smallest key, 8 bits at a time.
    if (lid == 0) { sel[0] = 0; sel[1] = K; }
    uint mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (lid < 256) atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix = sel[0];
        for (int e = 0; e < EPT; e++) {
            if ((keys[e] & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(keys[e] >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0) {
            uint left = sel[1], cum = 0;
            for (uint d = 0; d < 256; d++) {
                uint h = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + h >= left) {
                    sel[0] = prefix | (d << shift);
                    sel[1] = left - cum;
                    break;
                }
                cum += h;
            }
        }
        mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T = sel[0];
    const uint need = sel[1];  // keys equal to T to keep: the lowest-index ones

    // Ranks in index order of the keys below T and of those equal to T.
    uint cl = 0, ce = 0;
    for (int e = 0; e < EPT; e++) {
        cl += uint(keys[e] < T);
        ce += uint(keys[e] == T);
    }
    uint xl = simd_prefix_exclusive_sum(cl);
    uint xe = simd_prefix_exclusive_sum(ce);
    if (simd_lid == 31) { sums_l[simd_gid] = xl + cl; sums_e[simd_gid] = xe + ce; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ol = 0, oe = 0, total_l = 0;
    for (uint g = 0; g < TG / 32; g++) {
        if (g < simd_gid) { ol += sums_l[g]; oe += sums_e[g]; }
        total_l += sums_l[g];
    }
    uint rl = ol + xl, re = oe + xe;
    for (int e = 0; e < EPT; e++) {
        uint key = keys[e];
        uint idx = lid * EPT + e;
        if (key < T) {
            tk[rl] = key; ti[rl] = idx; rl++;
        } else if (key == T) {
            if (re < need) { tk[total_l + re] = key; ti[total_l + re] = idx; }
            re++;
        }
    }
    for (uint j = K + lid; j < KP; j += TG) { tk[j] = 0xFFFFFFFFu; ti[j] = 0xFFFFFFFFu; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort of the KP slots on (key, index).
    for (uint size = 2; size <= KP; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint t = lid; t < KP / 2; t += TG) {
                uint a = 2 * stride * (t / stride) + (t % stride);
                uint b = a + stride;
                bool up = ((a & size) == 0);
                uint ka = tk[a], kb = tk[b], ia = ti[a], ib = ti[b];
                bool gt = (ka > kb) || (ka == kb && ia > ib);
                if (gt == up) { tk[a] = kb; tk[b] = ka; ti[a] = ib; ti[b] = ia; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // _select's tail: positions of each picked block's RR rows, then the query's own block.
    const int nc = n_complete[row];
    const int lv = last_visible[row];
    const int lr = last_row[0];
    device int* to = tok + size_t(row) * (K + 1) * RR;
    device bool* vo = valid + size_t(row) * (K + 1) * RR;
    for (uint j = lid; j < (K + 1) * RR; j += TG) {
        uint slot = j / RR;
        int blk; bool picked;
        if (slot < K) {
            blk = int(ti[slot]);
            picked = tk[slot] < 0xFF800000u;  // score > -inf (and not NaN)
        } else {
            blk = nc;
            picked = true;
        }
        int t = blk * RR + int(j % RR);
        vo[j] = picked && (t <= lv);
        to[j] = min(t, lr);
    }
"""

# At run time: as a template value each block count builds its own kernel.
_SCORES = """
    const int NB = int(scores_shape[1]);
    const device float* s = scores + size_t(row) * NB;
"""

# The score from the 4 heads' q . key products (B, 4, S, n), as Indexer._block_scores computes it:
# MLX's Maximum against 0, the heads added in the order of its small strided reduce, its Divide.
_HEADS = """
    const int S = int(heads_shape[2]);
    const int NB = int(heads_shape[3]);
    const size_t hs = size_t(S) * NB;
    const device float* s = heads + (size_t(row / S) * 4 * S + row % S) * NB;
    const int masked_from = MASKED ? n_complete[row] : NB;
"""
_HEAD_SCORE = (
    "(idx >= masked_from ? -INFINITY : "
    "(((relu(s[idx]) + relu(s[idx + hs])) + relu(s[idx + 2 * hs])) + relu(s[idx + 3 * hs])) / scale[0])"
)
_RELU = """
inline float relu(float x) { return metal::isnan(x) ? x : (x > 0.0f ? x : 0.0f); }
"""

_kernel = mx.fast.metal_kernel(
    name="block_select",
    input_names=["scores", "n_complete", "last_visible", "last_row"],
    output_names=["tok", "valid"],
    source=_SOURCE.replace("SCORES_IN", _SCORES).replace("SCORE", "s[idx]"),
)
_heads_kernel = mx.fast.metal_kernel(
    name="block_select_heads",
    input_names=["heads", "scale", "n_complete", "last_visible", "last_row"],
    output_names=["tok", "valid"],
    header=_RELU,
    source=_SOURCE.replace("SCORES_IN", _HEADS).replace("SCORE", _HEAD_SCORE),
)


def fits(n_blocks: int, k: int) -> bool:
    return 0 < k <= n_blocks and k <= 2048 and n_blocks <= 32 * TG  # tk+ti in 16 KB; keys in registers


def select(scores: mx.array, n_complete: mx.array, last_visible: mx.array, last_row: int, r: int, k: int):
    """Indexer._select: scores (B, S, n) float32, n_complete (B, S), last_visible broadcastable
    to (B, S, 1); k = min(budget // r, n). Returns (tok int32, valid bool), each
    (B, S, (k + 1) * r)."""
    B, S, n = scores.shape
    inputs = [scores.reshape(B * S, n).astype(mx.float32)]
    return _launch(_kernel, inputs, (B, S, n), n_complete, last_visible, last_row, r, k)


def select_heads(
    heads: mx.array,
    scale: float,
    masked: bool,
    n_complete: mx.array,
    last_visible: mx.array,
    last_row: int,
    r: int,
    k: int,
):
    """select on the scores Indexer._block_scores makes from heads (B, 4, S, n) float32, the 4 heads'
    q . key products: their relus summed, divided by scale, and -inf from n_complete on when masked."""
    B, _, S, n = heads.shape
    inputs = [heads, mx.array([scale], mx.float32)]
    masked = [("MASKED", masked)]
    return _launch(_heads_kernel, inputs, (B, S, n), n_complete, last_visible, last_row, r, k, masked)


def _launch(kernel, inputs, shape, n_complete, last_visible, last_row, r, k, template=()):
    B, S, n = shape
    R = B * S
    kp = 1 << max(k - 1, 1).bit_length()
    ept = 1 << max(-(-n // TG) - 1, 0).bit_length()  # keys per thread; any value gives the same selection
    lv = mx.broadcast_to(last_visible, (B, S, 1)).reshape(R).astype(mx.int32)
    tok, valid = kernel(
        inputs=[
            *inputs,
            n_complete.reshape(R).astype(mx.int32),
            lv,
            mx.array([last_row], dtype=mx.int32),
        ],
        template=[("K", k), ("KP", kp), ("RR", r), ("EPT", ept), ("TG", TG), *template],
        grid=(TG, R, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[(R, (k + 1) * r), (R, (k + 1) * r)],
        output_dtypes=[mx.int32, mx.bool_],
    )
    return tok.reshape(B, S, -1), valid.reshape(B, S, -1)
