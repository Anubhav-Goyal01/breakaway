"""DeltaNet's work between its in-projection and the delta rule in one kernel (causal conv, SiLU,
q/k RMS norms and scales, the next window), and the output norm and gate after it. Every result is
bit-identical to the separate ops: the conv reproduces MLX's depthwise_conv_1d
(mlx/backend/metal/kernels/conv.metal, MLX v0.32.5, MIT, Copyright Apple Inc.), SiLU uses MLX's
Sigmoid (unary_ops.h) and the norm rms_single_row (rms_norm.metal).
"""

import mlx.core as mx

N_READS = 4  # as RMS_N_READS in MLX

_SOURCE = """
    constexpr int SIMD_SIZE = 32;
    constexpr int NB = C / D;          // channel blocks (heads) per row
    constexpr int W = K - 1;           // the window kept between calls
    const int S = int(src_shape[1]);   // new tokens: at run time, so every call length shares one kernel
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];

    uint gid = threadgroup_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint simd_lane_id = thread_index_in_simdgroup;
    uint simd_group_id = simdgroup_index_in_threadgroup;
    uint row = gid / NB;               // b * S + t
    uint blk = gid % NB;
    uint b = row / S;
    uint t = row % S;
    uint c0 = blk * D + lid * N_READS;

    float thread_x[N_READS];
    float acc2 = 0;
    for (int i = 0; i < N_READS; i++) {
        uint c = c0 + i;
        // the input at position p of the joined window: past rows, then new rows
        float acc = 0.0;
        for (int j = 0; j < K; ++j) {
            int p = int(t) + j;
            T xin = (p < W) ? past[(size_t(b) * W + p) * C + c]
                            : src[(size_t(b) * S + (p - W)) * SRC_STRIDE + c];
            acc += static_cast<float>(xin) * w[c * K + j];
        }
        T cv = static_cast<T>(acc);
        auto e = 1 / (1 + metal::precise::exp(metal::abs(cv)));
        T sg = (cv < 0) ? e : 1 - e;
        T y = cv * sg;
        thread_x[i] = y;
        acc2 += thread_x[i] * thread_x[i];

        T xnew = src[size_t(row) * SRC_STRIDE + c];
        conv_in[(size_t(b) * (W + S) + W + t) * C + c] = xnew;
        if (t == 0) {
            for (int p = 0; p < W; p++) {
                conv_in[(size_t(b) * (W + S) + p) * C + c] = past[(size_t(b) * W + p) * C + c];
            }
            for (int j = 0; j < W; j++) {
                int p = S + j;     // the window after this call: positions S .. S + W - 1
                state[(size_t(b) * W + j) * C + c] = (p < W) ? past[(size_t(b) * W + p) * C + c]
                                                             : src[(size_t(b) * S + (p - W)) * SRC_STRIDE + c];
            }
        }
        if (c >= 2 * KEY_DIM) {
            v[size_t(row) * (C - 2 * KEY_DIM) + (c - 2 * KEY_DIM)] = y;
        }
    }
    if (blk * D >= 2 * KEY_DIM) {
        return;                        // a v head: no norm (uniform per threadgroup)
    }
    acc2 = simd_sum(acc2);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc2 = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc2 / D + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool is_q = blk * D < KEY_DIM;
    T scale = is_q ? q_scale[0] : k_scale[0];
    for (int i = 0; i < N_READS; i++) {
        uint c = c0 + i;
        T normed = static_cast<T>(1) * static_cast<T>(thread_x[i] * local_inv_mean[0]);
        T scaled = scale * normed;
        if (is_q) {
            q[size_t(row) * KEY_DIM + c] = scaled;
        } else {
            k[size_t(row) * KEY_DIM + (c - KEY_DIM)] = scaled;
        }
    }
"""

_prep = mx.fast.metal_kernel(
    name="deltanet_prep",
    input_names=["src", "past", "w", "eps", "q_scale", "k_scale"],
    output_names=["conv_in", "state", "q", "k", "v"],
    source=_SOURCE,
)


def fits(conv_dim: int, key_dim: int, head_dim: int, kernel: int) -> bool:
    """Whether heads are whole simdgroups at N_READS per thread and q, k, v are whole heads."""
    return (
        head_dim % (N_READS * 32) == 0
        and head_dim <= 4096
        and key_dim % head_dim == 0
        and conv_dim % head_dim == 0
        and kernel >= 2
    )


def deltanet_prep(
    src: mx.array,
    past: mx.array,
    weight: mx.array,
    key_dim: int,
    head_dim: int,
    eps: float,
    q_scale: float,
    k_scale: float,
    wide: bool = False,
):
    """Conv, SiLU, split and q/k norms of src (B, S, >= conv_dim), inputs in its first conv_dim
    columns; past (B, kernel - 1, conv_dim); weight (conv_dim, kernel, 1). Returns (conv_in
    (B, kernel - 1 + S, conv_dim), the next window (B, kernel - 1, conv_dim), q and k
    (B, S, key_dim / head_dim, head_dim) as scale * rms_norm, v (B, S, n_v, head_dim)). wide: q and k
    stored as float32, the same values, which saves the delta rule converting them for every state row."""
    B, S, stride = src.shape
    conv_dim, K = weight.shape[0], weight.shape[1]
    T = src.dtype
    rows = B * S
    threads = head_dim // N_READS
    value_dim = conv_dim - 2 * key_dim
    conv_in, state, q, k, v = _prep(
        inputs=[
            src,
            past,
            weight,
            mx.array([eps], dtype=mx.float32),
            mx.array([q_scale], dtype=T),
            mx.array([k_scale], dtype=T),
        ],
        template=[
            ("T", T),
            ("C", conv_dim),
            ("K", K),
            ("D", head_dim),
            ("KEY_DIM", key_dim),
            ("SRC_STRIDE", stride),
            ("N_READS", N_READS),
        ],
        grid=(rows * (conv_dim // head_dim) * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (B, K - 1 + S, conv_dim),
            (B, K - 1, conv_dim),
            (B, S, key_dim // head_dim, head_dim),
            (B, S, key_dim // head_dim, head_dim),
            (B, S, value_dim // head_dim, head_dim),
        ],
        output_dtypes=[T, T, *[mx.float32 if wide else T] * 2, T],
    )
    return conv_in, state, q, k, v


# (rms_norm(y, weight) * sigmoid(z.astype(float32))).astype(dtype), rounded as those ops round it.
# z is read in place from the in-projection's output.
_GATE_SOURCE = """
    constexpr int SIMD_SIZE = 32;
    constexpr int NH = VALUE_DIM / D;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];

    uint gid = threadgroup_position_in_grid.x;     // row * NH + head
    uint lid = thread_position_in_threadgroup.x;
    uint simd_lane_id = thread_index_in_simdgroup;
    uint simd_group_id = simdgroup_index_in_threadgroup;
    uint row = gid / NH;
    uint head = gid % NH;
    size_t base = size_t(gid) * D + lid * N_READS;
    size_t zbase = size_t(row) * Z_STRIDE + Z_OFFSET + head * D + lid * N_READS;

    float acc = 0;
    float thread_x[N_READS];
    for (int i = 0; i < N_READS; i++) {
        thread_x[i] = y[base + i];
        acc += thread_x[i] * thread_x[i];
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N_READS; i++) {
        T normed = weight[lid * N_READS + i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
        float zf = static_cast<float>(z[zbase + i]);
        auto e = 1 / (1 + metal::precise::exp(metal::abs(zf)));
        float sg = (zf < 0) ? e : 1 - e;
        out[base + i] = static_cast<T>(static_cast<float>(normed) * sg);
    }
"""

_gate = mx.fast.metal_kernel(
    name="deltanet_norm_gate",
    input_names=["y", "weight", "z", "eps"],
    output_names=["out"],
    source=_GATE_SOURCE,
)


def norm_gate(y: mx.array, weight: mx.array, eps: float, z_src: mx.array, z_offset: int) -> mx.array:
    """(rms_norm(y, weight, eps) * sigmoid(z.astype(float32))).astype(y.dtype) for y
    (B, S, n_v, head_dim), z the columns z_offset .. z_offset + n_v * head_dim of
    z_src (B, S, width). Returns (B, S, n_v * head_dim)."""
    B, S, n_v, d = y.shape
    (out,) = _gate(
        inputs=[y, weight, z_src, mx.array([eps], dtype=mx.float32)],
        template=[
            ("T", y.dtype),
            ("D", d),
            ("VALUE_DIM", n_v * d),
            ("Z_STRIDE", z_src.shape[-1]),
            ("Z_OFFSET", z_offset),
            ("N_READS", N_READS),
        ],
        grid=(B * S * n_v * (d // N_READS), 1, 1),
        threadgroup=(d // N_READS, 1, 1),
        output_shapes=[(B, S, n_v * d)],
        output_dtypes=[y.dtype],
    )
    return out
