"""Attention of one query per head over selected cache rows, read in place instead of gathered.
MLX's sdpa_vector_2pass_1 and sdpa_vector_2pass_2 (kernels/sdpa_vector.h, MLX v0.32.5) with
key and value k read at cache row tok[k]: bit for bit the gather-then-attend result, only in
the case MLX runs as two passes with a boolean mask (architecture ending in 'd' or 's',
1,024 selected keys or more; sdpa.cpp, ScaledDotProductAttention::eval_gpu).
"""

import mlx.core as mx

from .indexed_attention import gpu_architecture

_PASS1 = """
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = V / BD;
    typedef float U;

    thread U q[qk_per_thread];
    thread U o[v_per_thread] = {0};

    const int kv_head_idx = threadgroup_position_in_grid.x;
    const int batch_idx = threadgroup_position_in_grid.y;
    const int block_idx = threadgroup_position_in_grid.z;
    const int num_kv_heads = NKV;
    const int q_head_idx = GQA * kv_head_idx + thread_position_in_threadgroup.y;
    const int num_q_heads = num_kv_heads * GQA;
    const int q_batch_head_idx = batch_idx * num_q_heads + q_head_idx;
    const int o_offset = q_batch_head_idx;  // one query a head
    const uint simd_lid = thread_index_in_simdgroup;
    // At run time, so every cache size and selection length shares one kernel.
    const int ROWS = int(keys_shape[2]);
    const int N = int(tok_shape[2]);

    const device T* qp = queries + o_offset * D + simd_lid * qk_per_thread;
    // SHARED: every batch entry is one query row of the same cache (batch 1).
    const int kv_batch_head_idx = (SHARED ? 0 : batch_idx * num_kv_heads) + kv_head_idx;
    const device T* kbase = keys + size_t(kv_batch_head_idx) * ROWS * D + simd_lid * qk_per_thread;
    const device T* vbase = values + size_t(kv_batch_head_idx) * ROWS * V + simd_lid * v_per_thread;
    const device int* rows = tok + batch_idx * N;
    const device bool* bmask = valid + batch_idx * N;
    device T* op = partials + o_offset * BLOCKS * V + block_idx * V + simd_lid * v_per_thread;

    for (int i = 0; i < qk_per_thread; i++) {
        q[i] = static_cast<U>(scale[0]) * qp[i];
    }
    U max_score = -metal::numeric_limits<U>::max();
    U sum_exp_score = 0;

    int i = block_idx;
    for (; i + (TK - 1) * BLOCKS < N; i += BLOCKS * TK) {
        T k_reg[TK][qk_per_thread];
        T v_reg[TK][v_per_thread];
        for (int t = 0; t < TK; t++) {
            const device T* kp = kbase + size_t(rows[i + t * BLOCKS]) * D;
            for (int j = 0; j < qk_per_thread; j++) {
                k_reg[t][j] = kp[j];
            }
        }
        for (int t = 0; t < TK; t++) {
            const device T* vp = vbase + size_t(rows[i + t * BLOCKS]) * V;
            for (int j = 0; j < v_per_thread; j++) {
                v_reg[t][j] = vp[j];
            }
        }
        for (int t = 0; t < TK; t++) {
            bool use_key = bmask[i + t * BLOCKS];
            if (use_key) {
                U score = 0;
                for (int j = 0; j < qk_per_thread; j++) {
                    score += q[j] * static_cast<U>(k_reg[t][j]);
                }
                score = simd_sum(score);
                U new_max = max(max_score, score);
                U factor = metal::fast::exp(max_score - new_max);
                U exp_score = metal::fast::exp(score - new_max);
                max_score = new_max;
                sum_exp_score = sum_exp_score * factor + exp_score;
                for (int j = 0; j < v_per_thread; j++) {
                    o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
                }
            }
        }
    }
    for (; i < N; i += BLOCKS) {
        if (bmask[i]) {
            const device T* kp = kbase + size_t(rows[i]) * D;
            const device T* vp = vbase + size_t(rows[i]) * V;
            U score = 0;
            for (int j = 0; j < qk_per_thread; j++) {
                score += q[j] * kp[j];
            }
            score = simd_sum(score);
            U new_max = max(max_score, score);
            U factor = metal::fast::exp(max_score - new_max);
            U exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;
            for (int j = 0; j < v_per_thread; j++) {
                o[j] = o[j] * factor + exp_score * vp[j];
            }
        }
    }
    if (simd_lid == 0) {
        sums[o_offset * BLOCKS + block_idx] = sum_exp_score;
        maxs[o_offset * BLOCKS + block_idx] = max_score;
    }
    for (int i = 0; i < v_per_thread; i++) {
        op[i] = static_cast<T>(o[i]);
    }
"""

_PASS2 = """
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = V / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int q_offset = threadgroup_position_in_grid.x;  // one query a head
    const device T* pp = partials + q_offset * BLOCKS * V + simd_gid * V + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;
    device T* op = out + q_offset * V + simd_gid * elem_per_thread;

    U sum_exp_score = 0.0;
    U max_score = -metal::numeric_limits<U>::max();
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = metal::fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = metal::fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<U>(pp[i]);
        }
        mp += BN;
        sp += BN;
        pp += BN * V;
    }
    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            op[i] = static_cast<T>(o[i]);
        }
    }
"""

_UNPACK = """
// N values from lane * N on of a kept 8-bit row: WV words of values, then one word per 64 values holding the
// group's bfloat16 scale (low half) and bias (high half). value = scale * byte + bias, as mx.dequantize.
template <typename T, int N>
inline void unpack_row(const device uint32_t* row, uint lane, int WV, thread T* out) {
    const device uint8_t* bytes = (const device uint8_t*)row;
    const int first = int(lane) * N;
    const uint32_t pair = row[WV + first / 64];
    const float s = as_type<float>(pair << 16);
    const float b = as_type<float>(pair & 0xffff0000u);
    for (int j = 0; j < N; j++) {
        out[j] = static_cast<T>(s * float(bytes[first + j]) + b);
    }
}
"""


def _packed(source: str) -> str:
    """_PASS1 reading kept 8-bit rows (W words each) in place of T rows."""
    for a, b in (
        (
            "const device T* kbase = keys + size_t(kv_batch_head_idx) * ROWS * D + simd_lid * qk_per_thread;",
            "const device uint32_t* kbase = keys + size_t(kv_batch_head_idx) * ROWS * W;",
        ),
        (
            "const device T* vbase = values + size_t(kv_batch_head_idx) * ROWS * V + simd_lid * v_per_thread;",
            "const device uint32_t* vbase = values + size_t(kv_batch_head_idx) * ROWS * W;",
        ),
        (
            """            const device T* kp = kbase + size_t(rows[i + t * BLOCKS]) * D;
            for (int j = 0; j < qk_per_thread; j++) {
                k_reg[t][j] = kp[j];
            }""",
            "            unpack_row<T, qk_per_thread>(kbase + size_t(rows[i + t * BLOCKS]) * W, simd_lid, WV, k_reg[t]);",
        ),
        (
            """            const device T* vp = vbase + size_t(rows[i + t * BLOCKS]) * V;
            for (int j = 0; j < v_per_thread; j++) {
                v_reg[t][j] = vp[j];
            }""",
            "            unpack_row<T, v_per_thread>(vbase + size_t(rows[i + t * BLOCKS]) * W, simd_lid, WV, v_reg[t]);",
        ),
        (
            """            const device T* kp = kbase + size_t(rows[i]) * D;
            const device T* vp = vbase + size_t(rows[i]) * V;""",
            """            T kp[qk_per_thread];
            T vp[v_per_thread];
            unpack_row<T, qk_per_thread>(kbase + size_t(rows[i]) * W, simd_lid, WV, kp);
            unpack_row<T, v_per_thread>(vbase + size_t(rows[i]) * W, simd_lid, WV, vp);""",
        ),
    ):
        assert source.count(a) == 1, a
        source = source.replace(a, b)
    return source


_pass1 = mx.fast.metal_kernel(
    name="sparse_attend_pass1",
    input_names=["queries", "keys", "values", "tok", "valid", "scale"],
    output_names=["partials", "sums", "maxs"],
    source=_PASS1,
)
_pass1_packed = mx.fast.metal_kernel(
    name="sparse_attend_pass1_8bit",
    input_names=["queries", "keys", "values", "tok", "valid", "scale"],
    output_names=["partials", "sums", "maxs"],
    source=_packed(_PASS1),
    header=_UNPACK,
)
_pass2 = mx.fast.metal_kernel(
    name="sparse_attend_pass2",
    input_names=["partials", "sums", "maxs"],
    output_names=["out"],
    source=_PASS2,
)


def blocks(n_keys: int, n_simds: int, arch: str | None = None) -> int:
    """sdpa_vector_2pass's block count (sdpa.cpp, MLX v0.32.5)."""
    devc = (arch if arch is not None else gpu_architecture())[-1:]
    if devc == "s":
        b = 64
        if n_keys > 1024 and n_simds > 4:
            b = 128 if n_keys <= 8192 else 256 if n_keys <= 32768 else 512 if n_keys <= 65536 else 1024
        return b
    if devc == "d":
        b = 128
        if n_simds <= 2 and n_keys > 8192:
            b = 256
        elif n_simds >= 6:
            if 16384 <= n_keys < 65536:
                b = 512
            elif n_keys >= 65536:
                b = 1024
        return b
    return 64 if n_simds >= 4 else 32


def packed_words(D: int) -> int:
    """Words in a kept 8-bit row of D values (Attention._pack): the values, then a scale and bias per 64."""
    return D * 8 // 32 + D // 64


def fits(q: mx.array, keys: mx.array, tok: mx.array) -> bool:
    """One query a head (q (B, Hq, 1, D)), keys (B, Hkv, rows, D) or kept 8-bit rows (B, Hkv, rows,
    packed_words(D)) uint32, tok (B, 1, N): where MLX would attend the gathered rows with its two-pass
    kernel and four keys a step (TK = 4)."""
    B, Hq, S, D = q.shape
    Hkv = keys.shape[1]
    arch = gpu_architecture()
    return (
        S == 1
        and Hq % Hkv == 0
        and 32 * (Hq // Hkv) <= 1024
        and D % 32 == 0
        and q.dtype in (mx.bfloat16, mx.float16)
        and (keys.dtype == q.dtype or (keys.dtype == mx.uint32 and D % 64 == 0 and keys.shape[-1] == packed_words(D)))
        and arch[-1:] in ("d", "s")
        and tok.shape[-1] >= 1024
        and tok.shape[0] == B
    )


def attend(
    q: mx.array, keys: mx.array, values: mx.array, tok: mx.array, valid: mx.array, scale: float, shared: bool = False
) -> mx.array:
    """mx.fast.scaled_dot_product_attention(q, k, v, scale, mask=valid[:, None]) with k, v the
    rows tok of keys and values (per batch entry and kv head), without gathering them.
    q (B, Hq, 1, D); keys, values (B, Hkv, rows, D), or kept 8-bit rows unpacked as they are read;
    tok (B, 1, N) int; valid (B, 1, N) bool."""
    B, Hq, _, D = q.shape
    Hkv = keys.shape[1]
    packed = keys.dtype == mx.uint32
    V = D if packed else values.shape[-1]
    N = tok.shape[-1]
    gqa = Hq // Hkv
    nb = blocks(N, gqa)
    tmpl = [
        ("T", q.dtype),
        ("D", D),
        ("V", V),
        ("GQA", gqa),
        ("NKV", Hkv),
        ("SHARED", shared),
        ("BLOCKS", nb),
        ("TK", 4),
    ]
    if packed:
        tmpl += [("W", keys.shape[-1]), ("WV", D * 8 // 32)]
    partials, sums, maxs = (_pass1_packed if packed else _pass1)(
        inputs=[q, keys, values, tok.astype(mx.int32), valid, mx.array([scale], dtype=mx.float32)],
        template=tmpl,
        grid=(Hkv * 32, B * gqa, nb),
        threadgroup=(32, gqa, 1),
        output_shapes=[(B * Hq, nb, V), (B * Hq, nb), (B * Hq, nb)],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    (out,) = _pass2(
        inputs=[partials, sums, maxs],
        template=[("T", q.dtype), ("V", V), ("BLOCKS", nb)],
        grid=(B * Hq * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(B, Hq, 1, V)],
        output_dtypes=[q.dtype],
    )
    return out


def attend_rows(
    q: mx.array, keys: mx.array, values: mx.array, tok: mx.array, valid: mx.array, scale: float
) -> mx.array:
    """attend for S queries (batch 1), each over its own selection: Attention._attend_selected_rows.
    q (1, Hq, S, D); keys, values (1, Hkv, rows, D); tok, valid (1, S, N). Returns (1, Hq, S, V)."""
    out = attend(q.transpose(2, 1, 0, 3), keys, values, tok[0][:, None], valid[0][:, None], scale, shared=True)
    return out.transpose(2, 1, 0, 3)


def rows_fit(q: mx.array, keys: mx.array, tok: mx.array) -> bool:
    return q.shape[0] == 1 and fits(q[:, :, :1], keys, tok[:, :1])
