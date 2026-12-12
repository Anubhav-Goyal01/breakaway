"""Gated delta rule as one Metal kernel: one read and one write of each state.

Per value head the state S is a (Dv, Dk) float32 matrix. For each token t:
    S   = decay_t * S
    d   = beta_t * (v_t - S k_t)       one number per row of S
    S   = S + d k_t^T
    y_t = S q_t
Row i of S needs only v_t[i] and the shared k_t, q_t, so rows are independent.
One SIMD group (32 threads) owns one row; each thread keeps Dk / 32 of the
row's values in registers for all T tokens, so S is read once and written once
per call, however many tokens the call has.
"""

import mlx.core as mx

_SOURCE = """
    // Number of tokens in this call, read at run time so one compiled kernel
    // serves every prompt length.
    const int T = q_shape[1];

    // Which row of which head this SIMD group owns.
    uint lane = thread_position_in_threadgroup.x;          // 0..31 within the row
    uint row  = thread_position_in_grid.y;                 // 0 .. B*Hv*Dv - 1
    uint i    = row % Dv;                                  // row inside the head
    uint bh   = row / Dv;
    uint hv   = bh % Hv;                                   // value head
    uint b    = bh / Hv;                                   // batch entry
    uint hk   = hv / (Hv / Hk);                            // key head shared by this value head

    // This thread's slice of the row: columns lane, lane+32, lane+64, lane+96.
    constexpr int N = Dk / 32;
    float s[N];
    const device StateT* s_in = state_in + (size_t)row * Dk;
    for (int j = 0; j < N; j++) {
        s[j] = static_cast<float>(s_in[lane + 32 * j]);
    }

    for (int t = 0; t < T; t++) {
        size_t bt   = (size_t)b * T + t;
        size_t qk   = (bt * Hk + hk) * Dk;                 // start of q_t, k_t for this head
        size_t vi   = (bt * Hv + hv) * Dv + i;             // v_t[i] and y_t[i]
        size_t gb   = bt * Hv + hv;                        // decay_t, beta_t for this head

        // S = decay * S, and this row's dot product with k.
        float decay = static_cast<float>(g[gb]);
        float kv = 0.0f;
        for (int j = 0; j < N; j++) {
            s[j] *= decay;
            kv += s[j] * static_cast<float>(k[qk + lane + 32 * j]);
        }
        kv = simd_sum(kv);                                 // add up the 32 partial sums

        // d = beta * (v - S k), then S += d k^T and y = S q, in one pass.
        float d = (static_cast<float>(v[vi]) - kv) * static_cast<float>(beta[gb]);
        float yv = 0.0f;
        for (int j = 0; j < N; j++) {
            s[j] += static_cast<float>(k[qk + lane + 32 * j]) * d;
            yv += s[j] * static_cast<float>(q[qk + lane + 32 * j]);
        }
        yv = simd_sum(yv);
        if (lane == 0) {
            y[vi] = static_cast<OutT>(yv);
        }
    }

    device StateT* s_out = state_out + (size_t)row * Dk;
    for (int j = 0; j < N; j++) {
        s_out[lane + 32 * j] = static_cast<StateT>(s[j]);
    }
"""

_kernel = mx.fast.metal_kernel(
    name="gated_delta_rule",
    input_names=["q", "k", "v", "g", "beta", "state_in"],
    output_names=["y", "state_out"],
    source=_SOURCE,
)

# The per-row kernel that also writes the state after each token but the last:
# steps[t] (t < T - 1) is the state after token t + 1. A short call checking
# guessed tokens keeps only the tokens that match and takes the state after the
# last of them (Runtime.keep), instead of running them again. Per row the state
# stays in float32 registers between tokens, so steps[t] equals what t + 1
# one-token calls give, bit for bit.
_STEPS_SOURCE = _SOURCE.replace(
    """        if (lane == 0) {
            y[vi] = static_cast<OutT>(yv);
        }
    }
""",
    """        if (lane == 0) {
            y[vi] = static_cast<OutT>(yv);
        }
        if (t < T - 1) {
            size_t n_rows = (size_t)state_in_shape[0] * Hv * Dv;
            device StateT* s_step = steps + ((size_t)t * n_rows + row) * Dk;
            for (int j = 0; j < N; j++) {
                s_step[lane + 32 * j] = static_cast<StateT>(s[j]);
            }
        }
    }
""",
)

_steps_kernel = mx.fast.metal_kernel(
    name="gated_delta_rule_steps",
    input_names=["q", "k", "v", "g", "beta", "state_in"],
    output_names=["y", "state_out", "steps"],
    source=_STEPS_SOURCE,
)

ROWS_PER_THREADGROUP = 4

# Every call the layout fits uses a packed layout (one-token calls too, as the
# reference does: with the per-row kernel at T = 1, decode drifted from the
# reference's, and long-context windows showed it), ported from the pinned mlx-lm
# (kernels/gated_delta.py, the packed "btree" kernel). With one SIMD group per
# row, each thread holds only Dk / 32 = 4 values and every token pays two full
# 32-lane reductions. Packed: LANES threads own a row, 32 / LANES rows per SIMD
# group, each thread keeps Dk / LANES contiguous values; a token's dot products
# reduce inside the thread first, then across only LANES lanes. The reduction
# order is fixed: 4-element chains, a pairwise tree over them, then shuffles xor
# 1, 2, ... For LANES = 4 and Dk = 128 that is the reference's order (eight
# chains, ((0+1)+(2+3))+((4+5)+(6+7)), xor 1 and 2), so the result is the
# reference's, bit for bit. Ported from mlx-lm's kernels/gated_delta.py
# (commit 7b35ab5; MIT License, Copyright (c) 2023 Apple Inc.).
#
# The best LANES depends on the shape and the chip, so it is measured
# (bench/delta_lanes.py) and stored per (Dk, Dv) in PACKED_LANES; a shape not in it
# runs the per-row kernel. Qwen4's shape on an M5 Pro, 30 layers x 2,304 tokens:
# lanes 1/2/4/8/16/32 took 644/105/71/78/589/171 ms.
PACKED_LANES = {(128, 128): 4}
_PACKED_SOURCE = """
    const int T = q_shape[1];
    constexpr int ROWS = 32 / LANES;                       // rows per SIMD group
    constexpr int N = Dk / LANES;                          // values per thread
    constexpr int P = N / 4;                               // 4-element partial sums

    uint n    = thread_position_in_grid.z;                 // batch entry * Hv + value head
    uint b    = n / Hv;
    uint hv   = n % Hv;
    uint hk   = hv / (Hv / Hk);
    uint lane = thread_index_in_simdgroup;
    uint sub  = lane & (LANES - 1);                        // which part of the row
    uint i    = thread_position_in_grid.y * ROWS + lane / LANES;   // row inside the head

    const device InT* q_ = q + ((size_t)b * T * Hk + hk) * Dk + sub * N;
    const device InT* k_ = k + ((size_t)b * T * Hk + hk) * Dk + sub * N;
    const device InT* v_ = v + ((size_t)b * T * Hv + hv) * Dv;
    device OutT* y_ = y + ((size_t)b * T * Hv + hv) * Dv;
    const device float* g_ = g + (size_t)b * T * Hv;
    const device BetaT* beta_ = beta + (size_t)b * T * Hv;

    float s[N];
    const device StateT* s_in = state_in + ((size_t)n * Dv + i) * Dk + sub * N;
    for (int j = 0; j < N; j++) {
        s[j] = static_cast<float>(s_in[j]);
    }

    for (int t = 0; t < T; t++) {
        float decay = g_[hv];
        float part[P];
        for (int pb = 0; pb < P; pb++) {
            float acc = 0.0f;
            for (int e = pb * 4; e < pb * 4 + 4; e++) {
                s[e] = s[e] * decay;
                acc += s[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
        }
        float kv = pairwise_sum<P>(part);
        for (int o = 1; o < LANES; o *= 2) {
            kv += simd_shuffle_xor(kv, o);
        }

        float d = (static_cast<float>(v_[i]) - kv) * static_cast<float>(beta_[hv]);
        for (int pb = 0; pb < P; pb++) {
            float acc = 0.0f;
            for (int e = pb * 4; e < pb * 4 + 4; e++) {
                s[e] = s[e] + static_cast<float>(k_[e]) * d;
                acc += s[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
        }
        float yv = pairwise_sum<P>(part);
        for (int o = 1; o < LANES; o *= 2) {
            yv += simd_shuffle_xor(yv, o);
        }
        if (sub == 0) {
            y_[i] = static_cast<OutT>(yv);
        }

        q_ += Hk * Dk;
        k_ += Hk * Dk;
        v_ += Hv * Dv;
        y_ += Hv * Dv;
        g_ += Hv;
        beta_ += Hv;
    }

    device StateT* s_out = state_out + ((size_t)n * Dv + i) * Dk + sub * N;
    for (int j = 0; j < N; j++) {
        s_out[j] = static_cast<StateT>(s[j]);
    }
"""

# A pairwise tree over N values, written out by the compiler: for N = 8,
# ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)). (A loop adding into the array
# in place gives the same order but kept the array out of registers: 115 vs 73 ms.)
_PAIRWISE = """
template <int N>
struct Pairwise {
    static inline float sum(thread const float* p) {
        return Pairwise<N / 2>::sum(p) + Pairwise<N / 2>::sum(p + N / 2);
    }
};
template <>
struct Pairwise<1> {
    static inline float sum(thread const float* p) { return p[0]; }
};
template <int N>
inline float pairwise_sum(thread const float* p) { return Pairwise<N>::sum(p); }
"""

_packed_kernel = mx.fast.metal_kernel(
    name="gated_delta_rule_packed",
    input_names=["q", "k", "v", "g", "beta", "state_in"],
    output_names=["y", "state_out"],
    source=_PACKED_SOURCE,
    header=_PAIRWISE,
)

# The packed kernel that also writes the state after each token but the last
# (steps[t]: after token t + 1), as _steps_kernel does for the per-row layout. The
# state stays in float32 registers between tokens, so steps[t] equals t + 1
# one-token calls of the packed kernel, bit for bit.
_packed_steps_kernel = mx.fast.metal_kernel(
    name="gated_delta_rule_packed_steps",
    input_names=["q", "k", "v", "g", "beta", "state_in"],
    output_names=["y", "state_out", "steps"],
    source=_PACKED_SOURCE.replace(
        """        if (sub == 0) {
            y_[i] = static_cast<OutT>(yv);
        }
""",
        """        if (sub == 0) {
            y_[i] = static_cast<OutT>(yv);
        }
        if (t < T - 1) {
            device StateT* s_step = steps + (((size_t)t * state_in_shape[0] * Hv + n) * Dv + i) * Dk + sub * N;
            for (int j = 0; j < N; j++) {
                s_step[j] = static_cast<StateT>(s[j]);
            }
        }
""",
    ),
    header=_PAIRWISE,
)


def packed_lanes(Dk: int, Dv: int) -> int | None:
    """Threads per row for the packed kernel at this shape: the measured setting,
    or None if the shape was never measured (the per-row kernel runs instead)."""
    lanes = PACKED_LANES.get((Dk, Dv))
    return lanes if lanes is not None and lanes_fit(lanes, Dk, Dv) else None


def lanes_fit(lanes: int, Dk: int, Dv: int) -> bool:
    """Whether the packed layout works with `lanes` threads per row: a power of two
    up to 32, whole 4-element chains per thread, a power-of-two count of them for
    the tree, and whole SIMD groups of rows (two per threadgroup)."""
    if lanes < 1 or lanes > 32 or lanes & (lanes - 1) or Dk % (4 * lanes):
        return False
    chains, rows = Dk // lanes // 4, 32 // lanes
    return chains & (chains - 1) == 0 and Dv % (2 * rows) == 0


def _packed_fits(q, v, decay, state_dtype) -> bool:
    return (packed_lanes(q.shape[-1], v.shape[-1]) is not None
            and decay.dtype == mx.float32 and state_dtype == mx.float32)


def delta_rule_kernel(q, k, v, decay, beta, state, state_dtype=mx.float32, packed: bool = True, lanes: int | None = None):
    """Same contract as models.qwen4.model.delta_rule: q, k (B, T, Hk, Dk);
    v (B, T, Hv, Dv); decay, beta (B, T, Hv); state (B, Hv, Dv, Dk) or None.
    Returns y (B, T, Hv, Dv) in q's dtype and the new state in `state_dtype`.
    The math always runs in float32; `state_dtype` is only how the state is
    stored between calls. lanes: run the packed kernel with this many threads per
    row instead of the stored setting (for measuring, bench/delta_lanes.py)."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    assert Dk % 32 == 0 and Hv % Hk == 0
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=state_dtype)
    if lanes is not None and not lanes_fit(lanes, Dk, Dv):
        raise ValueError(f"{lanes} lanes per row do not fit Dk={Dk}, Dv={Dv}")
    if packed and (lanes is not None or _packed_fits(q, v, decay, state_dtype)):
        lanes = lanes or packed_lanes(Dk, Dv)
        return tuple(_packed_kernel(
            inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
            template=[("InT", q.dtype), ("OutT", q.dtype), ("BetaT", beta.dtype), ("StateT", state_dtype),
                      ("LANES", lanes), ("Hk", Hk), ("Hv", Hv), ("Dk", Dk), ("Dv", Dv)],
            grid=(32, Dv // (32 // lanes), B * Hv),
            threadgroup=(32, 2, 1),
            output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
            output_dtypes=[q.dtype, state_dtype],
        ))
    rows = B * Hv * Dv
    y, new_state = _kernel(
        inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
        template=[("OutT", q.dtype), ("StateT", state_dtype), ("Hk", Hk), ("Hv", Hv), ("Dk", Dk), ("Dv", Dv)],
        grid=(32, rows, 1),
        threadgroup=(32, ROWS_PER_THREADGROUP, 1),
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
        output_dtypes=[q.dtype, state_dtype],
    )
    return y, new_state


def delta_rule_steps_kernel(q, k, v, decay, beta, state, state_dtype=mx.float32):
    """delta_rule_kernel for short calls (T >= 2) that may keep only their first
    tokens, on the same layout one-token calls use (packed where it fits). Returns
    y, the new state, and steps (T - 1, B, Hv, Dv, Dk): the state after each token
    but the last."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    assert T >= 2 and Dk % 32 == 0 and Hv % Hk == 0
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=state_dtype)
    if _packed_fits(q, v, decay, state_dtype):
        lanes = packed_lanes(Dk, Dv)
        return tuple(_packed_steps_kernel(
            inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
            template=[("InT", q.dtype), ("OutT", q.dtype), ("BetaT", beta.dtype), ("StateT", state_dtype),
                      ("LANES", lanes), ("Hk", Hk), ("Hv", Hv), ("Dk", Dk), ("Dv", Dv)],
            grid=(32, Dv // (32 // lanes), B * Hv),
            threadgroup=(32, 2, 1),
            output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk), (T - 1, B, Hv, Dv, Dk)],
            output_dtypes=[q.dtype, state_dtype, state_dtype],
        ))
    return tuple(_steps_kernel(
        inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
        template=[("OutT", q.dtype), ("StateT", state_dtype), ("Hk", Hk), ("Hv", Hv), ("Dk", Dk), ("Dv", Dv)],
        grid=(32, B * Hv * Dv, 1),
        threadgroup=(32, ROWS_PER_THREADGROUP, 1),
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk), (T - 1, B, Hv, Dv, Dk)],
        output_dtypes=[q.dtype, state_dtype, state_dtype],
    ))
