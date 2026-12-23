"""Gated delta rule in one Metal kernel, each state read and written once per call. Per token:
S = decay * S, d = beta * (v - S k), S += d k^T, y = S q (S is (Dv, Dk) float32, rows independent).
Packed layout ported from mlx-lm's kernels/gated_delta.py (commit 7b35ab5; MIT License,
Copyright (c) 2023 Apple Inc.): at LANES = 4 and Dk = 128 the result is the reference's, bit for bit.
"""

import mlx.core as mx

_SOURCE = """
    // At run time, so one compiled kernel serves every prompt length.
    const int T = q_shape[1];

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
        kv = simd_sum(kv);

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

# Also writes steps[t] (t < T - 1), the state after token t + 1: bit for bit what t + 1 one-token
# calls give, as the state stays in float32 registers between tokens.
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

# Packed layout: LANES threads per row, reduced in a fixed order (4-element chains, a pairwise tree,
# shuffles xor 1, 2, ...). One-token calls use it too, as the reference does; other shapes run per row.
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
    const device OutT* v_ = v + ((size_t)b * T * Hv + hv) * Dv;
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

# A pairwise tree the compiler writes out; a loop adding in place keeps the array out of registers.
PAIRWISE = """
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
    header=PAIRWISE,
)

# The packed kernel that also writes steps[t], as _STEPS_SOURCE does.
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
    header=PAIRWISE,
)


def packed_lanes(Dk: int, Dv: int) -> int | None:
    """Threads per row for the packed kernel at this shape, or None to run the per-row kernel."""
    lanes = PACKED_LANES.get((Dk, Dv))
    return lanes if lanes is not None and lanes_fit(lanes, Dk, Dv) else None


def lanes_fit(lanes: int, Dk: int, Dv: int) -> bool:
    """Whether `lanes` threads per row fit: a power of two up to 32, a power-of-two count of
    4-element chains per thread, whole SIMD groups of rows (two per threadgroup)."""
    if lanes < 1 or lanes > 32 or lanes & (lanes - 1) or Dk % (4 * lanes):
        return False
    chains, rows = Dk // lanes // 4, 32 // lanes
    return chains & (chains - 1) == 0 and Dv % (2 * rows) == 0


def _packed_fits(q, v, decay, state_dtype) -> bool:
    return (
        packed_lanes(q.shape[-1], v.shape[-1]) is not None and decay.dtype == mx.float32 and state_dtype == mx.float32
    )


def delta_rule_kernel(q, k, v, decay, beta, state, state_dtype=mx.float32, lanes: int | None = None):
    """models.qwen4.model.delta_rule's contract: q, k (B, T, Hk, Dk); v (B, T, Hv, Dv); decay,
    beta (B, T, Hv); state (B, Hv, Dv, Dk) or None. Returns y in v's dtype and the new state as
    state_dtype (the math is float32; q and k may be wider than v). lanes overrides PACKED_LANES
    (bench/delta_lanes.py)."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    assert Dk % 32 == 0 and Hv % Hk == 0
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=state_dtype)
    if lanes is not None and not lanes_fit(lanes, Dk, Dv):
        raise ValueError(f"{lanes} lanes per row do not fit Dk={Dk}, Dv={Dv}")
    if lanes is not None or _packed_fits(q, v, decay, state_dtype):
        lanes = lanes or packed_lanes(Dk, Dv)
        return tuple(
            _packed_kernel(
                inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
                template=[
                    ("InT", q.dtype),
                    ("OutT", v.dtype),
                    ("BetaT", beta.dtype),
                    ("StateT", state_dtype),
                    ("LANES", lanes),
                    ("Hk", Hk),
                    ("Hv", Hv),
                    ("Dk", Dk),
                    ("Dv", Dv),
                ],
                grid=(32, Dv // (32 // lanes), B * Hv),
                threadgroup=(32, 2, 1),
                output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
                output_dtypes=[v.dtype, state_dtype],
            )
        )
    rows = B * Hv * Dv
    y, new_state = _kernel(
        inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
        template=[("OutT", v.dtype), ("StateT", state_dtype), ("Hk", Hk), ("Hv", Hv), ("Dk", Dk), ("Dv", Dv)],
        grid=(32, rows, 1),
        threadgroup=(32, ROWS_PER_THREADGROUP, 1),
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
        output_dtypes=[v.dtype, state_dtype],
    )
    return y, new_state


def delta_rule_replay(n: int, state, k, v, decay, beta):
    """The state after the first n of the tokens that k, v, decay and beta (B, T, ...) hold, from the state before
    them. The queries only make the output, which nothing reads: k stands in for them."""
    k, v, decay, beta = (a[:, :n] for a in (k, v, decay, beta))
    return delta_rule_kernel(k, k, v, decay, beta, state)[1]


def delta_rule_steps_kernel(q, k, v, decay, beta, state, state_dtype=mx.float32):
    """delta_rule_kernel for calls (T >= 2) that may keep only their first tokens, on one-token
    calls' layout. Also returns steps (T - 1, B, Hv, Dv, Dk): the state after each token but the
    last."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    assert T >= 2 and Dk % 32 == 0 and Hv % Hk == 0
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=state_dtype)
    if _packed_fits(q, v, decay, state_dtype):
        lanes = packed_lanes(Dk, Dv)
        return tuple(
            _packed_steps_kernel(
                inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
                template=[
                    ("InT", q.dtype),
                    ("OutT", v.dtype),
                    ("BetaT", beta.dtype),
                    ("StateT", state_dtype),
                    ("LANES", lanes),
                    ("Hk", Hk),
                    ("Hv", Hv),
                    ("Dk", Dk),
                    ("Dv", Dv),
                ],
                grid=(32, Dv // (32 // lanes), B * Hv),
                threadgroup=(32, 2, 1),
                output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk), (T - 1, B, Hv, Dv, Dk)],
                output_dtypes=[v.dtype, state_dtype, state_dtype],
            )
        )
    return tuple(
        _steps_kernel(
            inputs=[q, k, v, decay, beta, state.astype(state_dtype)],
            template=[("OutT", v.dtype), ("StateT", state_dtype), ("Hk", Hk), ("Hv", Hv), ("Dk", Dk), ("Dv", Dv)],
            grid=(32, B * Hv * Dv, 1),
            threadgroup=(32, ROWS_PER_THREADGROUP, 1),
            output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk), (T - 1, B, Hv, Dv, Dk)],
            output_dtypes=[v.dtype, state_dtype, state_dtype],
        )
    )
