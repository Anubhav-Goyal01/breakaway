"""DeltaNet from its in-projection to its out-projection in one kernel, for calls of a few
tokens: one threadgroup per (batch entry, value head), token by token. Bit-identical to the
separate ops: each part is the code of the kernel it replaces, and the decay and write strength
are MLX's ops as the graph rounds them (mlx/backend/metal/kernels/unary_ops.h, binary_ops.h,
utils.h log1p; MLX v0.32.5, MIT, Copyright Apple Inc.).
"""

import mlx.core as mx

from .delta_rule import PAIRWISE

N_READS = 4
LANES = 4  # threads per row of the state, as PACKED_LANES[(128, 128)]

_HEADER = (
    PAIRWISE
    + """
// MLX's LogAddExp (binary_ops.h), unchanged.
template <typename T>
inline T bx_logaddexp(T x, T y) {
    if (metal::isnan(x) || metal::isnan(y)) {
      return metal::numeric_limits<T>::quiet_NaN();
    }
    constexpr T inf = metal::numeric_limits<T>::infinity();
    T maxval = metal::max(x, y);
    T minval = metal::min(x, y);
    return (minval == -inf || maxval == inf)
        ? maxval
        : (maxval + log1p(metal::exp(minval - maxval)));
}

// MLX's Sigmoid (unary_ops.h), unchanged.
template <typename T>
inline T bx_sigmoid(T x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"""
)

_SOURCE = """
    constexpr int W = K - 1;
    constexpr int N = D / LANES;       // state values per thread
    constexpr int P = N / 4;
    threadgroup T qs[D];
    threadgroup T ks[D];
    threadgroup T vs[D];
    threadgroup T ys[D];

    const int S = src_shape[1];
    uint n = threadgroup_position_in_grid.z;   // batch entry * Hv + value head
    uint b = n / Hv;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);
    bool writes_qk = (hv % (Hv / Hk)) == 0;   // one of the value heads sharing hk writes its q, k windows
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sub = lane & (LANES - 1);
    uint i = sg * (32 / LANES) + lane / LANES;  // this thread's row of the state

    float s[N];
    const device float* s_in = state_in + ((size_t)n * D + i) * D + sub * N;
    for (int j = 0; j < N; j++) {
        s[j] = s_in[j];
    }

    for (int t = 0; t < S; t++) {
        size_t row = size_t(b) * S + t;
        // q, k and v for this token (deltanet_prep's code, one simdgroup each).
        if (sg < 3) {
            uint cb = sg == 0 ? hk * D : (sg == 1 ? KEY_DIM + hk * D : 2 * KEY_DIM + hv * D);
            bool writes = sg == 2 || writes_qk;
            uint c0 = cb + lane * N_READS;
            float thread_x[N_READS];
            float acc2 = 0;
            for (int ii = 0; ii < N_READS; ii++) {
                uint c = c0 + ii;
                float acc = 0.0;
                for (int j = 0; j < K; ++j) {
                    int p = t + j;
                    T xin = (p < W) ? past[(size_t(b) * W + p) * C + c]
                                    : src[(size_t(b) * S + (p - W)) * SRC_STRIDE + c];
                    acc += static_cast<float>(xin) * w[c * K + j];
                }
                T cv = static_cast<T>(acc);
                auto e = 1 / (1 + metal::precise::exp(metal::abs(cv)));
                T sgm = (cv < 0) ? e : 1 - e;
                T y = cv * sgm;
                thread_x[ii] = y;
                acc2 += thread_x[ii] * thread_x[ii];
                if (sg == 2) {
                    vs[lane * N_READS + ii] = y;
                }
                if (writes) {
                    T xnew = src[row * SRC_STRIDE + c];
                    conv_in[(size_t(b) * (W + S) + W + t) * C + c] = xnew;
                    if (t == 0) {
                        for (int pp = 0; pp < W; pp++) {
                            conv_in[(size_t(b) * (W + S) + pp) * C + c] = past[(size_t(b) * W + pp) * C + c];
                        }
                        for (int j = 0; j < W; j++) {
                            int p = S + j;
                            window[(size_t(b) * W + j) * C + c] = (p < W) ? past[(size_t(b) * W + p) * C + c]
                                                                          : src[(size_t(b) * S + (p - W)) * SRC_STRIDE + c];
                        }
                    }
                }
            }
            if (sg < 2) {
                acc2 = simd_sum(acc2);
                acc2 = simd_sum(lane == 0 ? acc2 : 0.0f);  // the second level over one simdgroup
                float inv_mean = metal::precise::rsqrt(acc2 / D + eps[0]);
                T scale = sg == 0 ? q_scale[0] : k_scale[0];
                for (int ii = 0; ii < N_READS; ii++) {
                    T normed = static_cast<T>(1) * static_cast<T>(thread_x[ii] * inv_mean);
                    T scaled = scale * normed;
                    if (sg == 0) {
                        qs[lane * N_READS + ii] = scaled;
                    } else {
                        ks[lane * N_READS + ii] = scaled;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The write strength and the decay, as the model's ops round them.
        T beta = bx_sigmoid<T>(b_src[row * B_STRIDE + B_OFF + hv]);
        T x1 = a_src[row * A_STRIDE + A_OFF + hv] + dt_bias[hv];
        T sp = bx_logaddexp<T>(x1, T(0));
        float na = -metal::precise::exp(static_cast<float>(A_log[hv]));
        float decay = metal::precise::exp(na * static_cast<float>(sp));

        // The delta rule (delta_rule.py's packed kernel).
        float part[P];
        for (int pb = 0; pb < P; pb++) {
            float acc = 0.0f;
            for (int e = pb * 4; e < pb * 4 + 4; e++) {
                s[e] = s[e] * decay;
                acc += s[e] * static_cast<float>(ks[sub * N + e]);
            }
            part[pb] = acc;
        }
        float kv = pairwise_sum<P>(part);
        for (int o = 1; o < LANES; o *= 2) {
            kv += simd_shuffle_xor(kv, o);
        }
        float d = (static_cast<float>(vs[i]) - kv) * static_cast<float>(beta);
        for (int pb = 0; pb < P; pb++) {
            float acc = 0.0f;
            for (int e = pb * 4; e < pb * 4 + 4; e++) {
                s[e] = s[e] + static_cast<float>(ks[sub * N + e]) * d;
                acc += s[e] * static_cast<float>(qs[sub * N + e]);
            }
            part[pb] = acc;
        }
        float yv = pairwise_sum<P>(part);
        for (int o = 1; o < LANES; o *= 2) {
            yv += simd_shuffle_xor(yv, o);
        }
        if (sub == 0) {
            ys[i] = static_cast<T>(yv);
        }
        WRITE_STEPS
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The output norm and gate (deltanet_prep.norm_gate's code).
        if (sg == 0) {
            float acc = 0;
            float thread_x[N_READS];
            for (int ii = 0; ii < N_READS; ii++) {
                thread_x[ii] = ys[lane * N_READS + ii];
                acc += thread_x[ii] * thread_x[ii];
            }
            acc = simd_sum(acc);
            acc = simd_sum(lane == 0 ? acc : 0.0f);
            float inv_mean = metal::precise::rsqrt(acc / D + eps_n[0]);
            size_t zbase = row * Z_STRIDE + Z_OFF + hv * D + lane * N_READS;
            for (int ii = 0; ii < N_READS; ii++) {
                T normed = norm_w[lane * N_READS + ii] * static_cast<T>(thread_x[ii] * inv_mean);
                float zf = static_cast<float>(z_src[zbase + ii]);
                auto e = 1 / (1 + metal::precise::exp(metal::abs(zf)));
                float sgz = (zf < 0) ? e : 1 - e;
                out[(row * Hv + hv) * D + lane * N_READS + ii] = static_cast<T>(static_cast<float>(normed) * sgz);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* s_out = state_out + ((size_t)n * D + i) * D + sub * N;
    for (int j = 0; j < N; j++) {
        s_out[j] = s[j];
    }
"""

_STEPS = """
        if (t < S - 1) {
            device float* s_step = steps + (((size_t)t * state_in_shape[0] * Hv + n) * D + i) * D + sub * N;
            for (int j = 0; j < N; j++) {
                s_step[j] = s[j];
            }
        }"""

# What the delta rule reads, for a replay of the first tokens (delta_rule.delta_rule_replay).
_RECORD = """
        if (sg == 0) {
            for (int ii = 0; ii < N_READS; ii++) {
                uint c = lane * N_READS + ii;
                v_rows[(row * Hv + hv) * D + c] = vs[c];
                if (writes_qk) {
                    k_rows[(row * Hk + hk) * D + c] = ks[c];
                }
            }
            if (lane == 0) {
                decay_rows[row * Hv + hv] = decay;
                beta_rows[row * Hv + hv] = beta;
            }
        }"""

_INPUTS = [
    "src",
    "past",
    "w",
    "eps",
    "q_scale",
    "k_scale",
    "z_src",
    "b_src",
    "a_src",
    "A_log",
    "dt_bias",
    "state_in",
    "norm_w",
    "eps_n",
]
_kernel = mx.fast.metal_kernel(
    name="deltanet_step",
    input_names=_INPUTS,
    output_names=["out", "state_out", "window", "conv_in"],
    source=_SOURCE.replace("WRITE_STEPS", ""),
    header=_HEADER,
)
_steps_kernel = mx.fast.metal_kernel(
    name="deltanet_step_steps",
    input_names=_INPUTS,
    output_names=["out", "state_out", "window", "conv_in", "steps"],
    source=_SOURCE.replace("WRITE_STEPS", _STEPS),
    header=_HEADER,
)

_inputs_kernel = mx.fast.metal_kernel(
    name="deltanet_step_inputs",
    input_names=_INPUTS,
    output_names=["out", "state_out", "window", "conv_in", "k_rows", "v_rows", "decay_rows", "beta_rows"],
    source=_SOURCE.replace("WRITE_STEPS", _RECORD),
    header=_HEADER,
)

MAX_TOKENS = 8


def fits(S: int, key_dim: int, n_k: int, n_v: int, dk: int, dv: int, kernel: int, dtype, state) -> bool:
    """Whether the kernel takes this call: up to MAX_TOKENS tokens, heads of 128, bf16 or fp16
    activations, a float32 state."""
    return (
        1 <= S <= MAX_TOKENS
        and dk == dv == 128
        and key_dim == n_k * dk
        and n_v % n_k == 0
        and kernel >= 2
        and dtype in (mx.bfloat16, mx.float16)
        and (state is None or state.dtype == mx.float32)
    )


def deltanet_step(
    src,
    past,
    conv_w,
    key_dim,
    n_k,
    n_v,
    d,
    eps,
    q_scale,
    k_scale,
    z,
    b,
    a,
    A_log,
    dt_bias,
    state,
    norm_w,
    eps_n,
    steps: bool = False,
    inputs: bool = False,
):
    """src (B, S, >= conv_dim), qkv inputs in its first conv_dim columns; past (B, kernel - 1,
    conv_dim); z, b, a: (array (B, S, .), column offset) each; state (B, n_v, d, d) float32 or
    None. Returns (out (B, S, n_v * d), new state, next window, joined window), plus with steps
    the state after each token but the last, or with inputs the k, v, decay and beta of every token."""
    B, S, stride = src.shape
    conv_dim, K = conv_w.shape[0], conv_w.shape[1]
    T = src.dtype
    if state is None:
        state = mx.zeros((B, n_v, d, d), dtype=mx.float32)
    (z_src, z_off), (b_src, b_off), (a_src, a_off) = z, b, a
    outs = [(B, S, n_v * d), (B, n_v, d, d), (B, K - 1, conv_dim), (B, K - 1 + S, conv_dim)]
    dts = [T, mx.float32, T, T]
    if steps:
        outs.append((S - 1, B, n_v, d, d))
        dts.append(mx.float32)
    elif inputs:
        outs += [(B, S, n_k, d), (B, S, n_v, d), (B, S, n_v), (B, S, n_v)]
        dts += [T, T, mx.float32, T]
    return tuple(
        (_steps_kernel if steps else _inputs_kernel if inputs else _kernel)(
            inputs=[
                src,
                past,
                conv_w,
                mx.array([eps], dtype=mx.float32),
                mx.array([q_scale], dtype=T),
                mx.array([k_scale], dtype=T),
                z_src,
                b_src,
                a_src,
                A_log,
                dt_bias,
                state,
                norm_w,
                mx.array([eps_n], dtype=mx.float32),
            ],
            template=[
                ("T", T),
                ("C", conv_dim),
                ("K", K),
                ("D", d),
                ("KEY_DIM", key_dim),
                ("Hk", n_k),
                ("Hv", n_v),
                ("N_READS", N_READS),
                ("LANES", LANES),
                ("SRC_STRIDE", stride),
                ("Z_STRIDE", z_src.shape[-1]),
                ("Z_OFF", z_off),
                ("B_STRIDE", b_src.shape[-1]),
                ("B_OFF", b_off),
                ("A_STRIDE", a_src.shape[-1]),
                ("A_OFF", a_off),
            ],
            grid=(32, d // (32 // LANES), B * n_v),
            threadgroup=(32, d // (32 // LANES), 1),
            output_shapes=outs,
            output_dtypes=dts,
        )
    )
