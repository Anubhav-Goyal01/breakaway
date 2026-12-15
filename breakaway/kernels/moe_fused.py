"""A mixture-of-experts block for one-row calls in two kernels after the router's
scores: the experts' input side with the routing, then their output side with the
weighted sum.

    moe_in:  per token, the top k and their softmax weights (kernels/router.py's
             functions); each picked expert's gate and up rows, silu(gate) * up; the
             shared expert's gate and up rows, silu(gate) * up; its gate logit
    moe_out: per output value, each picked expert's down row and the shared expert's
             down row, then the tail of kernels/moe_tail.py

As separate ops that is the route, a stacked gather_qmm, a silu-multiply, a stacked
quantized_matmul, a silu-multiply, a gather_qmm, a quantized_matmul and the tail:
eight launches per layer after the scores. Here: two (three with the scores).

Bit-identical to those ops for calls whose every product MLX runs as its one-row
matrix-vector kernel (decode steps, and checking calls built one row at a time):
- every product is MLX's qmv_fast_impl arithmetic for its row (mlx/backend/metal/
  kernels/quantized.h, MLX v0.32.5, MIT, Copyright Apple Inc.): the same lane split
  of the input, the same per-block load_vector and qdot (copied below), the same
  simd_sum, rounded to T as MLX writes it. MLX groups 4 rows per simdgroup; rows
  never share partial sums, so grouping 8 (gate and up) changes no bits.
- silu(g) * u: MLX's Sigmoid (unary_ops.h) on T, then two T multiplies, each
  rounded, as the separate ops round them.
- the tail: kernels/moe_tail.py's, on the same T values.
"""

import mlx.core as mx

from . import qmv, router

# Rows (tokens) in the call: x's size over D, read at run time so a new row count
# does not build a new kernel.
_ROWS = """
    int R = 1;
    for (int i = 0; i < int(x_ndim) - 1; i++) {
        R *= x_shape[i];
    }
"""

# One simdgroup per job; 2 per threadgroup (as MLX's qmv). Every job routes its token
# first (kernels/router.py's route_pick on the router's scores); per token r:
#   routed j, block b: rows 4b..4b+3 of picked expert j's gate and up -> act[r, j, 4b..]
#   shared block b: rows 4b.. of the shared gate and up -> shared_act[r, 4b..]
#   the last: the shared gate logit (row 2 * IS of the shared stack) -> gate[r], and
#   the route itself (route_softmax's weights, the picks) -> weights[r], idx[r]
_IN_SOURCE = _ROWS + """
    uint job = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    constexpr int RB = I / 4, SB = IS / 4;
    constexpr int PER_ROW = K * RB + SB + 1;
    if (job >= uint(R * PER_ROW)) {
        return;
    }
    // Block-major order: the jobs of one block b (every row's every pick, then the
    // shared expert's) run next to each other, so an expert block two rows both
    // picked is read by both at about the same time and the second read comes
    // from cache (the grouping oMLX's verify gather gets by sorting the pairs).
    // One row keeps routing order (pick-major: an expert's blocks back to back).
    uint r;
    int j;
    if (R == 1) {
        r = 0;
        j = int(job);
    } else if (job < uint(R * K * RB)) {
        int b = int(job) / (K * R), rem = int(job) % (K * R);
        r = uint(rem % R);
        j = (rem / R) * RB + b;
    } else if (job < uint(R * (K * RB + SB))) {
        int q = int(job) - R * K * RB;
        r = uint(q % R);
        j = K * RB + q / R;
    } else {
        r = job - uint(R * (K * RB + SB));
        j = K * RB + SB;
    }
    const device T* xr = x + size_t(r) * D;
    if (j < K * RB) {
        int pick = j / RB, b = j % RB;
        float picked_v;
        uint picked_e;
        route_pick<E, K>(scores + size_t(r) * E, lane, picked_v, picked_e);
        int e = int(simd_shuffle(picked_e, ushort(pick)));
        int rows[8];
        for (int i = 0; i < 4; i++) {
            rows[i] = e * I + 4 * b + i;            // gate expert e
            rows[4 + i] = (E + e) * I + 4 * b + i;  // up expert e (stacked after the E gates)
        }
        float v[8];
        bx_rows<T, GS_R, BITS_R, 8>((const device uint8_t*)w_r, s_r, b_r, xr, D, rows, lane, v);
        if (lane == 0) {
            for (int i = 0; i < 4; i++) {
                act[(size_t(r) * K + pick) * I + 4 * b + i] = bx_silu_mul<T>(T(v[i]), T(v[4 + i]));
            }
        }
    } else if (j < K * RB + SB) {
        int b = j - K * RB;
        int rows[8];
        for (int i = 0; i < 4; i++) {
            rows[i] = 4 * b + i;
            rows[4 + i] = IS + 4 * b + i;
        }
        float v[8];
        bx_rows<T, GS_S, BITS_S, 8>((const device uint8_t*)w_s, s_s, b_s, xr, D, rows, lane, v);
        if (lane == 0) {
            for (int i = 0; i < 4; i++) {
                shared_act[size_t(r) * IS + 4 * b + i] = bx_silu_mul<T>(T(v[i]), T(v[4 + i]));
            }
        }
    } else {
        int rows[1] = {2 * IS};
        float v[1];
        bx_rows<T, GS_S, BITS_S, 1>((const device uint8_t*)w_s, s_s, b_s, xr, D, rows, lane, v);
        if (lane == 0) {
            gate[r] = T(v[0]);
        }
        float picked_v;
        uint picked_e;
        route_pick<E, K>(scores + size_t(r) * E, lane, picked_v, picked_e);
        route_softmax<K, float>(picked_v, lane, weights + size_t(r) * K);
        if (lane < uint(K)) {
            idx[size_t(r) * K + lane] = picked_e;
        }
    }
"""

# One simdgroup per 4 output values of one token: each picked expert's down rows and
# the shared expert's, then moe_tail's arithmetic.
_OUT_SOURCE = """
    uint job = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    constexpr int OB = D / 4;
    int R = int(gate_shape[0]);
    if (job >= uint(R * OB)) {
        return;
    }
    uint r = job % uint(R);  // every row's block d0 together (see moe_in)
    int d0 = 4 * int(job / uint(R));
    T routed[K][4];
    for (int pick = 0; pick < K; pick++) {
        int e = int(idx[size_t(r) * K + pick]);
        int rows[4];
        for (int i = 0; i < 4; i++) {
            rows[i] = e * D + d0 + i;
        }
        float v[4];
        bx_rows<T, GS_D, BITS_D, 4>((const device uint8_t*)w_d, s_d, b_d, act + (size_t(r) * K + pick) * I, I, rows, lane, v);
        for (int i = 0; i < 4; i++) {
            routed[pick][i] = T(v[i]);
        }
    }
    int srows[4];
    for (int i = 0; i < 4; i++) {
        srows[i] = d0 + i;
    }
    float sv[4];
    bx_rows<T, GS_SD, BITS_SD, 4>((const device uint8_t*)w_sd, s_sd, b_sd, shared_act + size_t(r) * IS, IS, srows, lane, sv);
    if (lane == 0) {
        T g = gate[r];
        auto s = 1 / (1 + metal::precise::exp(metal::abs(g)));
        T sg = T((g < 0) ? s : 1 - s);
        for (int i = 0; i < 4; i++) {
            float p[K];
            for (int pick = 0; pick < K; pick++) {
                p[pick] = float(routed[pick][i]) * weights[size_t(r) * K + pick];
            }
            float acc = 0.0f;
            for (int pick = 0; pick < K; pick++) {
                acc += p[pick];
            }
            T rt = T(acc);
            T sh = T(float(sg) * float(T(sv[i])));
            out[size_t(r) * D + d0 + i] = T(float(rt) + float(sh));
        }
    }
"""

_in = mx.fast.metal_kernel(
    name="moe_in", input_names=["x", "scores", "w_r", "s_r", "b_r", "w_s", "s_s", "b_s"],
    output_names=["act", "shared_act", "gate", "weights", "idx"], source=_IN_SOURCE, header=router.HEADER + qmv.HEADER,
)
_out = mx.fast.metal_kernel(
    name="moe_out", input_names=["act", "shared_act", "gate", "idx", "weights", "w_d", "s_d", "b_d", "w_sd", "s_sd", "b_sd"],
    output_names=["out"], source=_OUT_SOURCE, header=qmv.HEADER,
)

_BITS = (4, 5, 8)


def _block(bits: int) -> int:
    pack = 8 if bits == 5 else 32 // bits
    return pack * 2 * 32


def fits(x: mx.array, scores: mx.array, k: int, gate_up, shared_in, down, shared_down) -> bool:
    """Shapes and widths these kernels take: each product's input a multiple of its
    qmv_fast block, row counts in groups of 4, bit widths 4, 5 or 8, scales and biases
    in x's dtype (bf16 or fp16; MLX casts them to it), the router's float32 scores."""
    mats = [gate_up, shared_in, down, shared_down]
    if x.dtype not in (mx.bfloat16, mx.float16) or scores.dtype != mx.float32 or not router.fits(scores, k) or k > 16:
        return False
    if any(b not in _BITS or s.dtype != x.dtype or bb.dtype != x.dtype for (_, s, bb), _, b in mats):
        return False
    (wr, *_), _, bits_r = gate_up
    (ws, *_), _, bits_s = shared_in
    (wd, *_), _, bits_d = down
    (wsd, *_), _, bits_sd = shared_down
    D = x.shape[-1]
    I = wd.shape[-1] * 32 // bits_d
    IS = wsd.shape[-1] * 32 // bits_sd
    return (
        D % _block(bits_r) == 0 and D % _block(bits_s) == 0
        and I % _block(bits_d) == 0 and IS % _block(bits_sd) == 0
        and I % 4 == 0 and IS % 4 == 0 and D % 4 == 0
        and wr.shape[-2] == I and wr.shape[0] == 2 * scores.shape[-1]
        and ws.shape[-2] == 2 * IS + 1 and wd.shape[-2] == D and wsd.shape[-2] == D
        and wr.shape[-1] * 32 // bits_r == D and ws.shape[-1] * 32 // bits_s == D
    )


def moe(x: mx.array, scores: mx.array, k: int, gate_up, shared_in, down, shared_down) -> mx.array:
    """x (..., D); scores (..., E) float32, the router's. gate_up: ((w, scales, biases)
    of the stacked gate then up experts, (2E, I, .)), group_size, bits); shared_in: the
    stacked shared gate, up and gate row ((2 IS + 1, .)); down: the experts' down
    ((E, D, .)); shared_down ((D, .)). Returns (..., D): what MoE.__call__'s routing,
    experts, shared expert and tail give, each row as a one-row call gives it."""
    *lead, D = x.shape
    E = scores.shape[-1]
    R = x.size // D
    (wr, sr, br), gs_r, bits_r = gate_up
    (ws, ss, bs), gs_s, bits_s = shared_in
    (wd, sd, bd), gs_d, bits_d = down
    (wsd, ssd, bsd), gs_sd, bits_sd = shared_down
    I = wr.shape[1]
    IS = (ws.shape[0] - 1) // 2
    jobs = R * (k * (I // 4) + IS // 4 + 1)
    act, shared_act, gate, weights, idx = _in(
        inputs=[x, scores, wr, sr, br, ws, ss, bs],
        template=[("T", x.dtype), ("D", D), ("K", k), ("E", E), ("I", I), ("IS", IS),
                  ("GS_R", gs_r), ("BITS_R", bits_r), ("GS_S", gs_s), ("BITS_S", bits_s)],
        grid=(((jobs + 1) // 2) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(R, k, I), (R, IS), (R,), (R, k), (R, k)],
        output_dtypes=[x.dtype, x.dtype, x.dtype, mx.float32, mx.uint32],
    )
    jobs = R * (D // 4)
    return _out(
        inputs=[act, shared_act, gate, idx, weights, wd, sd, bd, wsd, ssd, bsd],
        template=[("T", x.dtype), ("D", D), ("K", k), ("I", I), ("IS", IS),
                  ("GS_D", gs_d), ("BITS_D", bits_d), ("GS_SD", gs_sd), ("BITS_SD", bits_sd)],
        grid=(((jobs + 1) // 2) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(*lead, D)], output_dtypes=[x.dtype],
    )[0]
