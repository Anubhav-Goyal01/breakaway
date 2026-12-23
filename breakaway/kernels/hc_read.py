"""A hyper-connection read (GatedResidual.read) for one-row calls in two kernels: hc_down (add,
norm of every stream, down product) and hc_mix (silu gate, up product, mix, write weights).
Bit-identical to the separate ops for calls whose products MLX runs one row at a time:
kernels/streams.py's norm, qmv_fast_impl's arithmetic and, for inputs of 64, qmv_quad_impl's
(quantized.cpp dispatch_qmv), each step rounded to T where the ops do (MLX's Sigmoid, unary_ops.h).
read_rows does the same for the 2 to 4 rows of a decode round, whose products MLX runs together as qmv_wide.
"""

import mlx.core as mx

from . import indexed_attention, qmv
from .streams import N_READS

_DOWN_SOURCE = """
    constexpr int SIMD_SIZE = 32;
    constexpr int NSG = D / N_READS / SIMD_SIZE;  // simdgroups per threadgroup
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];
    threadgroup T tg_normed[STREAMS * D];

    uint tg = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint lid = thread_position_in_threadgroup.x;
    uint simd_lane_id = thread_index_in_simdgroup;
    uint simd_group_id = simdgroup_index_in_threadgroup;

    for (int s = 0; s < STREAMS; s++) {
        size_t base = (size_t(row) * STREAMS + s) * D + lid * N_READS;
        float acc = 0;
        float thread_x[N_READS];
        for (int i = 0; i < N_READS; i++) {
            T v = h[base + i];
            ADD_RESIDUAL
            thread_x[i] = v;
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
            T normed = static_cast<T>(1) * static_cast<T>(thread_x[i] * local_inv_mean[0]);
            T y = normed * weight[s * D + lid * N_READS + i];
            tg_normed[s * D + lid * N_READS + i] = y;
            if (tg == 0) {
                out[base + i] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int r = int(tg) * NSG + int(simd_group_id);
    if (r < NDOWN) {
        int rows[1] = {r};
        float v[1];
        bx_rows<T, GS, BITS, 1>((const device uint8_t*)w, scales, biases, (const threadgroup T*)tg_normed,
                               STREAMS * D, rows, simd_lane_id, v);
        if (simd_lane_id == 0) {
            down[size_t(row) * NDOWN + r] = T(v[0]);
        }
    }
"""

# kernels/streams.py's residual add; only the first threadgroup writes the new streams.
_RESIDUAL = """
            T scaled = static_cast<T>(x[size_t(row) * D + lid * N_READS + i]) * inject[row * STREAMS + s];
            v = v + scaled;
            if (tg == 0) {
                h_out[base + i] = v;
            }"""

_MIX_SOURCE = """
    uint row = threadgroup_position_in_grid.y;
    uint quad_gid = thread_index_in_simdgroup / 4;
    uint quad_lid = thread_index_in_simdgroup % 4;
    uint c = threadgroup_position_in_grid.x * 8 + quad_gid;  // the channel: one per quad
    constexpr int VPT = LOWRANK / 4;
    const device T* dr = down + size_t(row) * NDOWN;

    // The low-rank gate: silu(down / STREAMS), this thread's VPT inputs.
    T xs[VPT];
    for (int i = 0; i < VPT; i++) {
        T a = T(float(dr[quad_lid * VPT + i]) / float(STREAMS));
        auto y = 1 / (1 + metal::precise::exp(metal::abs(a)));
        T sg = T((a < 0) ? y : 1 - y);
        xs[i] = T(float(a) * float(sg));
    }
    float x_thread[VPT];
    float sum = bx_load_vector<T, float, VPT, BITS, const thread T*>(xs, x_thread);

    // The up product's rows for this channel (one per stream), then the mix.
    constexpr int ROW_W = LOWRANK * BITS / 8;
    constexpr int ROW_G = LOWRANK / GS;
    T g[STREAMS];
    for (int s = 0; s < STREAMS; s++) {
        size_t o = size_t(s) * D + c;
        g[s] = T(bx_quad_row<T, GS, BITS, LOWRANK>(
            (const device uint8_t*)w + o * ROW_W, scales + o * ROW_G, biases + o * ROW_G, x_thread, sum, quad_lid));
    }
    if (quad_lid == 0) {
        size_t base = size_t(row) * STREAMS * D + c;
        T total = T(0);
        for (int s = 0; s < STREAMS; s++) {
            T gs = g[s];
            T y = 1 / (1 + metal::precise::exp(metal::abs(gs)));
            T wt = (gs < 0) ? y : 1 - y;
            T part = wt * normed[base + s * D];
            total = (s == 0) ? T(0) + part : part + total;
        }
        mixed[size_t(row) * D + c] = total * scale[0];
    }
    WRITE_INJECT
"""

# For an up-product input MLX runs as qmv_fast (Qwen4: 256): one simdgroup per channel.
_MIX_SG_SOURCE = """
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint c = threadgroup_position_in_grid.x * MIX_SG + simdgroup_index_in_threadgroup;
    const device T* dr = down + size_t(row) * NDOWN;

    // The low-rank gate: silu(down / STREAMS), all LOWRANK inputs, shared.
    threadgroup T xs[LOWRANK];
    for (uint i = thread_position_in_threadgroup.x; i < LOWRANK; i += MIX_SG * 32) {
        T a = T(float(dr[i]) / float(STREAMS));
        auto y = 1 / (1 + metal::precise::exp(metal::abs(a)));
        T sg = T((a < 0) ? y : 1 - y);
        xs[i] = T(float(a) * float(sg));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The up product's rows for this channel (one per stream), then the mix.
    int rows[STREAMS];
    for (int s = 0; s < STREAMS; s++) {
        rows[s] = s * D + int(c);
    }
    float acc[STREAMS];
    bx_rows<T, GS, BITS, STREAMS, const threadgroup T*>(
        (const device uint8_t*)w, scales, biases, xs, LOWRANK, rows, lane, acc);
    if (lane == 0) {
        size_t base = size_t(row) * STREAMS * D + c;
        T total = T(0);
        for (int s = 0; s < STREAMS; s++) {
            T gs = T(acc[s]);
            T y = 1 / (1 + metal::precise::exp(metal::abs(gs)));
            T wt = (gs < 0) ? y : 1 - y;
            T part = wt * normed[base + s * D];
            total = (s == 0) ? T(0) + part : part + total;
        }
        mixed[size_t(row) * D + c] = total * scale[0];
    }
    WRITE_INJECT
"""
MIX_SG = 8

# The write weights: 2 * sigmoid(down[LOWRANK + s] / STREAMS).
_INJECT = """
    if (threadgroup_position_in_grid.x == 0 && thread_position_in_threadgroup.x < STREAMS) {
        int s = int(thread_position_in_threadgroup.x);
        T a = T(float(dr[LOWRANK + s]) / float(STREAMS));
        auto y = 1 / (1 + metal::precise::exp(metal::abs(a)));
        T sg = T((a < 0) ? y : 1 - y);
        inject[size_t(row) * STREAMS + s] = T(2.0f * float(sg));
    }"""

_down_add = mx.fast.metal_kernel(
    name="hc_down_add",
    input_names=["h", "x", "inject", "weight", "eps", "w", "scales", "biases"],
    output_names=["h_out", "out", "down"],
    source=_DOWN_SOURCE.replace("ADD_RESIDUAL", _RESIDUAL),
    header=qmv.HEADER,
)
_down = mx.fast.metal_kernel(
    name="hc_down",
    input_names=["h", "weight", "eps", "w", "scales", "biases"],
    output_names=["out", "down"],
    source=_DOWN_SOURCE.replace("ADD_RESIDUAL", ""),
    header=qmv.HEADER,
)
_mix_inject = mx.fast.metal_kernel(
    name="hc_mix_inject",
    input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed", "inject"],
    source=_MIX_SOURCE.replace("WRITE_INJECT", _INJECT),
    header=qmv.HEADER,
)
_mix = mx.fast.metal_kernel(
    name="hc_mix",
    input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed"],
    source=_MIX_SOURCE.replace("WRITE_INJECT", ""),
    header=qmv.HEADER,
)
_mix_sg_inject = mx.fast.metal_kernel(
    name="hc_mix_sg_inject",
    input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed", "inject"],
    source=_MIX_SG_SOURCE.replace("WRITE_INJECT", _INJECT),
    header=qmv.HEADER,
)
_mix_sg = mx.fast.metal_kernel(
    name="hc_mix_sg",
    input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed"],
    source=_MIX_SG_SOURCE.replace("WRITE_INJECT", ""),
    header=qmv.HEADER,
)


def _quad(lowrank: int, bits: int) -> bool:
    """Whether MLX runs the up product (input lowrank) as qmv_quad (dispatch_qmv)."""
    return lowrank in (64, 128) and bits in (2, 4, 8)


def fits(h: mx.array, d: int, down, up, lowrank: int) -> bool:
    """Whether read() takes these shapes. down, up: ((w, scales, biases), group_size, bits)."""
    (wd, sd, bd), gs_d, bits_d = down
    (wu, su, bu), gs_u, bits_u = up
    streams = h.shape[-1] // d if d else 0
    return (
        h.dtype in (mx.bfloat16, mx.float16)
        and d % (N_READS * 32) == 0
        and d // N_READS <= 1024
        and h.shape[-1] == streams * d
        and bits_d in qmv.BITS
        and h.shape[-1] % qmv.block(bits_d) == 0
        and bits_u in qmv.BITS
        and gs_u in (32, 64, 128)
        and lowrank % gs_u == 0
        and (
            (_quad(lowrank, bits_u) and (lowrank // 4) <= gs_u)
            or (not _quad(lowrank, bits_u) and lowrank % qmv.block(bits_u) == 0 and d % MIX_SG == 0)
        )
        and all(a.dtype == h.dtype for a in (sd, bd, su, bu))
        and wd.shape[-1] * 32 // bits_d == h.shape[-1]
        and wu.shape[0] == h.shape[-1]
        and wu.shape[-1] * 32 // bits_u == lowrank
        and wd.shape[0] in (lowrank, lowrank + streams)
    )


def read(
    h: mx.array,
    norm_weight: mx.array,
    eps: float,
    d: int,
    down,
    up,
    lowrank: int,
    x: mx.array | None = None,
    inject: mx.array | None = None,
):
    """GatedResidual.read: h (..., streams * d); with x (..., d) and inject (..., streams),
    first the pending add. down, up: ((w, scales, biases), group_size, bits). Returns
    (h, normed, mixed, inject): inject None when the down product has no write rows."""
    streams = h.shape[-1] // d
    lead = h.shape[:-1]
    R = h.size // h.shape[-1]
    (wd, sd, bd), gs_d, bits_d = down
    (wu, su, bu), gs_u, bits_u = up
    ndown = wd.shape[0]
    threads = d // N_READS
    eps_arr = mx.array([eps], dtype=mx.float32)
    tgs = -(-ndown // (threads // 32))
    kw = dict(
        template=[
            ("T", h.dtype),
            ("STREAMS", streams),
            ("D", d),
            ("N_READS", N_READS),
            ("NDOWN", ndown),
            ("GS", gs_d),
            ("BITS", bits_d),
        ],
        grid=(tgs * threads, R, 1),
        threadgroup=(threads, 1, 1),
    )
    if x is not None:
        h, normed, dn = _down_add(
            inputs=[h, x, inject, norm_weight, eps_arr, wd, sd, bd],
            output_shapes=[h.shape, h.shape, (R, ndown)],
            output_dtypes=[h.dtype] * 3,
            **kw,
        )
    else:
        normed, dn = _down(
            inputs=[h, norm_weight, eps_arr, wd, sd, bd],
            output_shapes=[h.shape, (R, ndown)],
            output_dtypes=[h.dtype] * 2,
            **kw,
        )
    scale = mx.array([1 / streams], dtype=h.dtype)
    with_inject = ndown > lowrank
    template = [
        ("T", h.dtype),
        ("STREAMS", streams),
        ("D", d),
        ("NDOWN", ndown),
        ("LOWRANK", lowrank),
        ("GS", gs_u),
        ("BITS", bits_u),
    ]
    if _quad(lowrank, bits_u):  # a quad per channel, 8 per simdgroup
        kernel, grid, tg = (_mix_inject if with_inject else _mix), (d // 8 * 32, R, 1), (32, 1, 1)
    else:  # a simdgroup per channel, MIX_SG per threadgroup
        kernel, grid, tg = (_mix_sg_inject if with_inject else _mix_sg), (d * 32, R, 1), (MIX_SG * 32, 1, 1)
        template.append(("MIX_SG", MIX_SG))
    out = kernel(
        inputs=[dn, normed, scale, wu, su, bu],
        template=template,
        grid=grid,
        threadgroup=tg,
        output_shapes=[(*lead, d)] + ([(*lead, streams)] if with_inject else []),
        output_dtypes=[h.dtype] * (2 if with_inject else 1),
    )
    return h, normed, out[0], (out[1] if with_inject else None)


# A threadgroup computes 16 rows of the down product for every row of h. All rows' normed streams would not fit in
# threadgroup memory, so it norms and multiplies one stream at a time, in the order qmv_wide adds the groups.
_ROWS_DOWN_SOURCE = """
    constexpr int SIMD_SIZE = 32;
    constexpr int NSG = 4;
    constexpr int SUMS = D / N_READS / SIMD_SIZE;  // simdgroups of MLX's norm; each one here does several
    constexpr int GROUPS = D / GS;
    threadgroup T tg_x[ROWS * D];
    threadgroup float local_sums[ROWS * SIMD_SIZE];
    threadgroup float local_inv_mean[ROWS];

    uint tg = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int r = int(tg) * NSG * 4 + int(sg) * 4 + int(lane / 8);  // 8 lanes a row
    size_t g0 = size_t(min(r, NDOWN - 1)) * STREAMS * GROUPS;
    float result[ROWS] = {0};

    for (int s = 0; s < STREAMS; s++) {
        for (uint sum = sg; sum < SUMS; sum += NSG) {
            uint lid = sum * SIMD_SIZE + lane;
            for (uint row = 0; row < ROWS; row++) {
                size_t base = (size_t(row) * STREAMS + s) * D + lid * N_READS;
                float acc = 0;
                for (int i = 0; i < N_READS; i++) {
                    T v = h[base + i];
                    ADD_RESIDUAL
                    tg_x[row * D + lid * N_READS + i] = v;
                    float f = v;
                    acc += f * f;
                }
                acc = simd_sum(acc);
                if (lane == 0) {
                    local_sums[row * SIMD_SIZE + sum] = acc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < ROWS) {
            float acc = simd_sum(lane < SUMS ? local_sums[sg * SIMD_SIZE + lane] : 0.0f);
            if (lane == 0) {
                local_inv_mean[sg] = metal::precise::rsqrt(acc / D + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sum = sg; sum < SUMS; sum += NSG) {
            uint at = (sum * SIMD_SIZE + lane) * N_READS;
            for (uint row = 0; row < ROWS; row++) {
                for (int i = 0; i < N_READS; i++) {
                    float f = tg_x[row * D + at + i];
                    T normed = static_cast<T>(1) * static_cast<T>(f * local_inv_mean[row]);
                    T y = normed * weight[s * D + at + i];
                    tg_x[row * D + at + i] = y;
                    if (tg == 0) {
                        out[(size_t(row) * STREAMS + s) * D + at + i] = y;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int g = lane % 8; g < GROUPS; g += 8) {
            size_t j = g0 + s * GROUPS + g;
            bx_wide_group<T, GS, BITS, ROWS>(
                w + j * (GS * BITS / 32), scales[j], biases[j], tg_x + g * GS, D, result);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int v = 0; v < ROWS; v++) {
        result[v] += simd_shuffle_down(result[v], 4);
        result[v] += simd_shuffle_down(result[v], 2);
        result[v] += simd_shuffle_down(result[v], 1);
        if (lane % 8 == 0 && r < NDOWN) {
            down[v * NDOWN + r] = T(result[v]);
        }
    }
"""

# The up product's 4 groups take a quad per (channel, stream): qmv_wide's other 4 lanes would add zeros.
_ROWS_MIX_SOURCE = """
    constexpr int THREADS = MIX_SG * 32;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;

    // The low-rank gate: silu(down / STREAMS), all rows' inputs, shared.
    threadgroup T xs[ROWS * LOWRANK];
    for (uint i = tid; i < ROWS * LOWRANK; i += THREADS) {
        T a = T(float(down[(i / LOWRANK) * NDOWN + i % LOWRANK]) / float(STREAMS));
        auto y = 1 / (1 + metal::precise::exp(metal::abs(a)));
        T sg = T((a < 0) ? y : 1 - y);
        xs[i] = T(float(a) * float(sg));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = threadgroup_position_in_grid.x * MIX_SG * 2 + simdgroup_index_in_threadgroup * 2 + lane / 16;
    uint g = lane % 4;
    size_t o = size_t((lane / 4) % 4) * D + c;
    size_t j = o * 4 + g;
    float result[ROWS] = {0};
    bx_wide_group<T, GS, BITS, ROWS>(w + j * (GS * BITS / 32), scales[j], biases[j], xs + g * GS, LOWRANK, result);

    for (int row = 0; row < ROWS; row++) {
        result[row] += simd_shuffle_down(result[row], 2);
        result[row] += simd_shuffle_down(result[row], 1);
        T gs = T(result[row]);
        T y = 1 / (1 + metal::precise::exp(metal::abs(gs)));
        T wt = (gs < 0) ? y : 1 - y;
        T part = wt * normed[size_t(row) * STREAMS * D + o];
        float p0 = part;
        float p1 = simd_shuffle_down(p0, 4);
        float p2 = simd_shuffle_down(p0, 8);
        float p3 = simd_shuffle_down(p0, 12);
        if (lane % 16 == 0) {
            T total = T(0) + part;
            total = T(p1) + total;
            total = T(p2) + total;
            total = T(p3) + total;
            mixed[size_t(row) * D + c] = total * scale[0];
        }
    }
    WRITE_INJECT
"""

_ROWS_INJECT = """
    if (threadgroup_position_in_grid.x == 0 && tid < ROWS * STREAMS) {
        T a = T(float(down[(tid / STREAMS) * NDOWN + LOWRANK + tid % STREAMS]) / float(STREAMS));
        auto y = 1 / (1 + metal::precise::exp(metal::abs(a)));
        T sg = T((a < 0) ? y : 1 - y);
        inject[tid] = T(2.0f * float(sg));
    }"""

_rows_down_add = mx.fast.metal_kernel(
    name="hc_rows_down_add",
    input_names=["h", "x", "inject", "weight", "eps", "w", "scales", "biases"],
    output_names=["h_out", "out", "down"],
    source=_ROWS_DOWN_SOURCE.replace("ADD_RESIDUAL", _RESIDUAL),
    header=qmv.WIDE,
)
_rows_down = mx.fast.metal_kernel(
    name="hc_rows_down",
    input_names=["h", "weight", "eps", "w", "scales", "biases"],
    output_names=["out", "down"],
    source=_ROWS_DOWN_SOURCE.replace("ADD_RESIDUAL", ""),
    header=qmv.WIDE,
)
_rows_mix_inject = mx.fast.metal_kernel(
    name="hc_rows_mix_inject",
    input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed", "inject"],
    source=_ROWS_MIX_SOURCE.replace("WRITE_INJECT", _ROWS_INJECT),
    header=qmv.WIDE,
)
_rows_mix = mx.fast.metal_kernel(
    name="hc_rows_mix",
    input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed"],
    source=_ROWS_MIX_SOURCE.replace("WRITE_INJECT", ""),
    header=qmv.WIDE,
)


def fits_rows(h: mx.array, d: int, down, up, lowrank: int) -> bool:
    """Whether read_rows() takes these shapes and MLX would run both products as qmv_wide: 2 to 4 rows on M3 and
    later, below the sizes it gives qmv_mma (quantized.cpp's dispatch_qmm_t)."""
    (wd, sd, bd), gs_d, bits_d = down
    (wu, su, bu), gs_u, bits_u = up
    return (
        indexed_attention.gpu_generation() >= 15
        and h.dtype in (mx.bfloat16, mx.float16)
        and h.ndim >= 2
        and 2 <= h.shape[-2] <= 4
        and h.size == h.shape[-2] * h.shape[-1]
        and h.shape[-1] == 4 * d
        and d % 512 == 0
        and d <= 2048  # 4 rows of a stream in threadgroup memory
        and gs_d == gs_u == 64
        and bits_d in (4, 6, 8)
        and bits_u in (4, 6, 8)
        and lowrank == 256
        and all(a.dtype == h.dtype for a in (sd, bd, su, bu))
        and wd.shape[-1] * 32 // bits_d == 4 * d
        and wu.shape[0] == 4 * d
        and wu.shape[-1] * 32 // bits_u == lowrank
        and wd.shape[0] in (lowrank, lowrank + 4)
    )


def read_rows(
    h: mx.array,
    norm_weight: mx.array,
    eps: float,
    d: int,
    down,
    up,
    lowrank: int,
    x: mx.array | None = None,
    inject: mx.array | None = None,
):
    """read() for 2 to 4 rows, each weight read once for all of them. Returns (h, mixed, inject)."""
    streams = h.shape[-1] // d
    lead = h.shape[:-1]
    rows = h.shape[-2]
    (wd, sd, bd), gs_d, bits_d = down
    (wu, su, bu), gs_u, bits_u = up
    ndown = wd.shape[0]
    template = [("T", h.dtype), ("ROWS", rows), ("STREAMS", streams), ("D", d), ("NDOWN", ndown)]
    kw = dict(
        template=[*template, ("N_READS", N_READS), ("GS", gs_d), ("BITS", bits_d)],
        grid=(-(-ndown // 16) * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    eps_arr = mx.array([eps], dtype=mx.float32)
    if x is not None:
        h, normed, dn = _rows_down_add(
            inputs=[h, x, inject, norm_weight, eps_arr, wd, sd, bd],
            output_shapes=[h.shape, h.shape, (rows, ndown)],
            output_dtypes=[h.dtype] * 3,
            **kw,
        )
    else:
        normed, dn = _rows_down(
            inputs=[h, norm_weight, eps_arr, wd, sd, bd],
            output_shapes=[h.shape, (rows, ndown)],
            output_dtypes=[h.dtype] * 2,
            **kw,
        )
    with_inject = ndown > lowrank
    out = (_rows_mix_inject if with_inject else _rows_mix)(
        inputs=[dn, normed, mx.array([1 / streams], dtype=h.dtype), wu, su, bu],
        template=[*template, ("LOWRANK", lowrank), ("GS", gs_u), ("BITS", bits_u), ("MIX_SG", MIX_SG)],
        grid=(d * 16, 1, 1),  # a simdgroup per 2 channels
        threadgroup=(MIX_SG * 32, 1, 1),
        output_shapes=[(*lead, d)] + ([(*lead, streams)] if with_inject else []),
        output_dtypes=[h.dtype] * (2 if with_inject else 1),
    )
    return h, out[0], (out[1] if with_inject else None)
