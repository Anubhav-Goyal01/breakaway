"""A hyper-connection read for one-row calls in two kernels.

GatedResidual.read as separate kernels: the residual add with the grouped norm
(kernels/streams.py), the down product, the low-rank gate's silu and the write
weights' sigmoid, the up product, and the mix (kernels/streams.py): five or more
launches, for 81 reads per token. Here:

    hc_down: the add and the norm of every stream (each threadgroup redoes them, 16 KB
             read from cache), then the down product from threadgroup memory, one
             row per simdgroup
    hc_mix:  silu of the low-rank gate, the up product (four rows per channel, one per
             stream), the mix; and the write weights

Bit-identical to the separate ops for calls whose products MLX runs one row at a
time (decode steps, checking calls built a row at a time):
- the add and the norm: kernels/streams.py's code, the same thread layout per stream.
- the down product: qmv_fast_impl's arithmetic (kernels/qmv.py bx_rows).
- the up product, inputs of 64: qmv_quad_impl's (bx_quad_row), as MLX picks it for
  K = 64 (quantized.cpp dispatch_qmv).
- each elementwise step rounds to T where the ops do: down / streams, silu as x *
  sigmoid(x) (MLX's Sigmoid, unary_ops.h), 2 * sigmoid; the mix as kernels/streams.py.
"""

import mlx.core as mx

from . import qmv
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

# The residual add, as _add_to_streams rounds it (kernels/streams.py); only the first
# threadgroup writes the new streams.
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

# The mix where the up product's input is a multiple of qmv_fast's block (Qwen4: low
# rank 256): MLX runs it as qmv_fast, so bx_rows, one simdgroup per channel (its rows
# s * D + c, one per stream), MIX_SG channels per threadgroup sharing the gate inputs.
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
    name="hc_down_add", input_names=["h", "x", "inject", "weight", "eps", "w", "scales", "biases"],
    output_names=["h_out", "out", "down"], source=_DOWN_SOURCE.replace("ADD_RESIDUAL", _RESIDUAL), header=qmv.HEADER,
)
_down = mx.fast.metal_kernel(
    name="hc_down", input_names=["h", "weight", "eps", "w", "scales", "biases"],
    output_names=["out", "down"], source=_DOWN_SOURCE.replace("ADD_RESIDUAL", ""), header=qmv.HEADER,
)
_mix_inject = mx.fast.metal_kernel(
    name="hc_mix_inject", input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed", "inject"], source=_MIX_SOURCE.replace("WRITE_INJECT", _INJECT), header=qmv.HEADER,
)
_mix = mx.fast.metal_kernel(
    name="hc_mix", input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed"], source=_MIX_SOURCE.replace("WRITE_INJECT", ""), header=qmv.HEADER,
)
_mix_sg_inject = mx.fast.metal_kernel(
    name="hc_mix_sg_inject", input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed", "inject"], source=_MIX_SG_SOURCE.replace("WRITE_INJECT", _INJECT), header=qmv.HEADER,
)
_mix_sg = mx.fast.metal_kernel(
    name="hc_mix_sg", input_names=["down", "normed", "scale", "w", "scales", "biases"],
    output_names=["mixed"], source=_MIX_SG_SOURCE.replace("WRITE_INJECT", ""), header=qmv.HEADER,
)


def _quad(lowrank: int, bits: int) -> bool:
    """Whether MLX runs the up product (input lowrank) as qmv_quad (dispatch_qmv)."""
    return lowrank in (64, 128) and bits in (2, 4, 8)


def _block(bits: int) -> int:
    return (8 if bits == 5 else 32 // bits) * 2 * 32


def fits(h: mx.array, d: int, down, up, lowrank: int) -> bool:
    """down, up: ((w, scales, biases), group_size, bits) of the two products. The norm's
    layout as kernels/streams.py takes it, one threadgroup per stream width (up to
    1,024 threads); the down product's input a multiple of its qmv_fast block; the up
    product's input 64 (MLX's qmv_quad) in 4 or 8 bits; scales in h's dtype."""
    (wd, sd, bd), gs_d, bits_d = down
    (wu, su, bu), gs_u, bits_u = up
    streams = h.shape[-1] // d if d else 0
    return (
        h.dtype in (mx.bfloat16, mx.float16)
        and d % (N_READS * 32) == 0 and d // N_READS <= 1024 and h.shape[-1] == streams * d
        and bits_d in (4, 5, 8) and h.shape[-1] % _block(bits_d) == 0
        and bits_u in (4, 5, 8) and gs_u in (32, 64, 128) and lowrank % gs_u == 0
        and ((_quad(lowrank, bits_u) and (lowrank // 4) <= gs_u)
             or (not _quad(lowrank, bits_u) and lowrank % _block(bits_u) == 0 and d % MIX_SG == 0))
        and all(a.dtype == h.dtype for a in (sd, bd, su, bu))
        and wd.shape[-1] * 32 // bits_d == h.shape[-1] and wu.shape[0] == h.shape[-1] and wu.shape[-1] * 32 // bits_u == lowrank
        and wd.shape[0] in (lowrank, lowrank + streams)
    )


def read(h: mx.array, norm_weight: mx.array, eps: float, d: int, down, up, lowrank: int,
         x: mx.array | None = None, inject: mx.array | None = None):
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
        template=[("T", h.dtype), ("STREAMS", streams), ("D", d), ("N_READS", N_READS), ("NDOWN", ndown),
                  ("GS", gs_d), ("BITS", bits_d)],
        grid=(tgs * threads, R, 1), threadgroup=(threads, 1, 1),
    )
    if x is not None:
        h, normed, dn = _down_add(inputs=[h, x, inject, norm_weight, eps_arr, wd, sd, bd],
                                  output_shapes=[h.shape, h.shape, (R, ndown)], output_dtypes=[h.dtype] * 3, **kw)
    else:
        normed, dn = _down(inputs=[h, norm_weight, eps_arr, wd, sd, bd],
                           output_shapes=[h.shape, (R, ndown)], output_dtypes=[h.dtype] * 2, **kw)
    scale = mx.array([1 / streams], dtype=h.dtype)
    with_inject = ndown > lowrank
    template = [("T", h.dtype), ("STREAMS", streams), ("D", d), ("NDOWN", ndown), ("LOWRANK", lowrank),
                ("GS", gs_u), ("BITS", bits_u)]
    if _quad(lowrank, bits_u):  # a quad per channel, 8 per simdgroup
        kernel, grid, tg = (_mix_inject if with_inject else _mix), (d // 8 * 32, R, 1), (32, 1, 1)
    else:  # a simdgroup per channel, MIX_SG per threadgroup
        kernel, grid, tg = (_mix_sg_inject if with_inject else _mix_sg), (d * 32, R, 1), (MIX_SG * 32, 1, 1)
        template.append(("MIX_SG", MIX_SG))
    out = kernel(
        inputs=[dn, normed, scale, wu, su, bu], template=template, grid=grid, threadgroup=tg,
        output_shapes=[(*lead, d)] + ([(*lead, streams)] if with_inject else []),
        output_dtypes=[h.dtype] * (2 if with_inject else 1),
    )
    return h, normed, out[0], (out[1] if with_inject else None)
