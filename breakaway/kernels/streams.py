"""Hyper-connection streams: one kernel for the residual add and the grouped norm.

A model with hyper-connections keeps several streams of the hidden state side by
side, (..., streams * d). After a block runs, its output x (..., d) is added to
every stream, scaled by that stream's write weight (..., streams); the next read
then RMS-normalizes each stream on its own and scales the result. As separate
ops that is four launches per read (multiply, add, norm, scale) for a few
kilobytes of data at decode time. This kernel does the four in one pass and
returns both the new streams and their normalized form.

Every result is bit-identical to the separate ops: each step rounds to the
activation dtype where they do, and the norm reproduces MLX's rms_single_row
kernel (mlx/backend/metal/kernels/rms_norm.metal, MLX v0.32.5, MIT, Copyright
Apple Inc.): 4 reads per thread, a simd sum, a second simd sum over the
simdgroups' partial sums, precise rsqrt.
"""

import mlx.core as mx

N_READS = 4  # as RMS_N_READS in MLX

_SOURCE = """
    constexpr int SIMD_SIZE = 32;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];

    uint gid = threadgroup_position_in_grid.x;  // one (row, stream) per threadgroup
    uint lid = thread_position_in_threadgroup.x;
    uint simd_lane_id = thread_index_in_simdgroup;
    uint simd_group_id = simdgroup_index_in_threadgroup;
    uint row = gid / STREAMS;
    uint s = gid % STREAMS;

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
        out[base + i] = normed * weight[s * D + lid * N_READS + i];
    }
"""

# The residual add, as _add_to_streams rounds it: x * inject, then h + that.
_RESIDUAL = """
        T scaled = static_cast<T>(x[size_t(row) * D + lid * N_READS + i]) * inject[row * STREAMS + s];
        v = v + scaled;
        h_out[base + i] = v;"""

_with_residual = mx.fast.metal_kernel(
    name="streams_add_norm",
    input_names=["h", "x", "inject", "weight", "eps"],
    output_names=["h_out", "out"],
    source=_SOURCE.replace("ADD_RESIDUAL", _RESIDUAL),
)
_norm_only = mx.fast.metal_kernel(
    name="streams_norm",
    input_names=["h", "weight", "eps"],
    output_names=["out"],
    source=_SOURCE.replace("ADD_RESIDUAL", ""),
)


def fits(h: mx.array, d: int) -> bool:
    """Whether the kernel handles streams of width d: one threadgroup of whole
    simdgroups reads a whole stream, N_READS values per thread (MLX uses
    rms_single_row, the same layout, up to 4,096)."""
    return d % (N_READS * 32) == 0 and d <= 4096 and h.shape[-1] % d == 0


def add_and_norm_streams(
    h: mx.array, weight: mx.array, eps: float, d: int, x: mx.array | None = None, inject: mx.array | None = None
):
    """h (..., streams * d). With x (..., d) and inject (..., streams): first
    h = h + x * inject per stream, as _add_to_streams. Then each stream is RMS
    normalized and scaled by weight (streams * d,). Returns (h, normed); h is the
    input itself when there is nothing to add."""
    streams = h.shape[-1] // d
    rows = h.size // h.shape[-1]
    threads = d // N_READS
    threadgroup = threads  # whole simdgroups (fits), as MLX sizes it
    residual = x is not None
    eps_arr = mx.array([eps], dtype=mx.float32)
    kw = dict(
        template=[("T", h.dtype), ("STREAMS", streams), ("D", d), ("N_READS", N_READS)],
        grid=(rows * streams * threadgroup, 1, 1),
        threadgroup=(threadgroup, 1, 1),
    )
    if residual:
        h_new, normed = _with_residual(
            inputs=[h, x, inject, weight, eps_arr], output_shapes=[h.shape, h.shape], output_dtypes=[h.dtype, h.dtype], **kw
        )
        return h_new, normed
    (normed,) = _norm_only(inputs=[h, weight, eps_arr], output_shapes=[h.shape], output_dtypes=[h.dtype], **kw)
    return h, normed


# The read's mix: mean over streams of sigmoid(gate) * normed stream, as the
# separate ops round it: MLX's Sigmoid on the activation dtype
# (mlx/backend/metal/kernels/unary_ops.h), a multiply, then the sum as MLX's
# col_reduce_small does it for a short strided axis (one stream per thread, then
# ((s0 + s1) + s2) + s3 in the activation dtype), then the mean's scale.
_MIX_SOURCE = """
    uint row = thread_position_in_grid.y;
    uint c = thread_position_in_grid.x;
    size_t base = size_t(row) * STREAMS * D + c;
    T total = T(0);
    for (int s = 0; s < STREAMS; s++) {
        T g = gate[base + s * D];
        T y = 1 / (1 + metal::precise::exp(metal::abs(g)));
        T w = (g < 0) ? y : 1 - y;
        T part = w * normed[base + s * D];
        total = (s == 0) ? T(0) + part : part + total;
    }
    out[size_t(row) * D + c] = total * scale[0];
"""

_mix = mx.fast.metal_kernel(
    name="streams_mix",
    input_names=["gate", "normed", "scale"],
    output_names=["out"],
    source=_MIX_SOURCE,
)


def mix_streams(gate: mx.array, normed: mx.array, d: int) -> mx.array:
    """(sigmoid(gate) * normed) over (..., streams, d), averaged over streams:
    gate, normed (..., streams * d). Returns (..., d)."""
    streams = gate.shape[-1] // d
    rows = gate.size // gate.shape[-1]
    scale = mx.array([1 / streams], dtype=gate.dtype)
    (out,) = _mix(
        inputs=[gate, normed, scale],
        template=[("T", gate.dtype), ("STREAMS", streams), ("D", d)],
        grid=(d, rows, 1),
        threadgroup=(min(d, 256), 1, 1),
        output_shapes=[(*gate.shape[:-1], d)],
        output_dtypes=[gate.dtype],
    )
    return out
