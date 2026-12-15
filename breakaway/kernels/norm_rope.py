"""Per-head RMS norm, then rotary embedding, in one launch.

Attention runs, for q and for k (and the indexer for its q and its block keys):
rms_norm, then fast.rope, which with partial rotary dims first copies the input to
the output (mlx/backend/metal/rope.cpp: dims < D) and then rotates the first dims:
three launches per tensor. Here one threadgroup per (row, head) does all three and
writes the result already transposed to (B, heads, S, D).

Bit-identical to rms_norm + rope (MLX v0.32.5, MIT, Copyright Apple Inc.):
- the norm is rms_single_row (rms_norm.metal): RMS_N_READS = 4 values per thread,
  32 * ceil(D / 128) threads, a simd_sum, the per-simdgroup sums summed by simd_sum,
  precise rsqrt, then w * T(x * inv_mean) in T;
- the rotation is rope_single / rope_impl (rope.metal), non-traditional, forward:
  inv_freq = exp2(-(i / (dims / 2)) * log2(base)), theta = scale * position * inv_freq,
  fast::cos / fast::sin, x1 c - x2 s and x1 s + x2 c in float, rounded to T; the
  values past dims are the normed values unchanged (rope's copy).
The same fusion as oMLX's attention prep (mlx_vlm qwen4_exp attn_fused.py prep_qk,
Apache-2.0).
"""


import mlx.core as mx
import numpy as np

_SOURCE = """
    constexpr int SIMD_SIZE = 32;
    constexpr int N_READS = 4;
    constexpr int HALF = ROT / 2;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];
    threadgroup T normed[D];

    uint head = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint lid = thread_position_in_threadgroup.x;
    uint simd_lane_id = thread_index_in_simdgroup;
    uint simd_group_id = simdgroup_index_in_threadgroup;
    // x is read in place (a column slice of a wider product is fine): last axis unit stride.
    const device T* xr = x + size_t(row) * size_t(x_strides[x_ndim - 2]) + size_t(head) * HEAD_STRIDE + OFFSET;

    float acc = 0;
    float thread_x[N_READS];
    if (lid * N_READS + N_READS <= D) {
        for (int i = 0; i < N_READS; i++) {
            thread_x[i] = xr[lid * N_READS + i];
            acc += thread_x[i] * thread_x[i];
        }
    } else {
        for (int i = 0; i < N_READS; i++) {
            thread_x[i] = (lid * N_READS + i < D) ? (float)xr[lid * N_READS + i] : 0;
            acc += thread_x[i] * thread_x[i];
        }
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
        int c = lid * N_READS + i;
        if (c < D) {
            normed[c] = w[c] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint S = threadgroups_per_grid.y;  // rows: a runtime value, so each call length reuses one kernel (MLX hashes template args into the source)
    device T* o = out + (size_t(head) * S + row) * D;
    float L = scale[0] * static_cast<float>(offset[0] + int(row));
    for (int c = lid; c < D; c += TPB) {
        if (c < HALF) {
            float d = static_cast<float>(c) / static_cast<float>(HALF);
            float inv_freq = metal::exp2(-d * base[0]);
            float theta = L * inv_freq;
            float costheta = metal::fast::cos(theta);
            float sintheta = metal::fast::sin(theta);
            float x1 = static_cast<float>(normed[c]);
            float x2 = static_cast<float>(normed[c + HALF]);
            o[c] = static_cast<T>(x1 * costheta - x2 * sintheta);
            o[c + HALF] = static_cast<T>(x1 * sintheta + x2 * costheta);
        } else if (c >= ROT) {
            o[c] = normed[c];
        }
    }
"""

_kernel = mx.fast.metal_kernel(
    name="norm_rope",
    input_names=["x", "w", "eps", "offset", "base", "scale"],
    output_names=["out"],
    source=_SOURCE,
    ensure_row_contiguous=False,
)


def fits(x: mx.array, D: int, rot: int) -> bool:
    return x.dtype in (mx.bfloat16, mx.float16, mx.float32) and rot % 2 == 0 and 0 < rot <= D and D <= 4096


def norm_rope(x: mx.array, w: mx.array, eps: float, offset: mx.array, rot: int, base: float,
              heads: int, D: int, head_stride: int, first: int = 0) -> mx.array:
    """rope(rms_norm(h, w, eps).transpose(0, 2, 1, 3), rot, base, offset) for the heads
    h of x (B=1, S, C), unit stride along its last axis (a column slice of a wider
    product is read in place): head j of row s is x[0, s, first + j * head_stride : ... + D].
    offset: int32 (1,), the position of row 0. Returns (1, heads, S, D)."""
    S = x.shape[-2]
    tpb = 32 * -(-D // 128)
    log2_base = np.log2(np.float32(base)).astype(np.float32)
    return _kernel(
        inputs=[x, w, mx.array([eps], mx.float32), offset.astype(mx.int32).reshape(-1)[:1],
                mx.array([float(log2_base)], mx.float32), mx.array([1.0], mx.float32)],
        template=[("T", x.dtype), ("D", D), ("ROT", rot), ("TPB", tpb),
                  ("HEAD_STRIDE", head_stride), ("OFFSET", first)],
        grid=(tpb * heads, S, 1),
        threadgroup=(tpb, 1, 1),
        output_shapes=[(1, heads, S, D)],
        output_dtypes=[x.dtype],
    )[0]
