"""One-row quantized products with a narrower output tile than MLX's qmv_fast.

MLX's one-row kernel (qmv_fast) gives each simdgroup 4 output rows and each
threadgroup 2 simdgroups: a 2048-row matrix runs 256 threadgroups, too few to keep
the memory system busy on a 9 MB matrix (measured ~230 GB/s against ~306 on the
540 MB lm_head). Here a simdgroup takes NR rows (1 or 2), so the same matrix runs
2-4x as many threadgroups. Each row's arithmetic is qmv_fast_impl's (kernels/qmv.py
bx_rows: the same lane split, load_vector, qdot and simd_sum), and rows never share
partial sums, so the output is bit-identical to mx.quantized_matmul on one row.

The idea and the tile widths follow oMLX's one_row_qmv (omlx/patches/row_exact_qmv.py,
Apache-2.0), which uses 2 rows per simdgroup for the DeltaNet in-projection and 1 for
its out-projection.
"""

import mlx.core as mx

from . import qmv

_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int first = int(threadgroup_position_in_grid.z) * (2 * NR) + int(sg) * NR;
    int rows[NR];
    for (int r = 0; r < NR; r++) {
        rows[r] = first + r;
    }
    float v[NR];
    bx_rows<T, GS, BITS, NR>((const device uint8_t*)w, scales, biases, x, K, rows, lane, v);
    if (lane == 0) {
        for (int r = 0; r < NR; r++) {
            out[rows[r]] = T(v[r]);
        }
    }
"""

_kernel = mx.fast.metal_kernel(
    name="qmv_narrow",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    source=_SOURCE,
    header=qmv.HEADER,
)

_BITS = (4, 5, 8)


def _block(bits: int) -> int:
    pack = 8 if bits == 5 else 32 // bits
    return pack * 2 * 32


def fits(x: mx.array, w: mx.array, scales: mx.array, biases, bits: int, group_size: int, nr: int) -> bool:
    """One row, a layout MLX runs as qmv_fast (K a multiple of its block, N of 8), the
    widths bx_rows takes, scales and biases in x's dtype, N a multiple of 2 * nr."""
    if biases is None or x.size != x.shape[-1] or bits not in _BITS:
        return False
    N, K = w.shape[0], x.shape[-1]
    return (
        x.dtype in (mx.bfloat16, mx.float16) and scales.dtype == x.dtype and biases.dtype == x.dtype
        and w.dtype == mx.uint32 and w.ndim == 2 and w.shape[1] * 32 == K * bits
        and K % _block(bits) == 0 and N % 8 == 0 and N % (2 * nr) == 0
    )


def matmul(x: mx.array, w: mx.array, scales: mx.array, biases: mx.array, bits: int, group_size: int, nr: int) -> mx.array:
    """mx.quantized_matmul(x, w, scales, biases, transpose=True) for one row x (..., K)."""
    N, K = w.shape[0], x.shape[-1]
    return _kernel(
        inputs=[x, w, scales, biases],
        template=[("T", x.dtype), ("GS", group_size), ("BITS", bits), ("NR", nr), ("K", K)],
        grid=(32, 2, N // (2 * nr)),
        threadgroup=(32, 2, 1),
        output_shapes=[(*x.shape[:-1], N)],
        output_dtypes=[x.dtype],
    )[0]
