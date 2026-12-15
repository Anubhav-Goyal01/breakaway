"""The indexer's block scores in one launch, computed only for blocks that exist.

The ops it replaces score every block of the compiled step's band (up to 2,048 at a
time) and mask the ones past the query afterwards: a float32 copy of the bfloat16
block keys, a batched matmul, a relu, a sum over heads, a divide and a where, six
launches and up to 8 MB written and read again per attention layer. Here one
simdgroup scores one block: each lane holds 4 of the 128 key values, a simd_sum per
head gives q_h . key, the relus are summed over heads, then the scale. Blocks at or
past the row's n_complete get -inf without being read. Block keys are read in place
from the cache (row j * r + r - 1), so nothing is copied.

Not bit-identical to the matmul path (another summation order); the picks match
except near ties. The same idea as oMLX's decode scoring over existing blocks
(mlx_vlm qwen4_exp qsa_fast.py, Apache-2.0).
"""

import mlx.core as mx

_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row = int(threadgroup_position_in_grid.y);
    int j = int(threadgroup_position_in_grid.x) * SGS + int(sg);
    if (j >= NB) {
        return;
    }
    int nc = n_complete[row];
    float acc = 0.0f;
    if (j < nc) {
        const device T* key = keys + size_t(j * R + R - 1) * D;
        float k[D / 32];
        for (int i = 0; i < D / 32; i++) {
            k[i] = float(key[lane * (D / 32) + i]);
        }
        const device float* qr = q + size_t(row) * D;
        for (int h = 0; h < H; h++) {
            const device float* qh = qr + size_t(h) * S * D + lane * (D / 32);
            float p = 0.0f;
            for (int i = 0; i < D / 32; i++) {
                p += qh[i] * k[i];
            }
            acc += max(simd_sum(p), 0.0f);
        }
    }
    if (lane == 0) {
        scores[size_t(row) * NB + j] = j < nc ? acc / sqrt_d[0] : -INFINITY;
    }
"""

_kernel = mx.fast.metal_kernel(
    name="indexer_block_scores",
    input_names=["q", "keys", "n_complete", "sqrt_d"],
    output_names=["scores"],
    source=_SOURCE,
)

_SGS = 8  # simdgroups (blocks) per threadgroup


def fits(q: mx.array, keys: mx.array, nb: int, r: int) -> bool:
    """One sequence, float32 q (1, H, S, D) with D a multiple of 32, block keys in the
    cache (1, max_len, D) holding nb blocks of r rows."""
    return (
        q.ndim == 4 and q.shape[0] == 1 and q.dtype == mx.float32 and q.shape[-1] % 32 == 0
        and keys.ndim == 3 and keys.shape[0] == 1 and keys.shape[-1] == q.shape[-1]
        and keys.dtype in (mx.bfloat16, mx.float16, mx.float32) and nb * r <= keys.shape[1] and nb > 0
    )


def scores(q: mx.array, keys: mx.array, n_complete: mx.array, nb: int, r: int, scale_div: float) -> mx.array:
    """(1, S, nb) float32: for row s and block j < n_complete[s], the sum over heads of
    relu(q[h, s] . keys[j * r + r - 1]) / scale_div; -inf for the other blocks."""
    _, H, S, D = q.shape
    return _kernel(
        inputs=[q, keys, n_complete.astype(mx.int32), mx.array([scale_div], mx.float32)],
        template=[("T", keys.dtype), ("H", H), ("S", S), ("D", D), ("R", r), ("NB", nb), ("SGS", _SGS)],
        grid=(32 * _SGS * -(-nb // _SGS), S, 1),
        threadgroup=(32 * _SGS, 1, 1),
        output_shapes=[(1, S, nb)],
        output_dtypes=[mx.float32],
    )[0]
