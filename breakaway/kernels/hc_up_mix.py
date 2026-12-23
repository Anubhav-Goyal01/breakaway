"""The hyper-connection read's up-projection with sigmoid(gate) * normed and the mean over streams, in one
tensor-unit (M5) kernel for prompts: the gate, streams * d wide, stays in registers. Bit-identical to MLX's
quantized_matmul then streams.mix_streams. Ported from qmm_t_nax_staged_impl and QuantizedBlockLoaderStaged
(mlx/backend/metal/kernels/quantized_nax.h, MLX v0.32.5, MIT, Copyright Apple Inc.).
"""

from functools import cache

import mlx.core as mx

from breakaway.kernels import indexed_attention, qmv
from breakaway.kernels.moe_sorted import nax_header

STREAMS = 4
_MIN_ROWS = 65  # with fewer rows MLX splits K, which adds in another order

_HEADER = """
using namespace metal;
using namespace mlx::steel;

namespace bx_hc {

STEEL_CONST int kB = 64;  // rows, weight rows and K values of a tile

// Thread lid dequantizes 32 values, from column (lid % 2) * 32 of tile row lid / 2: in fp32, rounded once to T.
// fetch() reads a K step's words, store() writes them, so the read of the next step overlaps this step's products.
template <typename T, int GS, int BITS>
struct Loader {
  STEEL_CONST int kBKP = kB + 16 / sizeof(T);

  const device uint32_t* src;
  const device T* scales;
  const device T* biases;
  const short row;
  const short col;
  uint32_t raw[BITS];
  float s;
  float b;

  METAL_FUNC Loader(
      const device uint32_t* w, const device T* scales_, const device T* biases_, const int w_row, const int K,
      const uint lid) thread : row(short(lid / 2)), col(short((lid % 2) * 32)) {
    src = w + size_t(w_row) * (K * BITS / 32) + col * BITS / 32;
    scales = scales_ + size_t(w_row) * (K / GS);
    biases = biases_ + size_t(w_row) * (K / GS);
  }

  METAL_FUNC void fetch(const int k) thread {
    const device uint32_t* p = src + k * BITS / 32;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BITS; i++) {
      raw[i] = p[i];
    }
    const int g = (k + col) / GS;
    s = float(scales[g]);
    b = float(biases[g]);
  }

  METAL_FUNC void store(threadgroup T* Ws) const thread {
    threadgroup T* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 32; i += 8) {
      vec<T, 8> v;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 8; j++) {
        v[j] = static_cast<T>(s * float(bx_unpack<BITS>(raw, i + j)) + b);
      }
      *(threadgroup vec<T, 8>*)(dst + i) = v;
    }
  }
};

} // namespace bx_hc
"""

# A threadgroup computes 64 rows x 16 hidden columns. Its weight tile holds those columns' rows of each stream,
# 16 at a time, so a simdgroup's fragment s is stream s of the same 16 rows x 16 columns of the output.
_SOURCE = """
    using namespace bx_hc;
    using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
    constexpr int BKP = Loader<T, GS, BITS>::kBKP;
    threadgroup T Ws[2 * kB * BKP];

    const int M = params[0];
    const int K = params[1];
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint lid = sgid * 32 + thread_index_in_simdgroup;
    const int out_col = int(threadgroup_position_in_grid.x) * 16;
    const int tile_row = int(threadgroup_position_in_grid.y) * kB;
    const int tile_rows = min(kB, M - tile_row);
    const int sm = 16 * int(sgid);
    const int rows = min(16, tile_rows - sm);

    const int r = int(lid / 2);
    Loader<T, GS, BITS> loader(w, scales, biases, (r / 16) * D + out_col + r % 16, K, lid);

    const short2 sc = BaseNAXFrag::get_coord();
    const device T* xr[2];
    for (short h = 0; h < 2; h++) {
        xr[h] = x + size_t(tile_row + min(sm + int(sc.y) + h * 8, tile_rows - 1)) * K + sc.x;
    }

    vec<float, 8> gate[4] = {vec<float, 8>(0), vec<float, 8>(0), vec<float, 8>(0), vec<float, 8>(0)};
    frag_t a_cur[4];
    frag_t a_next[4];
    loader.fetch(0);
    loader.store(Ws);
    if (rows > 0) {
        STEEL_PRAGMA_UNROLL
        for (short s = 0; s < 4; s++) {
            a_cur[s] = frag_t(*(const device vec<T, 4>*)(xr[0] + s * 16), *(const device vec<T, 4>*)(xr[1] + s * 16));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0, it = 0; k < K; k += kB, it++) {
        const bool more = k + kB < K;
        if (more) {
            loader.fetch(k + kB);
        }
        if (rows > 0) {
            const int kn = more ? k + kB : k;
            STEEL_PRAGMA_UNROLL
            for (short s = 0; s < 4; s++) {
                a_next[s] = frag_t(
                    *(const device vec<T, 4>*)(xr[0] + kn + s * 16), *(const device vec<T, 4>*)(xr[1] + kn + s * 16));
            }
            const threadgroup T* ws = Ws + (it & 1) * kB * BKP + sc.y * BKP + sc.x;
            STEEL_PRAGMA_UNROLL
            for (short s = 0; s < 4; s++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; j += 2) {
                    const threadgroup T* p0 = ws + j * 16 * BKP + s * 16;
                    const threadgroup T* p1 = p0 + 16 * BKP;
                    const frag_t b0 = frag_t(
                        *(const threadgroup vec<T, 4>*)(p0), *(const threadgroup vec<T, 4>*)(p0 + 8 * BKP));
                    const frag_t b1 = frag_t(
                        *(const threadgroup vec<T, 4>*)(p1), *(const threadgroup vec<T, 4>*)(p1 + 8 * BKP));
                    BaseNAXFrag::mma(
                        gate[j], gate[j + 1], a_cur[s], metal::bool_constant<false>{}, b0, b1,
                        metal::bool_constant<true>{});
                }
            }
            STEEL_PRAGMA_UNROLL
            for (short s = 0; s < 4; s++) {
                a_cur[s] = a_next[s];
            }
        }
        if (more) {
            loader.store(Ws + ((it + 1) & 1) * kB * BKP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short h = 0; h < 2; h++) {
        const int fr = int(sc.y) + h * 8;
        if (fr >= rows) {
            break;
        }
        const size_t row = size_t(tile_row + sm + fr);
        const int c = out_col + sc.x;
        vec<T, 4> mixed;
        for (short e = 0; e < 4; e++) {
            T total = T(0);
            for (int s = 0; s < 4; s++) {
                // The product rounds to T here, as quantized_matmul stores it; the rest is streams' mix.
                T g = static_cast<T>(gate[s][h * 4 + e]);
                T y = 1 / (1 + metal::precise::exp(metal::abs(g)));
                T sg = (g < 0) ? y : 1 - y;
                T part = sg * normed[(row * 4 + s) * D + c + e];
                total = (s == 0) ? T(0) + part : part + total;
            }
            mixed[e] = total * scale[0];
        }
        *(device vec<T, 4>*)(out + row * D + c) = mixed;
    }
"""


@cache
def _kernel():
    """Built on first use; None without MLX's NAX headers."""
    nax = nax_header()
    if nax is None:
        return None
    return mx.fast.metal_kernel(
        name="hc_up_mix",
        input_names=["x", "w", "scales", "biases", "normed", "scale", "params"],
        output_names=["out"],
        header=nax + qmv.UNPACK + _HEADER,
        source=_SOURCE,
    )


def fits(x: mx.array, normed: mx.array, up, d: int) -> bool:
    """Whether MLX would compute up(x) with the kernel this one reproduces, and its tiles fit d."""
    K = x.shape[-1]
    return (
        indexed_attention.is_available("tensor_ops")
        and x.dtype in (mx.bfloat16, mx.float16)
        and x.shape[-2] >= _MIN_ROWS
        and x.size == x.shape[-2] * K
        and normed.shape[-1] == up.weight.shape[0] == STREAMS * d
        and STREAMS * d >= 8192
        and d % 16 == 0
        and K % 64 == 0
        and up.bits in (4, 5, 6, 8)
        and up.group_size in (32, 64, 128)
        and K % up.group_size == 0
        and getattr(up, "biases", None) is not None
        and up.scales.dtype == up.biases.dtype == normed.dtype == x.dtype
        and _kernel() is not None
    )


def up_mix(x: mx.array, normed: mx.array, up, d: int) -> mx.array:
    """streams.mix_streams(up(x), normed, d): x (..., rows, K), normed (..., rows, STREAMS * d)."""
    rows, K = x.shape[-2:]
    return _kernel()(
        inputs=[
            x,
            up.weight,
            up.scales,
            up.biases,
            normed,
            mx.array([1 / STREAMS], dtype=x.dtype),
            mx.array([rows, K], dtype=mx.int32),
        ],
        template=[("T", x.dtype), ("GS", up.group_size), ("BITS", up.bits), ("D", d)],
        grid=(128 * (d // 16), -(-rows // 64), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*normed.shape[:-1], d)],
        output_dtypes=[x.dtype],
    )[0]
