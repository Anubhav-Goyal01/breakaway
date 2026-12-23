# SPDX-License-Identifier: Apache-2.0
"""A prompt chunk times 8-bit weight matrices, the inputs in INT8 so the tensor units (M5) add up integers.
The matrices that read the same x share its codes. Ported from oMLX 0.8.8 (https://github.com/jundot/omlx,
Apache-2.0, omlx/patches/m5_gather_qmm_a8.py), with a layer's own projections in place of the experts'. The codes,
scales and sums follow oMLX's custom_kernels/quant_matmul/fast.py.
"""

from functools import cache

import mlx.core as mx

from breakaway.kernels import indexed_attention, moe_sorted

ROWS_FROM = 128  # tokens a call needs: prompt chunks only
_BITS, _GROUP = 8, 64
_MAX_GROUPS = 80  # a tile's scales and biases in threadgroup memory: 20 KiB

# One simdgroup per token row; each group of 64 values has its own scale.
_CODES_SOURCE = """
    const int row = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    const device T* in = x + size_t(row) * (G * 64);
    for (int g = 0; g < G; g++) {
        const float2 v = float2(float(in[g * 64 + 2 * lane]), float(in[g * 64 + 2 * lane + 1]));
        const float most = simd_max(metal::max(metal::abs(v.x), metal::abs(v.y)));
        const float scale = most > 0.0f ? most / 127.0f : 1.0f;
        const int2 q = int2(metal::clamp(metal::rint(v / scale), float2(-127.0f), float2(127.0f)));
        *(device char2*)(qa + (size_t(row) * G + g) * 64 + 2 * lane) = char2(q);
        const int sum = simd_sum(q.x + q.y);
        if (lane == 0) {
            sa[size_t(row) * G + g] = scale;
            ra[size_t(row) * G + g] = short(sum);
        }
    }
"""

_HEADER = """
using namespace metal;
using namespace mlx::steel;
"""

# A threadgroup is a tile of 64 token rows x 64 output columns, 2 x 2 simdgroups of 32 x 32.
# The weight codes q are unsigned and the operand is signed, so it gets c = q - 128 (the top bit flipped). Per group:
#   sum(x * w) = Sa * sum(Qa * (Sw * q + Bw)) = Sa * (Sw * (sum(Qa * c) + 128 * Ra) + Bw * Ra),  Ra = sum(Qa)
# The integer part is at most 64 * 127 * 255 < 2^24, so its float is exact.
_SOURCE = """
    threadgroup T s_tile[G * 64];
    threadgroup T b_tile[G * 64];
    const int M = params[0];
    const int n = params[1];
    const int y_row = int(threadgroup_position_in_grid.y) * 64;
    const int y_col = int(threadgroup_position_in_grid.x) * 64;
    const int tile_rows = metal::min(64, M - y_row);

    for (int i = int(thread_index_in_threadgroup); i < G * 64; i += 128) {
        const int r = i / G;
        const int g = i % G;
        if (y_col + r < n) {
            const size_t at = size_t(y_col + r) * G + g;
            s_tile[g * 64 + r] = scales[at];
            b_tile[g * 64 + r] = biases[at];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m0 = int(simdgroup_index_in_threadgroup / 2) * 32;
    const int n0 = int(simdgroup_index_in_threadgroup % 2) * 32;
    if (m0 >= tile_rows || y_col + n0 >= n) {
        return;
    }
    const short2 sc = BaseNAXFrag::get_coord();
    const int cx = sc.x / 4;

    // Token rows sc.y and sc.y + 8 of each 16-row half, weight rows sc.y + 8 q.
    size_t a_row[2][2];
    for (int i = 0; i < 2; i++) {
        for (int h = 0; h < 2; h++) {
            a_row[i][h] = size_t(y_row + metal::min(m0 + i * 16 + h * 8 + sc.y, tile_rows - 1)) * G;
        }
    }
    const device uchar* w_at[4];
    for (int q = 0; q < 4; q++) {
        w_at[q] = (const device uchar*)w + size_t(y_col + n0 + q * 8 + sc.y) * (G * 64) + cx * 16;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    // Element e of a lane: row sc.y + 8 ((e >> 2) & 1), column sc.x + 16 (e >> 3) + (e & 3).
    float out[2][16];
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < 16; e++) {
        out[0][e] = 0.0f;
        out[1][e] = 0.0f;
    }
    for (int g = 0; g < G; g++) {
        // This lane's 16 values of the group, from value 16 * cx, for each of its rows.
        uint4 wv[4];
        uint4 av[2][2];
        STEEL_PRAGMA_UNROLL
        for (int q = 0; q < 4; q++) {
            wv[q] = *(const device uint4*)(w_at[q] + g * 64) ^ 0x80808080u;
        }
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < 2; i++) {
            STEEL_PRAGMA_UNROLL
            for (int h = 0; h < 2; h++) {
                av[i][h] = *(const device uint4*)(qa + (a_row[i][h] + g) * 64 + cx * 16);
            }
        }
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < 16; e++) {
            acc0[e] = 0;
            acc1[e] = 0;
        }
        STEEL_PRAGMA_UNROLL
        for (int t = 0; t < 4; t++) {
            STEEL_PRAGMA_UNROLL
            for (int q = 0; q < 4; q++) {
                const char4 v = as_type<char4>(wv[q][t]);
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; j++) {
                    ct_b[q * 4 + j] = v[j];
                }
            }
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < 2; i++) {
                STEEL_PRAGMA_UNROLL
                for (int h = 0; h < 2; h++) {
                    const char4 v = as_type<char4>(av[i][h][t]);
                    STEEL_PRAGMA_UNROLL
                    for (int j = 0; j < 4; j++) {
                        ct_a[h * 4 + j] = v[j];
                    }
                }
                if (i == 0) {
                    op.run(ct_a, ct_b, acc0);
                } else {
                    op.run(ct_a, ct_b, acc1);
                }
            }
        }
        float s_a[2][2];
        int r_a[2][2];
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < 2; i++) {
            STEEL_PRAGMA_UNROLL
            for (int h = 0; h < 2; h++) {
                s_a[i][h] = sa[a_row[i][h] + g];
                r_a[i][h] = int(ra[a_row[i][h] + g]);
            }
        }
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < 16; e++) {
            const int at = g * 64 + n0 + (e >> 3) * 16 + sc.x + (e & 3);
            const int h = (e >> 2) & 1;
            const float s = float(s_tile[at]);
            const float b = float(b_tile[at]);
            const int c0 = acc0[e];
            const int c1 = acc1[e];
            out[0][e] += s_a[0][h] * metal::fma(s, float(c0 + 128 * r_a[0][h]), b * float(r_a[0][h]));
            out[1][e] += s_a[1][h] * metal::fma(s, float(c1 + 128 * r_a[1][h]), b * float(r_a[1][h]));
        }
    }

    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; i++) {
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < 16; e += 4) {
            const int r = m0 + i * 16 + ((e >> 2) & 1) * 8 + sc.y;
            if (r < tile_rows) {
                vec<T, 4> v;
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; j++) {
                    v[j] = static_cast<T>(out[i][e + j]);
                }
                *(device vec<T, 4>*)(y + size_t(y_row + r) * n + y_col + n0 + (e >> 3) * 16 + sc.x) = v;
            }
        }
    }
"""


@cache
def _kernels():
    """The activation and matmul kernels, built on first use."""
    quantize = mx.fast.metal_kernel(
        name="bx_dense_a8_codes",
        input_names=["x"],
        output_names=["qa", "sa", "ra"],
        source=_CODES_SOURCE,
    )
    mm = mx.fast.metal_kernel(
        name="bx_dense_a8",
        input_names=["qa", "sa", "ra", "w", "scales", "biases", "params"],
        output_names=["y"],
        header=moe_sorted._nax_header() + _HEADER,
        source=_SOURCE,
    )
    return quantize, mm


def fits(x: mx.array, layers: list) -> bool:
    """Whether products computes x times every one of layers: one prompt's chunk, in the format above."""
    K = x.shape[-1]
    return (
        indexed_attention.is_available("tensor_ops")
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[1] >= ROWS_FROM
        and x.dtype == mx.bfloat16
        and K % _GROUP == 0
        and K <= _GROUP * _MAX_GROUPS
        and all(
            (p.bits, p.group_size) == (_BITS, _GROUP)
            and p.scales.dtype == p.biases.dtype == x.dtype
            and p.weight.shape[1] * 32 // _BITS == K
            and p.weight.shape[0] % 32 == 0
            for p in layers
        )
        and moe_sorted._kernels() is not None
    )


def quantized(x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """x (1, T, K) as INT8 codes (T, K), and the scales and code sums (T, K / 64) of its groups."""
    T, G = x.shape[1], x.shape[2] // _GROUP
    return _kernels()[0](
        inputs=[x],
        template=[("T", x.dtype), ("G", G)],
        grid=(32, T, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(T, G * _GROUP), (T, G), (T, G)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )


def products(x: mx.array, layers: list) -> list[mx.array]:
    """x (1, T, K) times each layer's weights, (1, T, n) each: near quantized_matmul's, not equal to them."""
    T, K = x.shape[1:]
    codes = quantized(x)
    out = []
    for p in layers:
        n = p.weight.shape[0]
        out += _kernels()[1](
            inputs=[*codes, p.weight, p.scales, p.biases, mx.array([T, n], dtype=mx.int32)],
            template=[("T", x.dtype), ("G", K // _GROUP)],
            grid=(128 * -(-n // 64), -(-T // 64), 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, T, n)],
            output_dtypes=[x.dtype],
        )
    return out
