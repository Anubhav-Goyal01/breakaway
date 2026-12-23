# SPDX-License-Identifier: Apache-2.0
"""moe_sorted.gate_up with the activations quantized to INT8, so the tensor units (M5) add up integers.
Ported from oMLX 0.8.8 (https://github.com/jundot/omlx, Apache-2.0, omlx/patches/m5_gather_qmm_a8.py),
trimmed to affine weights in groups of 64 with separate gate and up operands; the tiles and the
epilogue are moe_sorted's. The codes, scales and sums follow oMLX's custom_kernels/quant_matmul/fast.py.
"""

from functools import cache

import mlx.core as mx

from breakaway.kernels import moe_sorted, qmv

ROWS_FROM = 128  # tokens a call needs: prompt chunks only
_BITS = (2, 3, 4)
_GROUP = 64
_MAX_GROUPS = 80  # a tile's scales and biases in threadgroup memory: 20 KiB

# One simdgroup per token row. The codes are stored in the order the product reads them: at 4 bits it
# takes every other nibble of a word at a time, so slot s of a group holds value
# (s & 56) + 2 * (s & 3) + ((s >> 2) & 1); at 2 and 3 bits, value s.
_CODES_SOURCE = """
    const int row = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    const device T* in = x + size_t(row) * (G * 64);
    float most = 0.0f;
    if (!PER_GROUP) {
        for (int k = lane; k < G * 64; k += 32) {
            most = metal::max(most, metal::abs(float(in[k])));
        }
        most = simd_max(most);
    }
    for (int g = 0; g < G; g++) {
        float2 v;
        for (int h = 0; h < 2; h++) {
            const int s = 2 * lane + h;
            v[h] = float(in[g * 64 + (BITS == 4 ? (s & 56) + 2 * (s & 3) + ((s >> 2) & 1) : s)]);
        }
        if (PER_GROUP) {
            most = simd_max(metal::max(metal::abs(v.x), metal::abs(v.y)));
        }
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

# Per group g of 64: acc = sum of Qa * Qw in INT32, and each product gains Sa * (Sw * acc + Bw * Ra).
# As in moe_sorted, a threadgroup is 2 x 2 simdgroups of 32 rows x 16 output columns, whose weight
# tile holds 16 gate rows and then the 16 up rows of the same columns.
_MM_SOURCE = """
    threadgroup T s_tile[G * 64];
    threadgroup T b_tile[G * 64];
    uint4 tile;
    int y_col;
    if (!bx_moe::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, params[0], tile, y_col)) {
        return;
    }
    const int n = params[0] / 2;
    const int row_start = int(tile.x);
    const int tile_rows = int(tile.z);
    const size_t w_tile = size_t(tile.y) * n + y_col / 2;

    // The scales and biases of the tile's 32 gate rows, then its 32 up rows, by group.
    for (int i = int(thread_index_in_threadgroup); i < G * 64; i += 128) {
        const int r = i / G;
        const int g = i % G;
        const size_t at = (w_tile + (r & 31)) * G + g;
        s_tile[g * 64 + r] = r < 32 ? scales[at] : su[at];
        b_tile[g * 64 + r] = r < 32 ? biases[at] : bu[at];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m0 = int(simdgroup_index_in_threadgroup / 2) * 32;
    const int n0 = int(simdgroup_index_in_threadgroup % 2) * 16;
    if (m0 >= tile_rows) {
        return;
    }
    const bool both = tile_rows - m0 > 16;  // whether the simdgroup's second 16 rows are used
    const short2 sc = BaseNAXFrag::get_coord();
    const int cx = sc.x / 4;

    size_t a_row[2][2];
    for (int i = 0; i < 2; i++) {
        for (int h = 0; h < 2; h++) {
            a_row[i][h] = size_t(rmap[row_start + min(m0 + i * 16 + h * 8 + sc.y, tile_rows - 1)]) * G;
        }
    }
    constexpr int kWords = 2 * BITS;  // of one group
    const size_t w_row = (w_tile + n0 + sc.y) * (G * kWords);
    const int w_next = 8 * G * kWords;
    const device uint32_t* w_at[4] = {w + w_row, w + w_row + w_next, wu + w_row, wu + w_row + w_next};

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    // Elements 0-7 of a lane are gate and 8-15 up: rows sc.y and sc.y + 8, four columns from sc.x.
    float out[2][16];
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < 16; e++) {
        out[0][e] = 0.0f;
        out[1][e] = 0.0f;
    }
    for (int g = 0; g < G; g++) {
        // This lane's 16 weight codes, from value 16 * cx of the group, for each of its four rows.
        ulong codes[4];
        STEEL_PRAGMA_UNROLL
        for (int q = 0; q < 4; q++) {
            const int at = BITS * cx;  // in 16 bits
            const device uint32_t* word = w_at[q] + g * kWords + at / 2;
            codes[q] = ulong(word[0]);
            if (BITS > 2) {
                codes[q] |= ulong(word[1]) << 32;
            }
            codes[q] >>= 16 * (at & 1);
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
                char4 v;
                if (BITS == 4) {
                    v = as_type<char4>(uint32_t(codes[q] >> (32 * (t >> 1) + 4 * (t & 1))) & 0x0f0f0f0fu);
                } else {
                    STEEL_PRAGMA_UNROLL
                    for (int j = 0; j < 4; j++) {
                        v[j] = char((codes[q] >> (BITS * (4 * t + j))) & ((1u << BITS) - 1u));
                    }
                }
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; j++) {
                    ct_b[q * 4 + j] = v[j];
                }
            }
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < 2; i++) {
                if (i == 1 && !both) {
                    continue;
                }
                STEEL_PRAGMA_UNROLL
                for (int h = 0; h < 2; h++) {
                    const char4 v = *(const device char4*)(qa + (a_row[i][h] + g) * 64 + cx * 16 + t * 4);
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
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < 16; e++) {
            const int at = g * 64 + (e >> 3) * 32 + n0 + sc.x + (e & 3);
            const float s = float(s_tile[at]);
            const float b = float(b_tile[at]);
            const size_t a0 = a_row[0][(e >> 2) & 1] + g;
            const size_t a1 = a_row[1][(e >> 2) & 1] + g;
            out[0][e] += sa[a0] * metal::fma(s, float(acc0[e]), b * float(ra[a0]));
            out[1][e] += sa[a1] * metal::fma(s, float(acc1[e]), b * float(ra[a1]));
        }
    }

    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; i++) {
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < 2; h++) {
            const int r = m0 + i * 16 + h * 8 + sc.y;
            if (r < tile_rows) {
                vec<T, 4> v;
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; j++) {
                    v[j] = bx_silu_mul(static_cast<T>(out[i][h * 4 + j]), static_cast<T>(out[i][h * 4 + j + 8]));
                }
                *(device vec<T, 4>*)(y + size_t(row_start + r) * n + y_col / 2 + n0 + sc.x) = v;
            }
        }
    }
"""


@cache
def _kernels():
    """The activation and matmul kernels, built on first use."""
    quantize = mx.fast.metal_kernel(
        name="bx_moe_a8_codes",
        input_names=["x"],
        output_names=["qa", "sa", "ra"],
        source=_CODES_SOURCE,
    )
    mm = mx.fast.metal_kernel(
        name="bx_moe_a8_gate_up",
        input_names=[
            "qa",
            "sa",
            "ra",
            "w",
            "scales",
            "biases",
            "wu",
            "su",
            "bu",
            "tiles",
            "tile_count",
            "params",
            "rmap",
        ],
        output_names=["y"],
        header=moe_sorted._nax_header() + qmv.SILU_MUL + qmv.UNPACK + moe_sorted._MM_HEADER,
        source=_MM_SOURCE,
    )
    return quantize, mm


def fits(x: mx.array, ids: mx.array, gate, up) -> bool:
    """Whether gate_up computes x's sorted rows ids: a prompt chunk moe_sorted takes, in the formats ported."""
    return (
        x.shape[0] >= ROWS_FROM
        and x.dtype == mx.bfloat16
        and gate.bits in _BITS
        and gate.group_size == _GROUP
        and x.shape[-1] <= _GROUP * _MAX_GROUPS
        and moe_sorted.fits(x, ids, gate, up)
    )


def quantized(x: mx.array, bits: int, per_group: bool = True) -> tuple[mx.array, mx.array, mx.array]:
    """x (T, 1, K) as INT8 codes (T, K), scales and code sums (T, K / 64); per_group off: one scale for the row."""
    T, G = x.shape[0], x.shape[-1] // _GROUP
    return _kernels()[0](
        inputs=[x],
        template=[("T", x.dtype), ("G", G), ("BITS", bits), ("PER_GROUP", per_group)],
        grid=(32, T, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(T, G * _GROUP), (T, G), (T, G)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )


def gate_up(x: mx.array, row_map: mx.array, ids: mx.array, gate, up, per_group: bool = True) -> mx.array:
    """moe_sorted.gate_up on x's INT8 codes."""
    n = gate.weight.shape[1]
    tiles, tile_count, launch = moe_sorted.tiled(ids, gate.weight.shape[0], n)
    return _kernels()[1](
        inputs=[
            *quantized(x, gate.bits, per_group),
            gate.weight,
            gate.scales,
            gate.biases,
            up.weight,
            up.scales,
            up.biases,
            tiles,
            tile_count,
            mx.array([2 * n], dtype=mx.int32),
            row_map,
        ],
        template=[("T", x.dtype), ("G", x.shape[-1] // _GROUP), ("BITS", gate.bits), ("GX", moe_sorted._GX)],
        output_dtypes=[x.dtype],
        **launch,
    )[0]
