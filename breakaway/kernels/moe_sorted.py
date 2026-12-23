# SPDX-License-Identifier: Apache-2.0
"""A prompt chunk's expert gate and up products with silu(gate) * up, in one tensor-unit (M5) kernel,
reading each token's row in place. Bit-identical to MLX's sorted gather_qmm (v0.32.5) and the
elementwise ops. Ported from oMLX 0.8.5 (https://github.com/jundot/omlx, Apache-2.0,
omlx/patches/m5_gather_qmm_nax.py), trimmed to its double-buffered 64x64 schedule with separate
gate and up operands; the epilogue is qmv.SILU_MUL.
"""

from functools import cache
from pathlib import Path

import mlx.core as mx

from breakaway.kernels import indexed_attention, qmv

_BITS = (2, 3, 4, 6, 8)
_MAX_EXPERTS = 2048  # the run bounds of every expert live in the scan's threadgroup memory
_BM, _BN, _GX = 64, 64, 32

# Cuts the sorted rows into (row_start, expert, rows, 0) tiles of at most BM rows of one expert,
# expert-major: run bounds found in parallel over the rows, then a threadgroup scan of the tile counts.
_SCAN_HEADER = """
using namespace metal;

template <int BM>
METAL_FUNC void bx_tile_scan(
    const device uint32_t* idx,
    const constant int* params,
    device uint32_t* tiles,
    device uint32_t* tile_count,
    threadgroup uint32_t* run_start,
    threadgroup uint32_t* run_end,
    threadgroup uint32_t* simd_tot,
    const uint lid,
    const uint tg_size,
    const uint sg,
    const uint lane) {
  const int M = params[0];
  const int E = params[1];
  const uint32_t max_tiles = uint32_t(params[2]);
  for (int e = int(lid); e < E; e += int(tg_size)) {
    run_start[e] = 0;
    run_end[e] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each thread walks 4 consecutive rows per step, with their neighbours
  // (0xffffffff past either end, never a valid expert).
  for (int g0 = 4 * int(lid); g0 < M; g0 += 4 * int(tg_size)) {
    const int cnt = min(4, M - g0);
    uint32_t v[6];
    v[0] = g0 > 0 ? idx[g0 - 1] : 0xffffffffu;
    for (int j = 0; j < 4; j++) {
      v[j + 1] = j < cnt ? idx[g0 + j] : 0xffffffffu;
    }
    v[5] = g0 + 4 < M ? idx[g0 + 4] : 0xffffffffu;
    for (int j = 0; j < cnt; j++) {
      const uint32_t e = v[j + 1];
      if (e < uint32_t(E)) {
        if (v[j] != e) {
          run_start[e] = uint32_t(g0 + j);
        }
        if (v[j + 2] != e) {
          run_end[e] = uint32_t(g0 + j + 1);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_simd = (tg_size + 31) / 32;
  uint32_t running = 0;
  for (int base = 0; base < E; base += int(tg_size)) {
    const int e = base + int(lid);
    uint32_t start = 0;
    uint32_t cnt = 0;
    if (e < E) {
      start = run_start[e];
      const uint32_t end = run_end[e];
      cnt = end > start ? end - start : 0;
    }
    const uint32_t nt = (cnt + BM - 1) / BM;
    const uint32_t local = simd_prefix_exclusive_sum(nt);
    const uint32_t stot = simd_sum(nt);
    if (lane == 0) {
      simd_tot[sg] = stot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t prefix = 0;
    uint32_t total = 0;
    for (uint s = 0; s < n_simd; s++) {
      const uint32_t v = simd_tot[s];
      prefix += (s < sg) ? v : 0;
      total += v;
    }
    const uint32_t off = running + prefix + local;
    for (uint32_t j = 0; j < nt && off + j < max_tiles; j++) {
      const uint32_t r = start + j * BM;
      *((device uint4*)tiles + off + j) =
          uint4(r, uint32_t(e), min(uint32_t(BM), start + cnt - r), 0);
    }
    running += total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0) {
    tile_count[0] = min(running, max_tiles);
  }
}
"""

_SCAN_SOURCE = """
    threadgroup uint32_t run_start[MAXE];
    threadgroup uint32_t run_end[MAXE];
    threadgroup uint32_t simd_tot[32];
    bx_tile_scan<BM>(
        idx, params, tiles, tile_count, run_start, run_end, simd_tot,
        thread_index_in_threadgroup, threads_per_threadgroup.x,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

# One single-expert 64-row x 64-column output tile per threadgroup: 2 x 2 simdgroups of 32 x 32.
# The weight tile alternates 16-row blocks of gate and up rows of the same 16 output columns, so
# each lane accumulates both products of its output element; 64-deep K steps, double-buffered.
_MM_HEADER = """
using namespace metal;
using namespace mlx::steel;

namespace bx_moe {

STEEL_CONST int kBN = 64;
STEEL_CONST int kWN = 2;
STEEL_CONST short kSM = 32;
STEEL_CONST short kSN = kBN / kWN;
STEEL_CONST short kSK = 32;
STEEL_CONST short kTM = kSM / 16;
STEEL_CONST short kTN = kSN / 16;
STEEL_CONST int kBK = 64;
STEEL_CONST int kThreads = 2 * kWN * 32;
// Each loader thread dequantizes kVPT consecutive values of one weight row.
STEEL_CONST int kVPT = kBN * kBK / kThreads;
STEEL_CONST int kTPR = kBK / kVPT;

// w = scale * q + bias in fp32, rounded once to T, as MLX's dequantize() does.
template <typename T, int GS, int BITS>
struct AffineQ {
  STEEL_CONST int kBits = BITS;
  STEEL_CONST int kGroup = GS;
  const device T* scales;
  const device T* biases;

  struct P {
    float s;
    float b;
  };

  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
    biases += n;
  }
  METAL_FUNC P params(const int g) const thread {
    return P{float(scales[g]), float(biases[g])};
  }
  METAL_FUNC static T dq(thread const P& p, const uint32_t q) {
    return static_cast<T>(p.s * float(q) + p.b);
  }
};

// Tile row r: the even 16-row blocks are gate rows, the odd ones up rows, of output columns
// (r >> 5) * 16 + (r & 15).
METAL_FUNC int pair_row(const int r) {
  return ((r >> 5) << 4) + (r & 15);
}

METAL_FUNC bool loads_up(const uint lid) {
  return ((lid / kTPR) >> 4) & 1;
}

// Loader thread lid owns row lid / kTPR of the kBN x kBK tile and the kVPT values from column
// (lid % kTPR) * kVPT, in kNG chunks that each lie in one quantization group. fetch() reads the
// packed words and group parameters of one K step, store() dequantizes them (row stride kBKP).
template <typename T, typename Q>
struct TileLoader {
  using P = typename Q::P;
  STEEL_CONST int kBits = Q::kBits;
  STEEL_CONST int kWords = kVPT * kBits / 32;
  STEEL_CONST int kPer = 32 / kBits;
  STEEL_CONST uint32_t kMask = (1u << kBits) - 1u;
  STEEL_CONST int kGV = kVPT < Q::kGroup ? kVPT : Q::kGroup;
  STEEL_CONST int kNG = kVPT / kGV;
  STEEL_CONST int kWPG = kGV * kBits / 32;
  STEEL_CONST int kBKP = kBK + 16 / sizeof(T);

  const device uint32_t* src;
  Q q;
  const short row;
  const short col;
  uint32_t raw[kWords];
  P p[kNG];

  METAL_FUNC TileLoader(const device uint8_t* w_tile, const int K, thread const Q& q_, const uint lid) thread
      : q(q_), row(short(lid / kTPR)), col(short((lid % kTPR) * kVPT)) {
    const size_t w_off = size_t(pair_row(row));
    src = (const device uint32_t*)(w_tile + w_off * (K * kBits / 8) + col * kBits / 8);
    q.advance(w_off * (K / Q::kGroup));
  }

  METAL_FUNC void fetch(const int kb) thread {
    const device uint32_t* ptr = src + kb * (kBK * kBits / 32);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      raw[i] = ptr[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      p[g] = q.params((kb * kBK + col + g * kGV) / Q::kGroup);
    }
  }

  METAL_FUNC void store(threadgroup T* Ws) const thread {
    threadgroup T* dst = Ws + row * kBKP + col;
    if constexpr (kBits == 4 || kBits == 8) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kWords; i++) {
        vec<T, kPer> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kPer; j++) {
          v[j] = Q::dq(p[i / kWPG], (raw[i] >> (kBits * j)) & kMask);
        }
        *(threadgroup vec<T, kPer>*)(dst + i * kPer) = v;
      }
    } else {
      // 3-bit and 6-bit values cross word boundaries.
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kVPT; i += 8) {
        vec<T, 8> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 8; j++) {
          v[j] = Q::dq(p[(i + j) / kGV], bx_unpack<kBits>(raw, i + j));
        }
        *(threadgroup vec<T, 8>*)(dst + i) = v;
      }
    }
  }
};

// D.frag_at(i, 0) holds gate and D.frag_at(i, 1) up of the same 16 output columns. Each is
// rounded to T as gather_qmm's store rounds it, then bx_silu_mul writes the [rows, 16] block.
template <typename T, typename DTile>
METAL_FUNC void store_act(thread const DTile& D, device T* y, const int ld, const int rows) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < DTile::kTileRows; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < BaseNAXFrag::kElemRows; h++) {
      const int r = i * BaseNAXFrag::kFragRows + h * BaseNAXFrag::kElemRowsJump + sc.y;
      if (r < rows) {
        vec<T, BaseNAXFrag::kElemCols> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
          const short e = h * BaseNAXFrag::kElemCols + j;
          v[j] = bx_silu_mul(static_cast<T>(D.frag_at(i, 0)[e]), static_cast<T>(D.frag_at(i, 1)[e]));
        }
        *(device vec<T, BaseNAXFrag::kElemCols>*)(y + size_t(r) * ld + sc.x) = v;
      }
    }
  }
}

// x holds the token rows; sorted row r reads token row rmap[r]. N is twice the expert width.
template <typename T, typename Q>
METAL_FUNC void gather_db(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup T* Ws,
    const uint sgid,
    const uint lane) {
  constexpr int BKP = kBK + 16 / sizeof(T);
  constexpr int kTile = kBN * BKP;
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / kBK;
  const int half_n = N / 2;
  const int w_col = y_col / 2;

  const size_t w_row = size_t(expert) * half_n + w_col;
  q.advance(w_row * K_g);
  TileLoader<T, Q> loader(w + w_row * K_w, K, q, sgid * 32 + lane);

  const int m0 = kSM * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);

  const short2 sc = BaseNAXFrag::get_coord();
  uint x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) + uint(sc.x);
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup T* wsg = Ws + (sgid % kWN) * kSN * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  loader.fetch(0);
  loader.store(Ws);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more) {
      loader.fetch(kb + 1);
    }
    const threadgroup T* wb = wsg + (kb & 1) * kTile;
    STEEL_PRAGMA_UNROLL
    for (short kk1 = 0; kk1 < kBK; kk1 += kSK) {
      NAXTile<T, kTN, 2> Btile;
      Btile.template load<T, BKP, 1>(wb + kk1);
      const int k = kb * kBK + kk1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        if (i < m_frags) {
          NAXTile<T, 1, 2> Atile;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const device T* xp = x + x_off[i][h] + k;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
              Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; kk++) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < kTN; j += 2) {
              BaseNAXFrag::mma(
                  D.frag_at(i, j),
                  D.frag_at(i, j + 1),
                  Atile.frag_at(0, kk),
                  metal::bool_constant<false>{},
                  Btile.frag_at(j, kk),
                  Btile.frag_at(j + 1, kk),
                  metal::bool_constant<true>{});
            }
          }
        }
      }
    }
    if (more) {
      loader.store(Ws + ((kb + 1) & 1) * kTile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rows > 0) {
    store_act<T>(D, y + size_t(row_start + m0) * half_n + w_col + (kSN / 2) * (sgid % kWN), half_n, rows);
  }
}

// Row tile t sits on grid x t % GX and (t / GX, column) on y, so all threadgroups of a row
// tile share one x coordinate and a tile's columns run GX threadgroups apart.
template <int GX>
METAL_FUNC bool tile_of(
    const device uint32_t* tiles, const uint tile_count, const uint3 tid, const int N, thread uint4& desc,
    thread int& y_col) {
  const uint n_cols = uint((N + kBN - 1) / kBN);
  const uint t = (tid.y / n_cols) * GX + tid.x;
  if (t >= tile_count) {
    return false;
  }
  desc = *((const device uint4*)tiles + t);
  y_col = int(tid.y % n_cols) * kBN;
  return true;
}

} // namespace bx_moe
"""

# Each loader thread reads the operand (gate or up) of its weight row.
_MM_SOURCE = """
    using Q = bx_moe::AffineQ<T, GS, BITS>;
    threadgroup T Ws[2 * bx_moe::kBN * (bx_moe::kBK + 16 / sizeof(T))];
    uint4 desc;
    int y_col;
    if (!bx_moe::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, params[0], desc, y_col)) {
        return;
    }
    const uint lid = simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup;
    const bool up_row = bx_moe::loads_up(lid);
    Q q{up_row ? su : scales, up_row ? bu : biases};
    bx_moe::gather_db<T, Q>(
        x, rmap, (const device uint8_t*)(up_row ? wu : w), q, desc, y_col, y, params[0], params[1], Ws,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""


def _nax_header() -> str | None:
    """MLX's steel/gemm/nax.h with the MLX headers it includes inlined once, those metal_kernel prepends left out."""
    root = Path(mx.__file__).parent / "include"
    seen = {
        root / f"mlx/backend/metal/kernels/{p}"
        for p in ("utils.h", "bf16.h", "bf16_math.h", "complex.h", "defines.h", "logging.h")
    }

    def expand(rel: str) -> str:
        path = root / rel
        if path in seen:
            return ""
        seen.add(path)
        lines = []
        for line in path.read_text().splitlines():
            s = line.strip()
            if s.startswith('#include "mlx/') and s.endswith('"'):
                lines.append(expand(s[len('#include "') : -1]))
            elif s != "#pragma once":
                lines.append(line)
        return "\n".join(lines)

    try:
        return expand("mlx/backend/metal/kernels/steel/gemm/nax.h")
    except OSError:
        return None


@cache
def _kernels():
    """The scan and matmul kernels, built on first use; None without MLX's NAX headers."""
    nax = _nax_header()
    if nax is None:
        return None
    scan = mx.fast.metal_kernel(
        name="bx_moe_tile_scan",
        input_names=["idx", "params"],
        output_names=["tiles", "tile_count"],
        header=_SCAN_HEADER,
        source=_SCAN_SOURCE,
    )
    mm = mx.fast.metal_kernel(
        name="bx_moe_gate_up",
        input_names=["x", "w", "scales", "biases", "wu", "su", "bu", "tiles", "tile_count", "params", "rmap"],
        output_names=["y"],
        header=nax + qmv.SILU_MUL + qmv.UNPACK + _MM_HEADER,
        source=_MM_SOURCE,
    )
    return scan, mm


def fits(x: mx.array, ids: mx.array, gate, up) -> bool:
    """Whether gate_up computes x's sorted rows ids: MLX's sorted NAX kernel's own case, in formats ported."""
    E, n, K = gate.weight.shape[0], gate.weight.shape[1], x.shape[-1]
    return (
        indexed_attention.is_available("tensor_ops")
        and x.dtype in (mx.bfloat16, mx.float16)
        and ids.dtype == mx.uint32
        and ids.size >= 16
        and ids.size // E >= 4
        and E <= _MAX_EXPERTS
        and x.size < 2**32
        and gate.bits == up.bits
        and gate.bits in _BITS
        and gate.group_size == up.group_size
        and gate.group_size in (32, 64, 128)
        and gate.weight.shape == up.weight.shape
        and getattr(gate, "biases", None) is not None
        and gate.scales.dtype == gate.biases.dtype == up.scales.dtype == up.biases.dtype == x.dtype
        and K * gate.bits // 32 == gate.weight.shape[-1]
        and K % 64 == 0
        and n % 32 == 0
        and _kernels() is not None
    )


def tiled(ids: mx.array, E: int, n: int) -> tuple[mx.array, mx.array, dict]:
    """The tiles of sorted rows ids of E experts, their count, and the launch of a kernel writing (M, 1, n) by tile."""
    M = ids.size
    max_tiles = (M + _BM - 1) // _BM + min(E, M)
    tiles, tile_count = _kernels()[0](
        inputs=[ids, mx.array([M, E, max_tiles], dtype=mx.int32)],
        template=[("BM", _BM), ("MAXE", _MAX_EXPERTS)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(max_tiles * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    n_cols = 2 * n // _BN
    rows = ((max_tiles + _GX - 1) // _GX) * n_cols
    return (
        tiles,
        tile_count,
        {
            "grid": (_GX * 32, rows * 2, _BM // 32),
            "threadgroup": (32, 2, _BM // 32),
            "output_shapes": [(M, 1, n)],
        },
    )


def gate_up(x: mx.array, row_map: mx.array, ids: mx.array, gate, up) -> mx.array:
    """silu(gate) * up for sorted rows ids, (M, 1, n): sorted row r is token row row_map[r] of x (T, 1, K)."""
    n, K = gate.weight.shape[1], x.shape[-1]
    tiles, tile_count, launch = tiled(ids, gate.weight.shape[0], n)
    return _kernels()[1](
        inputs=[
            x,
            gate.weight,
            gate.scales,
            gate.biases,
            up.weight,
            up.scales,
            up.biases,
            tiles,
            tile_count,
            mx.array([2 * n, K], dtype=mx.int32),
            row_map,
        ],
        template=[("T", x.dtype), ("GS", gate.group_size), ("BITS", gate.bits), ("GX", _GX)],
        output_dtypes=[x.dtype],
        **launch,
    )[0]
