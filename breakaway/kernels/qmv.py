"""Quantized matrix-vector rows as MLX computes them, for kernels that fuse a product with the
ops around it: bx_rows is qmv_fast_impl's arithmetic, bx_quad_row qmv_quad_impl's. Rows never
share partial sums, so which rows a simdgroup or quad takes changes no bits.
"""

from breakaway.switches import on

BITS = (2, 3, 4, 5, 6, 8) if on("bits-2-6") else (4, 5, 8)


def block(bits: int) -> int:
    """Input values one simdgroup reads per step of qmv_fast (quantized.cpp's qmv_fast_k_alignment);
    inputs must be a multiple of it."""
    return {3: 8, 5: 8, 6: 4}.get(bits, 32 // bits) * (1 if bits == 2 else 2) * 32


# silu(g) * u as MLX computes nn.silu(g) * u in T: its Sigmoid (unary_ops.h), then the two products.
SILU_MUL = """
template <typename T>
inline T bx_silu_mul(T g, T u) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
  T sg = T((g < 0) ? y : 1 - y);
  T gs = T(float(g) * float(sg));
  return T(float(gs) * float(u));
}
"""


# Value i of consecutive BITS-bit values, low bits first, in 32-bit words; one can start in a word and end in the next.
UNPACK = """
template <int BITS>
inline uint32_t bx_unpack(const thread uint32_t* raw, short i) {
  const short at = i * BITS;
  const short sh = at & 31;
  uint32_t v = raw[at >> 5] >> sh;
  if (sh + BITS > 32) {
    v |= raw[(at >> 5) + 1] << (32 - sh);
  }
  return v & ((1u << BITS) - 1u);
}
"""


# qmv_wide_impl's inner loop (quantized.h) for one group of a weight row, added to ROWS inputs that lie `stride`
# apart in x: 8 values at a time, each dequantized once for all of them.
WIDE = (
    UNPACK
    + """
template <typename T, int GS, int BITS, int ROWS>
inline void bx_wide_group(
    const device uint32_t* w, float scale, float bias, const threadgroup T* x, int stride, thread float* result) {
  #pragma unroll
  for (int k = 0; k < GS; k += 32) {
    uint32_t raw[BITS];
    #pragma unroll
    for (int i = 0; i < BITS; i++) {
      raw[i] = w[k / 32 * BITS + i];
    }
    #pragma unroll
    for (int sub = 0; sub < 32; sub += 8) {
      float w_dq[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        w_dq[i] = scale * float(bx_unpack<BITS>(raw, sub + i)) + bias;
      }
      #pragma unroll
      for (int v = 0; v < ROWS; v++) {
        const threadgroup T* xc = x + v * stride + k + sub;
        float acc = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          acc += static_cast<float>(xc[i]) * w_dq[i];
        }
        result[v] += acc;
      }
    }
  }
}
"""
)


# load_vector and qdot from mlx/backend/metal/kernels/quantized.h (MLX v0.32.5, MIT,
# Copyright Apple Inc.), for the bit widths in BITS, unchanged but for
# the input vector's pointer type (device or threadgroup memory).
HEADER = (
    """
template <int bits, int wsize = 8>
inline constexpr short bx_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

template <int bits, int wsize = 8>
inline constexpr short bx_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

template <typename T, typename U, int values_per_thread, int bits, typename P>
inline U bx_load_vector(P x, thread U* x_thread) {
  U sum = 0;
  if (bits == 2) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (bits == 3) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (bits == 4) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (bits == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (bits == 6) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename U, int values_per_thread, int bits>
inline U bx_qdot(const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum) {
  U accum = 0;
  if (bits == 2) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (bits == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);
      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);
      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  } else if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  } else if (bits == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];
      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);
      accum += (w[2] & 0xfc) * x_thread[3];
    }
  } else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

// NR rows of w against x, each as qmv_fast_impl computes it (K a multiple of its block size).
template <typename T, int group_size, int bits, int NR, typename P>
inline void bx_rows(
    const device uint8_t* w, const device T* scales, const device T* biases,
    P x, int K, thread const int* rows, uint lane, thread float* out) {
  constexpr int packs_per_thread = bits <= 2 ? 1 : 2;
  constexpr int pack_factor = bx_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = bx_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[NR] = {0};
  const int in_w = K * bytes_per_pack / pack_factor;
  const int in_g = K / group_size;
  const device uint8_t* ws = w + lane * packs_per_thread * bytes_per_pack;
  const device T* sc = scales + lane / scale_step_per_thread;
  const device T* bi = biases + lane / scale_step_per_thread;
  x += lane * values_per_thread;
  for (int k = 0; k < K; k += block_size) {
    U sum = bx_load_vector<T, U, values_per_thread, bits, P>(x, x_thread);
    for (int r = 0; r < NR; r++) {
      const device uint8_t* wl = ws + size_t(rows[r]) * in_w;
      U s = sc[size_t(rows[r]) * in_g];
      U b = bi[size_t(rows[r]) * in_g];
      result[r] += bx_qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }
    ws += block_size * bytes_per_pack / pack_factor;
    sc += block_size / group_size;
    bi += block_size / group_size;
    x += block_size;
  }
  for (int r = 0; r < NR; r++) {
    out[r] = simd_sum(result[r]);
  }
}

// qmv_quad_impl's arithmetic for one row per quad (K = 64 or 128); w, scales, biases point at the row.
template <typename T, int group_size, int bits, int K>
inline float bx_quad_row(
    const device uint8_t* w, const device T* scales, const device T* biases,
    thread const float* x_thread, float sum, uint quad_lid) {
  constexpr int values_per_thread = K / 4;
  constexpr int pack_factor = 32 / bits;
  constexpr int packs_per_thread = values_per_thread / pack_factor;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  const device uint8_t* wl = w + quad_lid * packs_per_thread * 4;
  float s = scales[quad_lid / scale_step_per_thread];
  float b = biases[quad_lid / scale_step_per_thread];
  float r = bx_qdot<float, values_per_thread, bits>(wl, x_thread, s, b, sum);
  return quad_sum(r);
}
"""
    + SILU_MUL
)
