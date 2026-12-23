"""mx.conv1d(x, weight, dilation=dilation, groups=channels) as one sum per output, where MLX goes through its
grouped GEMM. The arithmetic is MLX's depthwise_conv_1d (mlx/backend/metal/kernels/conv.metal, MLX v0.32.5,
MIT, Copyright Apple Inc.), which MLX itself only uses without dilation.
"""

import mlx.core as mx

_SOURCE = """
    uint3 at = thread_position_in_grid;    // channel, output row, batch entry
    const device T* in = x + (size_t(at.z) * x_shape[1] + at.y) * C + at.x;
    float acc = 0.0;
    for (int i = 0; i < K; ++i) {
        acc += static_cast<float>(in[size_t(i) * DILATION * C]) * w[at.x * K + i];
    }
    out[(size_t(at.z) * (x_shape[1] - (K - 1) * DILATION) + at.y) * C + at.x] = static_cast<T>(acc);
"""

_conv = mx.fast.metal_kernel(name="dilated_conv", input_names=["x", "w"], output_names=["out"], source=_SOURCE)


def dilated_conv(x: mx.array, weight: mx.array, dilation: int) -> mx.array:
    """x (B, T, C), weight (C, K, 1); returns (B, T - (K - 1) * dilation, C)."""
    B, T, C = x.shape
    K = weight.shape[1]
    rows = T - (K - 1) * dilation
    return _conv(
        inputs=[x, weight],
        template=[("T", x.dtype), ("C", C), ("K", K), ("DILATION", dilation)],
        grid=(C, rows, B),
        threadgroup=(min(C, 256), 1, 1),
        output_shapes=[(B, rows, C)],
        output_dtypes=[x.dtype],
    )[0]
