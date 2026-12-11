"""Small building blocks shared by models: quantized linear layers, expert stacks, embeddings.

Weights stay in the checkpoint's packed form (affine quantization): `weight` holds
`bits`-bit integers packed into uint32, and each group of `group_size` inputs has
one `scale` and one `bias` (bf16), so value = q * scale + bias.

Parameters are created as lazy zeros of the right shape and replaced by the
checkpoint on load; they are never materialized.
"""

import mlx.core as mx
import mlx.nn as nn


def _packed(rows_shape: tuple, in_dims: int, group_size: int, bits: int) -> dict:
    return {
        "weight": mx.zeros((*rows_shape, in_dims * bits // 32), dtype=mx.uint32),
        "scales": mx.zeros((*rows_shape, in_dims // group_size), dtype=mx.bfloat16),
        "biases": mx.zeros((*rows_shape, in_dims // group_size), dtype=mx.bfloat16),
    }


class QLinear(nn.Module):
    """y = x @ W.T for a quantized W of shape (out_dims, in_dims). No bias term."""

    def __init__(self, in_dims: int, out_dims: int, group_size: int, bits: int):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        for name, value in _packed((out_dims,), in_dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x, self.weight, self.scales, self.biases,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )


class QExperts(nn.Module):
    """A stack of `num` quantized matrices (num, out_dims, in_dims); each token uses a few."""

    def __init__(self, num: int, in_dims: int, out_dims: int, group_size: int, bits: int):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        for name, value in _packed((num, out_dims), in_dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """x: (..., 1, in_dims) per selected expert slot; indices: (..., k) expert ids."""
        return mx.gather_qmm(
            x, self.weight, self.scales, self.biases,
            rhs_indices=indices, transpose=True,
            group_size=self.group_size, bits=self.bits,
        )


class QEmbedding(nn.Module):
    """Row lookup in a quantized (num_rows, dims) table."""

    def __init__(self, num_rows: int, dims: int, group_size: int, bits: int):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        for name, value in _packed((num_rows,), dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, ids: mx.array) -> mx.array:
        return mx.dequantize(
            self.weight[ids], self.scales[ids], self.biases[ids],
            group_size=self.group_size, bits=self.bits,
        )


class Norm(nn.Module):
    """RMS norm with a learned scale (the checkpoint stores the scale itself)."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.zeros((dims,), dtype=mx.bfloat16)
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)
