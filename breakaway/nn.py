"""Quantized layers shared by models; weights stay in the checkpoint's packed affine form."""

import functools
import math

import mlx.core as mx
import mlx.nn as nn

from breakaway.runtime import one_row_at_a_time
from breakaway.tables import take_rows

PACKED_DTYPES = {"weight": mx.uint32, "scales": mx.bfloat16, "biases": mx.bfloat16}


def _packed(rows_shape: tuple, in_dims: int, group_size: int, bits: int) -> dict:
    return {
        "weight": mx.zeros((*rows_shape, in_dims * bits // 32), dtype=PACKED_DTYPES["weight"]),
        "scales": mx.zeros((*rows_shape, in_dims // group_size), dtype=PACKED_DTYPES["scales"]),
        "biases": mx.zeros((*rows_shape, in_dims // group_size), dtype=PACKED_DTYPES["biases"]),
    }


def set_quantization(model: nn.Module, overrides: dict, prefix: str = "") -> int:
    """Remake the placeholders of layers in `overrides` ({path: (group_size, bits)}); return how many changed."""
    layers = {name: m for name, m in model.named_modules() if isinstance(m, (QLinear, QExperts, QEmbedding))}
    changed = 0
    for path, q in overrides.items():
        if not path.startswith(prefix):
            continue
        m = layers.get(path[len(prefix) :])
        if m is None:
            raise ValueError(f"quantization for {path}: no quantized layer by that name")
        if q is None:
            raise ValueError(f"{path}: stored unquantized, but the model quantizes it")
        group_size, bits = q
        if (group_size, bits) == (m.group_size, m.bits):
            continue
        rows, in_dims = m.weight.shape[:-1], m.weight.shape[-1] * 32 // m.bits
        if in_dims * bits % 32 or in_dims % group_size:
            raise ValueError(f"{path}: {in_dims} columns do not pack at {bits} bits, groups of {group_size}")
        m.group_size, m.bits = group_size, bits
        for name, value in _packed(tuple(rows), in_dims, group_size, bits).items():
            setattr(m, name, value)
        changed += 1
    return changed


def same_quantization(modules) -> bool:
    """True when the layers share group size and bits, so one product can read them stacked."""
    return len({(m.group_size, m.bits) for m in modules}) == 1


class QLinear(nn.Module):
    """y = x @ W.T for a quantized W of shape (out_dims, in_dims). No bias term."""

    def __init__(self, in_dims: int, out_dims: int, group_size: int, bits: int):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        for name, value in _packed((out_dims,), in_dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, x: mx.array) -> mx.array:
        if one_row_at_a_time() and x.ndim >= 2 and x.shape[-2] > 1:
            return mx.concatenate([self(mx.contiguous(x[..., i : i + 1, :])) for i in range(x.shape[-2])], axis=-2)
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


@functools.lru_cache(maxsize=64)
def row_ids(shape: tuple) -> mx.array:
    out = mx.arange(math.prod(shape), dtype=mx.uint32).reshape(shape)
    mx.eval(out)
    return out


def stack_in_place(modules: list) -> tuple[mx.array, ...]:
    """Concatenate weight, scales and biases across modules into one buffer and make the modules' arrays views of it."""
    if not same_quantization(modules):
        raise ValueError("stack_in_place: the layers differ in group size or bits")
    out = []
    for name in PACKED_DTYPES:
        parts = [getattr(m, name) for m in modules]
        buf = mx.concatenate(parts, axis=0)
        mx.eval(buf)
        at = 0
        for m, a in zip(modules, parts):
            setattr(m, name, buf[at : at + a.shape[0]])
            at += a.shape[0]
        out.append(buf)
    mx.eval([getattr(m, n) for m in modules for n in PACKED_DTYPES])
    return tuple(out)


class QExperts(nn.Module):
    """A stack of `num` quantized matrices (num, out_dims, in_dims); each token uses a few."""

    def __init__(self, num: int, in_dims: int, out_dims: int, group_size: int, bits: int):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        for name, value in _packed((num, out_dims), in_dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        """x: (..., 1, in_dims) per selected slot; indices: (..., k) expert ids; sorted_indices: x grouped by id.

        Unsorted, lhs_indices are MLX's default, built once per shape. Sorted, they are left out:
        given, MLX takes another kernel path and the results differ.
        """
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            lhs_indices=None if sorted_indices else row_ids(tuple(x.shape[:-2])),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            sorted_indices=sorted_indices,
        )


class QEmbedding(nn.Module):
    """Row lookup in a quantized (num_rows, dims) table; host=True reads a mapped host table on the CPU."""

    def __init__(self, num_rows: int, dims: int, group_size: int, bits: int, host: bool = False):
        super().__init__()
        self.group_size, self.bits, self.host = group_size, bits, host
        for name, value in _packed((num_rows,), dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, ids: mx.array) -> mx.array:
        if self.host:
            rows = [take_rows(getattr(self, n), ids, PACKED_DTYPES[n]) for n in ("weight", "scales", "biases")]
        else:
            rows = [mx.take(getattr(self, n), ids, axis=0) for n in ("weight", "scales", "biases")]
        return mx.dequantize(*rows, group_size=self.group_size, bits=self.bits)


class Norm(nn.Module):
    """RMS norm with a learned scale; with group_size, each slice of that size is normalized on its own."""

    def __init__(self, dims: int, eps: float, group_size: int | None = None):
        super().__init__()
        self.weight = mx.zeros((dims,), dtype=mx.bfloat16)
        self.eps = eps
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        if self.group_size is None:
            return mx.fast.rms_norm(x, self.weight, self.eps)
        shape = x.shape
        x = x.reshape(*shape[:-1], -1, self.group_size)
        x = mx.fast.rms_norm(x, None, self.eps).reshape(shape)
        return x * self.weight
