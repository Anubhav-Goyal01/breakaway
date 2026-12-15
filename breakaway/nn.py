"""Small building blocks shared by models: quantized linear layers, expert stacks, embeddings.

Weights stay in the checkpoint's packed form (affine quantization): `weight` holds
`bits`-bit integers packed into uint32, and each group of `group_size` inputs has
one `scale` and one `bias` (bf16), so value = q * scale + bias.

Parameters are created as lazy zeros of the right shape and replaced by the
checkpoint on load; they are never materialized.
"""

import functools
import os
import math

import mlx.core as mx
import mlx.nn as nn

from breakaway.runtime import one_row_at_a_time
from breakaway.tables import take_rows

_PACKED_DTYPES = {"weight": mx.uint32, "scales": mx.bfloat16, "biases": mx.bfloat16}


def _packed(rows_shape: tuple, in_dims: int, group_size: int, bits: int) -> dict:
    return {
        "weight": mx.zeros((*rows_shape, in_dims * bits // 32), dtype=_PACKED_DTYPES["weight"]),
        "scales": mx.zeros((*rows_shape, in_dims // group_size), dtype=_PACKED_DTYPES["scales"]),
        "biases": mx.zeros((*rows_shape, in_dims // group_size), dtype=_PACKED_DTYPES["biases"]),
    }


def set_quantization(model: nn.Module, overrides: dict, prefix: str = "") -> int:
    """Give the quantized layers named in `overrides` ({module path: (group_size,
    bits)}, the checkpoint's per-tensor quantization) their own group size and bits:
    their packed placeholders are made again in that shape (the weights load after).
    prefix: the model's path in the checkpoint's names. Returns how many changed.
    A path naming no quantized layer is an error, as is a quantized layer the file
    stores unquantized (False): both mean the model and the file disagree."""
    layers = {name: m for name, m in model.named_modules() if isinstance(m, (QLinear, QExperts, QEmbedding))}
    changed = 0
    for path, q in overrides.items():
        if not path.startswith(prefix):
            continue
        m = layers.get(path[len(prefix):])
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
    """True when the layers share group size and bits: only then can one product
    read them stacked (stack_in_place)."""
    return len({(m.group_size, m.bits) for m in modules}) == 1


# One-row products through kernels/qmv_narrow (same bits as quantized_matmul, more
# threadgroups): 1 output row per simdgroup up to 4,096 rows, 2 above, MLX's own
# kernel past 32,768 (the vocabulary head already streams at full speed).
NARROW = os.environ.get("BREAKAWAY_QMV_NARROW", "0") == "1"


def qmatmul(x: mx.array, w: mx.array, scales: mx.array, biases, group_size: int, bits: int) -> mx.array:
    """mx.quantized_matmul(x, w, scales, biases, transpose=True), one-row calls narrow-tiled."""
    if NARROW and x.size == x.shape[-1] and w.shape[0] <= 32768:
        from breakaway.kernels import qmv_narrow

        nr = 1 if w.shape[0] <= 4096 else 2
        if qmv_narrow.fits(x, w, scales, biases, bits, group_size, nr):
            return qmv_narrow.matmul(x, w, scales, biases, bits, group_size, nr)
    return mx.quantized_matmul(x, w, scales, biases, transpose=True, group_size=group_size, bits=bits)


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
        return qmatmul(x, self.weight, self.scales, self.biases, self.group_size, self.bits)


@functools.lru_cache(maxsize=64)
def _row_ids(shape: tuple) -> mx.array:
    """0, 1, ... over `shape`, uint32, evaluated once: gather_qmm's default lhs_indices."""
    out = mx.arange(math.prod(shape), dtype=mx.uint32).reshape(shape)
    mx.eval(out)
    return out


def stack_in_place(modules: list, names=("weight", "scales", "biases")) -> tuple[mx.array, ...]:
    """For each of `names`: one buffer holding the modules' arrays end to end along
    axis 0, the modules' own arrays replaced by contiguous views of it (same names,
    shapes and values; nothing copied twice). Returns the buffers. Lets one launch
    read several same-input projections (stacked outputs) while every parameter
    keeps its checkpoint name."""
    if not same_quantization(modules):
        raise ValueError("stack_in_place: the layers differ in group size or bits")
    out = []
    for name in names:
        parts = [getattr(m, name) for m in modules]
        buf = mx.concatenate(parts, axis=0)
        mx.eval(buf)
        at = 0
        for m, a in zip(modules, parts):
            setattr(m, name, buf[at : at + a.shape[0]])
            at += a.shape[0]
        out.append(buf)
    mx.eval([getattr(m, n) for m in modules for n in names])
    return tuple(out)


class QExperts(nn.Module):
    """A stack of `num` quantized matrices (num, out_dims, in_dims); each token uses a few."""

    def __init__(self, num: int, in_dims: int, out_dims: int, group_size: int, bits: int):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        for name, value in _packed((num, out_dims), in_dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        """x: (..., 1, in_dims) per selected expert slot; indices: (..., k) expert ids.

        sorted_indices: rows of x are grouped by expert id, which lets MLX use its
        matrix-matrix kernel (used for prompts) instead of one product per row.
        Unsorted (decode), lhs_indices are passed: what MLX makes when none are
        given (each row of x is its own input), built once per shape instead of an
        Arange in every call. Sorted, they are left out: MLX then takes another
        kernel path (measured: different results with them given).
        """
        return mx.gather_qmm(
            x, self.weight, self.scales, self.biases,
            lhs_indices=None if sorted_indices else _row_ids(tuple(x.shape[:-2])),
            rhs_indices=indices, transpose=True,
            group_size=self.group_size, bits=self.bits,
            sorted_indices=sorted_indices,
        )


class QEmbedding(nn.Module):
    """Row lookup in a quantized (num_rows, dims) table.

    host: the table is a big, rarely-read host table (breakaway.tables): rows are
    gathered on the CPU stream, so the table can stay a memory map of the file
    (held as raw bytes; the gathered rows are viewed back as their dtype).
    """

    def __init__(self, num_rows: int, dims: int, group_size: int, bits: int, host: bool = False):
        super().__init__()
        self.group_size, self.bits, self.host = group_size, bits, host
        for name, value in _packed((num_rows,), dims, group_size, bits).items():
            setattr(self, name, value)

    def __call__(self, ids: mx.array) -> mx.array:
        if self.host:
            rows = [take_rows(getattr(self, n), ids, _PACKED_DTYPES[n]) for n in ("weight", "scales", "biases")]
        else:
            rows = [mx.take(getattr(self, n), ids, axis=0) for n in ("weight", "scales", "biases")]
        return mx.dequantize(*rows, group_size=self.group_size, bits=self.bits)


class Norm(nn.Module):
    """RMS norm with a learned scale (the checkpoint stores the scale itself).

    With `group_size`, each consecutive slice of that size is normalized on its
    own (used on the 4 concatenated hyper-connection streams), then scaled.
    """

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
