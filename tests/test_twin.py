"""Twin test: our engine against the reference with its fast kernels switched off.

With our kernels and compiled decode off, both run the same plain MLX ops in the same order, so
they must agree bit for bit. A difference means a changed computation, not rounding. The
correctness bar is test_quality.py."""

import tempfile

import mlx.core as mx
import numpy as np
import pytest

from breakaway.load import read_weights
from breakaway.models.qwen4 import is_host_tensor
from breakaway.tables import mapped_shape, safetensors_index

from .reference import ROWS, eval_ids, our_step, reference_step, set_reference_kernels

CALLS = {
    "prompt 2304 (sparse prefill), then 8 single tokens": [2304] + [1] * 8,
    "prompt 2040, then 16 single tokens across 2048": [2040] + [1] * 16,
    "prompt in two chunks, 1500 + 1060": [1500, 1060],
    "prompt 2043 (not a multiple of 4), then 4, 8, 1, 3 tokens": [2043, 4, 8, 1, 3],
    "prompt 61, then 4 (no expert sort), 8 (expert sort), 1": [61, 4, 8, 1],
}
PARTS = ("weight", "scales", "biases")


class FileTable:
    """A quantized table read from the checkpoint file at each call, so none of it stays in MLX memory."""

    def __init__(self, index: dict, name: str, group_size: int, bits: int):
        entries = [index[f"{name}.{part}"] for part in PARTS]
        self.maps = [np.memmap(e["file"], np.uint8, "r", e["offset"], mapped_shape(e)) for e in entries]
        self.group_size, self.bits = group_size, bits

    def __call__(self, ids: mx.array) -> mx.array:
        rows = np.array(ids)
        weight, scales, biases = (mx.array(m[rows]) for m in self.maps)
        return mx.dequantize(
            weight.view(mx.uint32),
            scales.view(mx.bfloat16),
            biases.view(mx.bfloat16),
            group_size=self.group_size,
            bits=self.bits,
        )


def _pieces(logits: mx.array):
    """(positions, raw bits with bf16 as uint16) for ROWS positions at a time: all at once is a second 1 GB copy."""
    mx.eval(logits)
    bits = logits.view(mx.uint16)
    for start in range(0, logits.shape[1], ROWS):
        piece = slice(start, start + ROWS)
        yield piece, np.array(bits[:, piece])


def _to_disk(logits: mx.array) -> np.ndarray:
    """The logits' raw bits in a temporary file the OS can drop, not swap."""
    with tempfile.NamedTemporaryFile(prefix="twin-", suffix=".u16") as f:
        out = np.memmap(f.name, dtype=np.uint16, mode="w+", shape=logits.shape)
    for piece, bits in _pieces(logits):
        out[:, piece] = bits
        out.flush()  # only written pages can be dropped
    return out


@pytest.fixture(scope="module")
def plain_reference(pair):
    """The reference with its kernels off."""
    ref = pair[0]
    set_reference_kernels(ref, False)
    yield ref
    set_reference_kernels(ref, True)


@pytest.fixture(scope="module")
def plain_ours(pair_with):
    """Ours with our kernels and compiled decode off."""
    return pair_with(use_kernels=False, compile_decode=False)


@pytest.fixture(scope="module")
def tables_in_file(pair, plain_ours, qwen4_path):
    """Every model reads its n-gram tables from the file, once each table is seen to give the same bits both ways."""
    ref, ours, _ = pair
    ours.clear_compiled()  # a compiled step keeps the tables it was traced with
    layer = next(i for i, m in enumerate(ours.model.layers) if hasattr(m, "ple"))
    owners = [m.model.layers[layer].ple.ple_embedding for m in (ref, ours, plain_ours)]
    in_memory = [o.ngram_embedding for o in owners]
    used = owners[1].host_rows(np.array([eval_ids()]), np.full((1, owners[1].n - 1), owners[1].eos))[0]
    index = safetensors_index(qwen4_path)
    unread = {name: a for name, a in read_weights(qwen4_path).items() if is_host_tensor(name)}
    size = sum(a.nbytes for a in unread.values())
    before = mx.get_active_memory()
    in_file = []
    for i, tables in enumerate(zip(*in_memory, strict=True)):
        name = f"model.layers.{layer}.ple.ple_embedding.ngram_embedding.{i}"
        in_file.append(FileTable(index, name, tables[1].group_size, tables[1].bits))
        spread = np.linspace(0, tables[1].weight.shape[0] - 1, 1024, dtype=np.int64)  # first and last row included
        ids = mx.array(np.concatenate([used[:, i], spread]))
        bits = [np.array(t(ids).view(mx.uint16)) for t in (*tables, in_file[i])]
        assert all(np.array_equal(b, bits[-1]) for b in bits), f"{name}: rows differ between memory and file"
        for t in tables:
            t.update({part: unread[f"{name}.{part}"] for part in PARTS})  # takes no memory until it is used
        mx.synchronize()  # a running GPU command holds its inputs
        mx.clear_cache()
    for o in owners:
        o.ngram_embedding = in_file
    after = mx.get_active_memory()
    print(
        f"\nMLX active memory {before / 1e9:.2f} GB, {after / 1e9:.2f} GB without {size / 1e9:.2f} GB of tables",
        flush=True,
    )
    assert before - after > 0.99 * size, "something still holds the tables"
    yield
    for o, tables in zip(owners, in_memory, strict=True):
        o.ngram_embedding = tables


@pytest.mark.usefixtures("tables_in_file")
@pytest.mark.parametrize("name", CALLS)
def test_twin_exact(plain_reference, plain_ours, name):
    ids = mx.array(eval_ids())[None]
    ref_step, step = reference_step(plain_reference), our_step(plain_ours)
    pos = 0
    for n in CALLS[name]:
        x = ids[:, pos : pos + n]
        where = f"{name}: differs in call of {n} tokens at position {pos}"
        # One model at a time, the reference's logits parked on disk, so two prompt passes
        # never sit beside the pair at once.
        a = ref_step(x)
        dtype, a = a.dtype, _to_disk(a)
        mx.clear_cache()
        b = step(x)
        assert (b.shape, b.dtype) == (a.shape, dtype), where
        for piece, bits in _pieces(b):
            assert np.array_equal(a[:, piece], bits), where
        del b
        pos += n
