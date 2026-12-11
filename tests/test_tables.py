"""Host tables (breakaway.tables) on a small hand-written safetensors file: the mapped
arrays must equal what mx.load reads, bit for bit. No checkpoint needed."""

import json
import struct

import mlx.core as mx
import numpy as np
import pytest

from breakaway.tables import map_tensor, safetensors_index


def _write_safetensors(path, tensors):
    """tensors: name -> (safetensors dtype, numpy array). Written back to back in
    order, so a tensor's offset is whatever its predecessors' sizes add up to."""
    header, blobs, offset = {}, [], 0
    for name, (dtype, a) in tensors.items():
        raw = a.tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)  # the header length is a multiple of 8, as writers do
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    rng = np.random.default_rng(0)
    d = tmp_path_factory.mktemp("ckpt")
    _write_safetensors(d / "model-00001-of-00002.safetensors", {
        "odd": ("U8", rng.integers(0, 255, 3, dtype=np.uint8)),  # 3 bytes: what follows is misaligned
        "table.weight": ("U32", rng.integers(0, 2**32, (1001, 16), dtype=np.uint32)),
        "table.scales": ("BF16", rng.integers(0, 2**16, (1001, 2), dtype=np.uint16)),
    })
    _write_safetensors(d / "model-00002-of-00002.safetensors", {
        "pad": ("U8", rng.integers(0, 255, 5, dtype=np.uint8)),
        "other.biases": ("BF16", rng.integers(0, 2**16, (513, 2), dtype=np.uint16)),
        "other.weight": ("U32", rng.integers(0, 2**32, (513, 4), dtype=np.uint32)),
    })
    return d


def test_offsets_include_odd_ones(checkpoint):
    index = safetensors_index(checkpoint)
    assert any(e["offset"] % 4 for e in index.values()), "the test should cover misaligned tensors"


@pytest.mark.parametrize("name", ["table.weight", "table.scales", "other.biases", "other.weight"])
def test_mapped_equals_loaded(checkpoint, name):
    entry = safetensors_index(checkpoint)[name]
    loaded = mx.load(str(entry["file"]))[name]
    mapped = map_tensor(entry)
    assert mapped.dtype == loaded.dtype and mapped.shape == loaded.shape
    bits = lambda a: a.view(mx.uint16) if a.dtype == mx.bfloat16 else a  # noqa: E731
    assert mx.array_equal(bits(mapped), bits(loaded)).item()
    rows = mx.array([0, 1, 7, mapped.shape[0] - 1, 3, 3])
    gathered = mx.take(mapped, rows, axis=0, stream=mx.cpu)
    assert mx.array_equal(bits(gathered), bits(mx.take(loaded, rows, axis=0))).item()


def test_unsupported_dtype_is_refused(checkpoint):
    entry = dict(safetensors_index(checkpoint)["table.weight"], dtype="F8_E4M3")
    with pytest.raises(ValueError, match="cannot map dtype"):
        map_tensor(entry)
