"""Host tables (breakaway.tables) on a small safetensors file the test builds: the mapped
arrays must equal what mx.load reads, bit for bit. No checkpoint needed."""

import gc
import json
import os
import struct
import sys

import mlx.core as mx
import numpy as np
import pytest

from breakaway.tables import map_tensor, mapped_shape, safetensors_index, table_dtype, take_rows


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
    _write_safetensors(
        d / "model-00001-of-00002.safetensors",
        {
            "odd": ("U8", rng.integers(0, 255, 3, dtype=np.uint8)),  # 3 bytes: what follows is misaligned
            "table.weight": ("U32", rng.integers(0, 2**32, (1001, 16), dtype=np.uint32)),
            "table.scales": ("BF16", rng.integers(0, 2**16, (1001, 2), dtype=np.uint16)),
        },
    )
    _write_safetensors(
        d / "model-00002-of-00002.safetensors",
        {
            "pad": ("U8", rng.integers(0, 255, 5, dtype=np.uint8)),
            "other.biases": ("BF16", rng.integers(0, 2**16, (513, 2), dtype=np.uint16)),
            "other.weight": ("U32", rng.integers(0, 2**32, (513, 4), dtype=np.uint32)),
        },
    )
    return d


def test_offsets_include_odd_ones(checkpoint):
    index = safetensors_index(checkpoint)
    assert any(e["offset"] % 4 for e in index.values()), "the test should cover misaligned tensors"


@pytest.mark.parametrize("name", ["table.weight", "table.scales", "other.biases", "other.weight"])
def test_mapped_equals_loaded(checkpoint, name):
    entry = safetensors_index(checkpoint)[name]
    loaded = mx.load(str(entry["file"]))[name]
    mapped = map_tensor(entry)
    assert mapped.dtype == mx.uint8 and mapped.shape == mapped_shape(entry)
    assert mx.array_equal(mapped, loaded.view(mx.uint8)).item()
    rows = mx.array([0, 1, 7, mapped.shape[0] - 1, 3, 3])
    gathered = take_rows(mapped, rows, table_dtype(entry))
    assert gathered.dtype == loaded.dtype
    bits = lambda a: a.view(mx.uint16) if a.dtype == mx.bfloat16 else a
    assert mx.array_equal(bits(gathered), bits(mx.take(loaded, rows, axis=0))).item()


def test_unsupported_dtype_is_refused(checkpoint):
    entry = dict(safetensors_index(checkpoint)["table.weight"], dtype="F8_E4M3")
    with pytest.raises(ValueError, match="cannot map dtype"):
        map_tensor(entry)


def _process_memory() -> int:
    """Bytes of this process's own (anonymous) memory: what a copy would add and a
    file mapping does not."""
    if sys.platform == "darwin":
        import ctypes

        class RUsage(ctypes.Structure):  # rusage_info_v4: ri_phys_footprint is field 7 after the uuid
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]

        r = RUsage()
        ctypes.CDLL("libc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(r))
        return r.f7
    for line in open("/proc/self/status"):
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) * 1024
    pytest.skip("no way to read process memory here")


@pytest.mark.skipif(not mx.metal.is_available(), reason="MLX wraps memory without a copy only on Metal")
def test_wrapping_never_copies(tmp_path):
    """A table at a misaligned offset (most are, in real checkpoints) is wrapped in
    place: process memory does not grow by its size. (On Linux, MLX's CPU build
    copies any wrapped array: measured in CI, 64 MB for 64 MB.)"""
    rows, cols = 4096, 4096  # 64 MB of uint32
    data = np.random.default_rng(1).integers(0, 2**32, (rows, cols), dtype=np.uint32)
    _write_safetensors(tmp_path / "model.safetensors", {"odd": ("U8", np.zeros(3, np.uint8)), "t": ("U32", data)})
    entry = safetensors_index(tmp_path)["t"]
    assert entry["offset"] % 4, "the tensor must be misaligned for its dtype"
    del data
    gc.collect()
    before = _process_memory()
    mapped = map_tensor(entry)
    mx.eval(mapped)
    grown = _process_memory() - before
    assert grown < 8 * 1024**2, f"wrapping grew process memory by {grown / 1024**2:.0f} MB (table: 64 MB)"
    first = take_rows(mapped, mx.array([0, rows - 1]), mx.uint32)
    expected = np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=(rows, cols * 4))
    assert np.array_equal(np.array(first.view(mx.uint8)), expected[[0, rows - 1]])
