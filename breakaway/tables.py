"""Large, rarely read tables, mapped from the checkpoint file and gathered on the CPU stream."""

import ctypes
import json
import mmap
import os
import struct
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np

_DTYPES = {
    "U32": (np.uint32, mx.uint32),
    "I32": (np.int32, mx.int32),
    "U8": (np.uint8, mx.uint8),
    "F32": (np.float32, mx.float32),
    "F16": (np.float16, mx.float16),
    "BF16": (np.uint16, mx.bfloat16),  # numpy has no bfloat16: map the bits, view in MLX
}


def safetensors_index(path: Path) -> dict[str, dict]:
    """Every tensor in a checkpoint directory: file, dtype, shape and byte offset."""
    index = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        with open(file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, _ = info["data_offsets"]
            index[name] = {"file": file, "dtype": info["dtype"], "shape": tuple(info["shape"]), "offset": 8 + n + start}
    return index


def table_dtype(entry: dict) -> mx.Dtype:
    if entry["dtype"] not in _DTYPES:
        raise ValueError(f"cannot map dtype {entry['dtype']}")
    return _DTYPES[entry["dtype"]][1]


def map_tensor(entry: dict) -> mx.array:
    """The tensor's bytes as uint8 rows over a read-only memory map; MLX copies pointers unaligned to the dtype."""
    itemsize = mx.zeros((), table_dtype(entry)).itemsize
    *rows, cols = entry["shape"]
    mm = np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=(*rows, cols * itemsize))
    return mx.from_dlpack(mm)


def take_rows(table: mx.array, ids: mx.array, dtype: mx.Dtype) -> mx.array:
    """Rows `ids` of a mapped byte table or an ordinary array, as `dtype`, gathered on the CPU stream."""
    rows = mx.take(table, ids, axis=0, stream=mx.cpu)
    return rows.view(dtype, stream=mx.cpu) if rows.dtype != dtype else rows


_MS_INVALIDATE = 2  # same value on macOS and Linux


def mapped_shape(entry: dict) -> tuple:
    *rows, cols = entry["shape"]
    return (*rows, cols * mx.zeros((), table_dtype(entry)).itemsize)


def _drop_cached_pages(mm: np.memmap) -> None:
    start = mm.ctypes.data - mm.ctypes.data % mmap.PAGESIZE
    size = mm.ctypes.data + mm.nbytes - start
    try:
        ctypes.CDLL(None).msync(ctypes.c_void_p(start), ctypes.c_size_t(size), _MS_INVALIDATE)
    except (OSError, AttributeError):
        pass


def drop_cached(entry: dict) -> None:
    """Drop a tensor's file pages from the OS cache once its bytes are in memory (macOS only)."""
    nbytes = int(np.prod(entry["shape"], dtype=np.int64)) * mx.zeros((), _DTYPES[entry["dtype"]][1]).itemsize
    if nbytes:
        _drop_cached_pages(np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=(nbytes,)))


def read_ahead(entries: list[dict], enough_memory=lambda nbytes: True, block: int = 16 << 20) -> threading.Thread:
    """Read tensors into the OS page cache on a daemon thread, skipping any where not enough_memory(nbytes)."""

    def run():
        buf = bytearray(block)
        view = memoryview(buf)
        for e in entries:
            nbytes = int(np.prod(e["shape"], dtype=np.int64)) * mx.zeros((), _DTYPES[e["dtype"]][1]).itemsize
            if not enough_memory(nbytes):
                continue
            try:
                fd = os.open(e["file"], os.O_RDONLY)
            except OSError:
                continue
            try:
                done = 0
                while done < nbytes:
                    n = os.preadv(fd, [view[: min(block, nbytes - done)]], e["offset"] + done)
                    if n <= 0:
                        break
                    done += n
            except OSError:
                pass
            finally:
                os.close(fd)

    t = threading.Thread(target=run, name="read_ahead", daemon=True)
    t.start()
    return t
