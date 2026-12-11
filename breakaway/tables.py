"""Big, rarely-read tables kept on the CPU side, backed by the checkpoint file.

Some models carry tables far larger than the rows any one token reads (Qwen4's
n-gram embeddings: 11.5 GB, of which a token reads 16 rows of ~70 bytes). Loaded
like other weights they take that much RAM. Mapped instead:

- the array is the checkpoint file itself: a read-only memory map wrapped without a
  copy (mx.from_dlpack). Wrapping it as a Metal buffer reads most of its pages in
  (measured: 7.6 of 11.5 GB), so map_tensor drops them again right away
  (msync(MS_INVALIDATE); safe for a clean read-only mapping). After that only the
  pages tokens touch are read in, as the file's page cache: not wired, not
  process memory, and droppable. Left in place, those 7.6 GB of just-read pages
  were kept by the kernel over other processes' memory: loaded next to another
  31 GB model, the system swapped 4 GB within seconds.
- under moderate pressure the kernel still prefers to keep recently-read pages and
  swap colder memory, so a long run that touches most rows keeps most of the
  table cached until something needs the memory (with another process holding
  15 GB, resident table pages fell from 3.0 to 0.5 GB and decode was unchanged).
- rows are gathered inside the step's graph on MLX's CPU stream, so the step stays
  one compiled graph and the next step can still be queued before this one ends.
  Gathering 16 rows from 11.5 GB on the CPU measured faster than on the GPU
  (69-70 vs 64-66 tok/s decode), with bit-identical output.

A model package marks its host tables (`is_host_tensor(name)`) and reads them with
`QEmbedding(host=True)`; the loader maps them (breakaway.load).
"""

import ctypes
import json
import mmap
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

# safetensors dtype -> (numpy dtype to map with, MLX dtype to view as)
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


def map_tensor(entry: dict) -> mx.array:
    """The tensor as an MLX array over a read-only memory map of the file (no copy).
    Read it only on the CPU stream (mx.take(..., stream=mx.cpu))."""
    if entry["dtype"] not in _DTYPES:
        raise ValueError(f"cannot map dtype {entry['dtype']}")
    np_dtype, mx_dtype = _DTYPES[entry["dtype"]]
    mm = np.memmap(entry["file"], dtype=np_dtype, mode="r", offset=entry["offset"], shape=entry["shape"])
    a = mx.from_dlpack(mm)
    _drop_cached_pages(mm)
    if a.dtype != mx_dtype:
        a = a.view(mx_dtype)
    return a


_MS_INVALIDATE = 2  # same value on macOS and Linux


def _drop_cached_pages(mm: np.memmap) -> None:
    """Ask the OS to drop the cached pages of a read-only file mapping; they are read
    again on next use. Best effort: a failure only means they stay cached."""
    start = mm.ctypes.data - mm.ctypes.data % mmap.PAGESIZE
    size = mm.ctypes.data + mm.nbytes - start
    try:
        ctypes.CDLL(None).msync(ctypes.c_void_p(start), ctypes.c_size_t(size), _MS_INVALIDATE)
    except (OSError, AttributeError):
        pass


def drop_cached(entry: dict) -> None:
    """Drop a checkpoint tensor's file pages from the OS cache (after its bytes have
    been copied into memory, they are a second copy nobody reads)."""
    nbytes = int(np.prod(entry["shape"], dtype=np.int64)) * mx.zeros((), _DTYPES[entry["dtype"]][1]).itemsize
    if nbytes:
        _drop_cached_pages(np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=(nbytes,)))
