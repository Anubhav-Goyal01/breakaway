"""Big, rarely-read tables kept on the CPU side, backed by the checkpoint file.

Some models carry tables far larger than the rows any one token reads (Qwen4's
n-gram embeddings: 11.5 GB, of which a token reads 16 rows of ~70 bytes). Loaded
like other weights they take that much RAM. Mapped instead:

- the array is the checkpoint file itself: a read-only memory map wrapped without a
  copy (mx.from_dlpack). It is wrapped as raw bytes, (rows, row_bytes) uint8: MLX
  wraps a pointer without copying only if it is a multiple of the element size,
  and safetensors offsets often are not (in Qwen4's checkpoint, 25 of the 48 table
  tensors; wrapped as their own dtype those were silently copied, 7.3 GB). Rows
  are viewed as the table's dtype after they are gathered (`take_rows`). (MLX wraps
  without a copy on Metal only; its Linux CPU build copies.) Only the
  pages tokens touch are read in, as the file's page cache: not wired, not process
  memory, and droppable.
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
import os
import struct
import threading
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


def table_dtype(entry: dict) -> mx.Dtype:
    """The MLX dtype a checkpoint tensor holds."""
    if entry["dtype"] not in _DTYPES:
        raise ValueError(f"cannot map dtype {entry['dtype']}")
    return _DTYPES[entry["dtype"]][1]


def map_tensor(entry: dict) -> mx.array:
    """The tensor's bytes, (*shape[:-1], shape[-1] * itemsize) uint8, over a read-only
    memory map of the file. No copy at any offset: a uint8 pointer is always aligned.
    Gather rows with take_rows."""
    itemsize = mx.zeros((), table_dtype(entry)).itemsize
    *rows, cols = entry["shape"]
    mm = np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=(*rows, cols * itemsize))
    return mx.from_dlpack(mm)


def take_rows(table: mx.array, ids: mx.array, dtype: mx.Dtype) -> mx.array:
    """Rows `ids` of a table, as `dtype`, gathered on the CPU stream. The table is
    either a mapped byte table (map_tensor) or an ordinary array of `dtype`."""
    rows = mx.take(table, ids, axis=0, stream=mx.cpu)
    return rows.view(dtype, stream=mx.cpu) if rows.dtype != dtype else rows


_MS_INVALIDATE = 2  # same value on macOS and Linux


def mapped_shape(entry: dict) -> tuple:
    """The shape map_tensor gives a tensor."""
    *rows, cols = entry["shape"]
    return (*rows, cols * mx.zeros((), table_dtype(entry)).itemsize)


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
    been copied into memory, they are a second copy nobody reads). macOS drops them;
    Linux keeps its page cache and reclaims it under pressure on its own."""
    nbytes = int(np.prod(entry["shape"], dtype=np.int64)) * mx.zeros((), _DTYPES[entry["dtype"]][1]).itemsize
    if nbytes:
        _drop_cached_pages(np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=(nbytes,)))


def read_ahead(entries: list[dict], enough_memory=lambda nbytes: True, block: int = 16 << 20) -> threading.Thread:
    """Read these tensors' bytes from their files on a background thread, so their
    pages are in the OS cache before rows are gathered from them. After a reboot or
    an eviction the cache is cold, and a prompt pass that gathers rows from a cold
    table reads them from disk one page at a time, at about half speed. pread holds
    no Python lock, so loading and the first forward calls go on meanwhile.
    Best effort: a table is skipped unless enough_memory(its bytes), so reading
    ahead never pushes the machine toward swap (the pages are clean file cache,
    dropped first under pressure). Returns the started thread (daemon)."""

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
