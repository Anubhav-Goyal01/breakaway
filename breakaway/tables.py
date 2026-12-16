"""Large, rarely read tables, mapped from the checkpoint file and gathered on the CPU stream."""

import ctypes
import json
import mmap
import os
import queue
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

DTYPES = {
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
    if entry["dtype"] not in DTYPES:
        raise ValueError(f"cannot map dtype {entry['dtype']}")
    return DTYPES[entry["dtype"]][1]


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
    nbytes = int(np.prod(entry["shape"], dtype=np.int64)) * mx.zeros((), DTYPES[entry["dtype"]][1]).itemsize
    if nbytes:
        _drop_cached_pages(np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=(nbytes,)))


def read_ahead(entries: list[dict], enough_memory=lambda nbytes: True, block: int = 16 << 20) -> threading.Thread:
    """Read tensors into the OS page cache on a daemon thread, skipping any where not enough_memory(nbytes)."""

    def run():
        buf = bytearray(block)
        view = memoryview(buf)
        for e in entries:
            nbytes = int(np.prod(e["shape"], dtype=np.int64)) * mx.zeros((), DTYPES[e["dtype"]][1]).itemsize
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


# Reads many pages at once so the SSD's queue stays full; more threads stopped reading faster.
_READ_TASKS = 32
_READERS = ThreadPoolExecutor(_READ_TASKS, thread_name_prefix="table-pages")
_READ_CAP = 1 << 20


class PageReader:
    """Reads the file pages a row gather will touch, many at once, so the copy that follows finds them in
    memory instead of faulting them in one at a time. Remembers the pages it has read."""

    MIN_ROWS = 9  # a decode step's few rows fault in about as fast as a round of reads
    SLOW_COPY = 20e-6  # seconds per gathered position: many times a warm copy, far under a faulting one

    def __init__(self, maps: list[tuple[np.memmap, int]]):
        """maps: (rows x row-bytes map, the table column its rows come from), in any order."""
        page = mmap.PAGESIZE
        self._maps = []
        for mm, column in maps:
            if mm.shape[1] > page:
                raise ValueError(f"rows of {mm.shape[1]} bytes span more than the first and last page read")
            first = mm.offset // page
            last = (mm.offset + mm.size - 1) // page
            self._maps.append((mm.filename, mm.offset, mm.shape[1], column, first, np.zeros(last - first + 1, bool)))
        self._ahead: queue.SimpleQueue = queue.SimpleQueue()
        self._generation = 0
        self._thread = None
        self._reading_ahead = False

    def copied(self, positions: int, seconds: float) -> None:
        """After copying `positions` rows from each table: a slow copy means pages read earlier have been evicted
        since, and as rows are scattered most others have too, so forget every page read. Not while reading
        ahead: a copy then waits on pages still being read, and forgetting them would read them all again."""
        if positions >= 64 and seconds > positions * self.SLOW_COPY and not self._reading_ahead:
            for *_, seen in self._maps:
                seen[:] = False

    def read_ahead(self, blocks, cancel=None) -> None:
        """read() each of `blocks` (an iterable of row arrays, consumed on a background thread) in order. A later
        call, or `cancel` being set, drops the blocks not yet read."""
        self._generation += 1
        if self._thread is None:
            self._thread = threading.Thread(target=self._read_queued, name="table-pages-ahead", daemon=True)
            self._thread.start()
        self._ahead.put((self._generation, blocks, cancel))

    def _read_queued(self) -> None:
        reported = False
        while True:
            generation, blocks, cancel = self._ahead.get()
            self._reading_ahead = True
            try:
                for rows in blocks:
                    if generation != self._generation or (cancel is not None and cancel.is_set()):
                        break
                    self.read(rows)
            except Exception as e:  # noqa: BLE001 - the gathers read what this missed; the next request still gets read ahead
                if not reported:
                    print(
                        f"breakaway: reading table pages ahead failed: {type(e).__name__}: {e}",
                        file=sys.stderr,
                        flush=True,
                    )
                    reported = True
            finally:
                self._reading_ahead = False

    def read(self, rows: np.ndarray) -> None:
        """Bring in every page holding the rows `rows` (..., tables) names that no earlier call read."""
        if rows[..., 0].size < self.MIN_ROWS:
            return
        page, runs = mmap.PAGESIZE, []
        for path, offset, width, column, first, seen in self._maps:
            start = offset + rows[..., column].reshape(-1) * width
            pages = np.concatenate([start // page, (start + width - 1) // page]) - first
            pages = np.unique(pages[~seen[pages]])
            if not pages.size:
                continue
            seen[pages] = True
            cut = np.flatnonzero(np.diff(pages) != 1) + 1
            starts, sizes = pages[np.r_[0, cut]] + first, np.diff(np.r_[0, cut, pages.size])
            for start, size in zip(starts.tolist(), sizes.tolist()):
                for a in range(0, size, _READ_CAP // page):
                    runs.append((path, (start + a) * page, min(size - a, _READ_CAP // page) * page))
        if runs:
            fds = {path: os.open(path, os.O_RDONLY) for path in {r[0] for r in runs}}

            def read_share(i):
                # A failed read only leaves its pages to fault in during the copy.
                for path, offset, n in runs[i::_READ_TASKS]:
                    _pread_quietly(fds[path], n, offset)

            try:
                list(_READERS.map(read_share, range(min(_READ_TASKS, len(runs)))))
            finally:
                for fd in fds.values():
                    os.close(fd)


def _pread_quietly(fd: int, n: int, offset: int) -> None:
    try:
        os.pread(fd, n, offset)
    except OSError:
        pass
