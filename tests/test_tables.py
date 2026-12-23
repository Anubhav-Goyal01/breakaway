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

from breakaway import tables
from breakaway.tables import PageReader, map_tensor, mapped_shape, safetensors_index, table_dtype, take_rows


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
    """A table at a misaligned offset, as most are in real checkpoints, is wrapped in place.
    Process memory must not grow by its size, or each table would cost a second copy."""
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


def test_page_reader_reads_each_needed_page_once(tmp_path, monkeypatch):
    """A gather's pages are read before its copy, rows that straddle a page included; pages read once
    are not read again, and decode-sized gathers read nothing."""
    import mmap

    page = mmap.PAGESIZE
    path = tmp_path / "t.bin"
    path.write_bytes(np.random.default_rng(0).integers(0, 256, 3 + 64 * 4096 + 4 * 4096, dtype=np.uint8).tobytes())
    wide = np.memmap(path, dtype=np.uint8, mode="r", offset=3, shape=(4096, 64))
    narrow = np.memmap(path, dtype=np.uint8, mode="r", offset=3 + 64 * 4096, shape=(4096, 4))
    reads = []
    monkeypatch.setattr(tables, "_pread_quietly", lambda fd, n, off: reads.append((off, n)))
    reader = PageReader([(wide, 0), (narrow, 1)])

    def pages_read():
        got = {(off + k) // page for off, n in reads for k in range(0, n, page)}
        reads.clear()
        return got

    def pages_of(mm, r):
        start = mm.offset + r * mm.shape[1]
        return {int(p) for p in np.concatenate([start // page, (start + mm.shape[1] - 1) // page])}

    straddler = (page - 3) // 64  # its 64 bytes cross the first page boundary
    rows = np.array([[0, 7], [straddler, 9], [1000, 4000], [3000, 11], [5, 4095], [6, 2], [7, 3], [8, 1], [9, 0]])
    reader.read(rows[None])
    assert pages_read() == pages_of(wide, rows[:, 0]) | pages_of(narrow, rows[:, 1])
    assert len(pages_of(wide, np.array([straddler]))) == 2
    reader.read(rows[None])
    assert pages_read() == set()
    reader.read(rows[None, :8] + 1)  # fewer rows than a prompt gather: left to the copy
    assert pages_read() == set()
    more = np.concatenate([rows, [[4095, 1500]]])
    reader.read(more[None])
    assert pages_read() == pages_of(wide, np.array([4095])) - pages_of(wide, rows[:, 0]) | (
        pages_of(narrow, np.array([1500])) - pages_of(narrow, rows[:, 1])
    )
    with pytest.raises(ValueError, match="span more"):
        PageReader([(np.memmap(path, dtype=np.uint8, mode="r", shape=(2, page + 1)), 0)])


def test_a_decode_steps_rows_are_read_whole_every_time_when_asked(tmp_path, monkeypatch):
    """Every byte of each row, so a row that straddles two pages brings in both; again on the next call, since
    the pages may have been evicted."""
    path = tmp_path / "t.bin"
    path.write_bytes(bytes(3 + 64 * 4096 + 4 * 4096))
    wide = np.memmap(path, dtype=np.uint8, mode="r", offset=3, shape=(4096, 64))
    narrow = np.memmap(path, dtype=np.uint8, mode="r", offset=3 + 64 * 4096, shape=(4096, 4))
    reads = []
    monkeypatch.setattr(tables, "_pread_quietly", lambda fd, n, off: reads.append((off, n)))
    reader = PageReader([(wide, 0), (narrow, 1)])
    reader.reads_few = True
    for _ in range(2):
        reads.clear()
        reader.read(np.array([[[255, 7]]]))
        assert sorted(reads) == [(3 + 255 * 64, 64), (3 + 64 * 4096 + 7 * 4, 4)]


def test_page_reads_ahead_drop_stale_blocks(tmp_path, monkeypatch):
    """Blocks queued for reading ahead are read in order on one thread; a newer request, or the
    request's cancel event, drops the ones not yet read."""
    import threading

    path = tmp_path / "t.bin"
    path.write_bytes(bytes(64 * 64))
    reader = PageReader([(np.memmap(path, dtype=np.uint8, mode="r", shape=(64, 64)), 0)])
    done, started, release = [], threading.Event(), threading.Event()

    def read(rows):
        done.append(int(rows[0, 0]))
        if rows[0, 0] in (1, 10):  # hold the first block of each request until the test moves on
            started.set()
            release.wait()
            release.clear()

    monkeypatch.setattr(reader, "read", read)
    block = lambda k: np.array([[k]])  # noqa: E731
    reader.read_ahead(lambda: [block(1), block(2), block(3)])
    started.wait()
    started.clear()
    reader.read_ahead(lambda: [block(4), block(5)])
    release.set()
    cancel = threading.Event()
    while 5 not in done:
        threading.Event().wait(0.001)
    reader.read_ahead(lambda: [block(10), block(11)], cancel)
    started.wait()
    cancel.set()
    release.set()
    reader.read_ahead(lambda: [block(20)])
    while 20 not in done:
        threading.Event().wait(0.001)
    assert done == [1, 4, 5, 10, 20]


def test_page_reads_ahead_survive_a_failed_request(tmp_path, monkeypatch, capfd):
    """A request whose blocks raise loses its remaining blocks, is reported once, and the next request is
    still read ahead."""
    import threading

    path = tmp_path / "t.bin"
    path.write_bytes(bytes(64 * 64))
    reader = PageReader([(np.memmap(path, dtype=np.uint8, mode="r", shape=(64, 64)), 0)])
    done = []
    monkeypatch.setattr(reader, "read", lambda rows: done.append(int(rows[0, 0])))

    def failing(k):
        yield np.array([[k]])
        raise RuntimeError("bad rows")

    for k, blocks in ((1, lambda: failing(1)), (2, lambda: failing(2)), (3, lambda: [np.array([[3]])])):
        reader.read_ahead(blocks)  # one at a time: a queued request is dropped once a newer one arrives
        while k not in done:
            threading.Event().wait(0.001)
    assert done == [1, 2, 3] and capfd.readouterr().err.count("reading table pages ahead failed") == 1


def test_slow_copy_forgets_every_page_read(tmp_path, monkeypatch):
    """A copy far slower than a warm one means pages were evicted after being read: every map's pages
    are read again by the next gather. A warm-speed copy, or a short one, changes nothing."""
    path = tmp_path / "t.bin"
    path.write_bytes(bytes(64 * 4096 + 4 * 4096))
    wide = np.memmap(path, dtype=np.uint8, mode="r", shape=(4096, 64))
    narrow = np.memmap(path, dtype=np.uint8, mode="r", offset=64 * 4096, shape=(4096, 4))
    reads = []
    monkeypatch.setattr(tables, "_pread_quietly", lambda fd, n, off: reads.append(off))
    reader = PageReader([(wide, 0), (narrow, 1)])
    rows = np.stack([np.arange(0, 4096, 32), np.arange(0, 4096, 32)], axis=-1)[None]
    reader.read(rows)
    first = sorted(reads)
    for positions, seconds in ((128, 128 * PageReader.SLOW_COPY / 2), (32, 1.0)):
        reads.clear()
        reader.copied(positions, seconds)
        reader.read(rows)
        assert reads == []
    reader.copied(128, 128 * PageReader.SLOW_COPY * 2)
    reader.read(rows)
    assert sorted(reads) == first


def test_copies_waiting_on_reads_ahead_forget_nothing(tmp_path, monkeypatch):
    """A slow copy while a request is still being read ahead is waiting on those reads, not on evicted pages:
    nothing is forgotten. Once the request's reads are done, a slow copy forgets them again."""
    import threading

    path = tmp_path / "t.bin"
    path.write_bytes(bytes(64 * 4096))
    reader = PageReader([(np.memmap(path, dtype=np.uint8, mode="r", shape=(4096, 64)), 0)])
    reads = []
    monkeypatch.setattr(tables, "_pread_quietly", lambda fd, n, off: reads.append(off))
    rows = np.arange(0, 4096, 32)[:, None]
    go = threading.Event()

    def blocks():
        yield rows
        go.wait()

    reader.read_ahead(blocks)
    while not reads:
        threading.Event().wait(0.001)
    reader.copied(128, 1.0)
    reads.clear()
    reader.read(rows)
    assert reads == []
    go.set()
    while reader._reading_ahead:
        threading.Event().wait(0.001)
    reader.copied(128, 1.0)
    reader.read(rows)
    assert reads


def test_a_slow_copy_reads_the_request_ahead_again(tmp_path, monkeypatch):
    """Pages evicted mid-session are read ahead again, from the request's first block, unless it was cancelled."""
    import threading

    path = tmp_path / "t.bin"
    path.write_bytes(bytes(64 * 4096))
    reader = PageReader([(np.memmap(path, dtype=np.uint8, mode="r", shape=(4096, 64)), 0)])
    reads = []
    monkeypatch.setattr(tables, "_pread_quietly", lambda fd, n, off: reads.append(off))
    rows = np.arange(0, 4096, 32)[:, None]

    def settle():
        while not reads or reader._reading_ahead:
            threading.Event().wait(0.001)
        threading.Event().wait(0.01)

    cancel = threading.Event()
    reader.read_ahead(lambda: [rows], cancel)
    settle()
    first = sorted(reads)
    reads.clear()
    reader.copied(128, 1.0)
    settle()
    assert sorted(reads) == first
    reads.clear()
    cancel.set()
    reader.copied(128, 1.0)
    threading.Event().wait(0.05)
    assert reads == []
