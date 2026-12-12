import sys

import pytest
from mlx.utils import tree_flatten

from breakaway.load import load
from breakaway.models.qwen4 import check_layout


# These tests make a file's pages cold with drop_cached (msync MS_INVALIDATE). That
# drops them from the OS cache on macOS; Linux keeps its page cache, so there is no
# cold table to observe.
_EVICTS = pytest.mark.skipif(sys.platform != "darwin", reason="msync(MS_INVALIDATE) evicts file pages only on macOS")


def test_strict_load(qwen4_path):
    model = load(qwen4_path, lazy=True)  # names and shapes only: a second 20 GB copy next to the pair swaps
    params = dict(tree_flatten(model.parameters()))
    assert len(params) == 2271


@pytest.mark.parametrize("name", [
    "model.language_model.layers.3.self_attn.q_norm.weight",
    "language_model.model.layers.3.self_attn.q_norm.weight",
    "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
])
def test_refuses_offset_norm_layouts(name):
    with pytest.raises(ValueError, match="unsupported checkpoint layout"):
        check_layout([name])


def test_accepts_mlx_text_layout():
    check_layout(["model.layers.3.self_attn.q_norm.weight", "lm_head.weight"])


def test_unknown_model_type_is_refused(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "not_a_model"}')
    with pytest.raises(ValueError, match="unsupported model_type 'not_a_model'"):
        load(tmp_path)


def test_model_type_picks_the_package(qwen4_path):
    from breakaway.models import package_for

    assert package_for(qwen4_path).__name__ == "breakaway.models.qwen4"





def test_mapped_host_tables_match_in_memory(pair, qwen4_path):
    """The default load maps host tables from the file (breakaway.tables); the test
    pair keeps them in memory, and nothing else differs between the two. So: every
    table, mapped, gives the same rows as in memory, through the model's own CPU
    gather (first, last and 4,096 spread rows), bit for bit. One shard at a time: a
    whole mapped second instance next to the 31 GB pair pushed the machine into swap."""
    import gc

    import mlx.core as mx

    from breakaway.models.qwen4 import is_host_tensor
    from breakaway.tables import drop_cached, map_tensor, safetensors_index, take_rows

    _, ours, _ = pair
    in_memory = dict(tree_flatten(ours.parameters()))
    index = safetensors_index(qwen4_path)
    names = [n for n in index if is_host_tensor(n)]
    assert len(names) == 48
    for name in names:
        mapped = map_tensor(index[name])
        n = mapped.shape[0]
        rows = mx.concatenate([mx.array([0, n - 1]), mx.random.randint(0, n, (4096,), key=mx.random.key(len(name)))])
        a = take_rows(mapped, rows, in_memory[name].dtype)
        b = mx.take(in_memory[name], rows, axis=0, stream=mx.cpu)
        assert mx.array_equal(a, b).item(), name
        del mapped, a, b
        drop_cached(index[name])  # the rows read in are file cache the kernel would keep over the pair
        gc.collect()


@_EVICTS
def test_reading_in_keeps_the_mapped_tables_cached(tmp_path):
    """read_in drops each copied weight's file pages (a second copy nobody reads),
    but not a mapped table's: those pages are what the table's rows are read from.
    Dropping them started every load with the tables cold (prompt passes read rows
    from disk, about half speed). Tensors of a few MB; residency by mincore."""
    import ctypes
    import mmap

    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    from breakaway.load import read_in
    from breakaway.tables import map_tensor, safetensors_index

    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), {"copied": mx.ones((1024, 1024)), "table": mx.ones((1024, 1024))})
    index = safetensors_index(tmp_path)

    def resident(name):
        e, page = index[name], mmap.PAGESIZE
        mm = np.memmap(e["file"], dtype=np.uint8, mode="r", offset=e["offset"], shape=(4 << 20,))
        start = mm.ctypes.data - mm.ctypes.data % page
        n = (mm.ctypes.data + mm.nbytes - start + page - 1) // page
        vec = (ctypes.c_char * n)()
        ctypes.CDLL(None).mincore(ctypes.c_void_p(start), ctypes.c_size_t(n * page), vec)
        return sum(b[0] & 1 for b in vec) / n

    model = nn.Module()
    model.copied = mx.load(str(path))["copied"]
    model.table = map_tensor(index["table"])
    path.read_bytes()  # the file's pages in the OS cache, as an earlier run leaves them
    assert resident("table") == 1.0 and resident("copied") == 1.0
    read_in(model, tmp_path, mapped={"table"})
    assert resident("table") > 0.99  # the page it shares with "copied" goes with that
    assert resident("copied") < 0.1


@_EVICTS
def test_read_ahead_brings_evicted_tables_back(tmp_path):
    """After a reboot or an eviction a mapped table is cold; read_ahead reads it
    into the OS cache on a background thread, and skips what memory can't take."""
    import ctypes
    import mmap

    import mlx.core as mx
    import numpy as np

    from breakaway.tables import drop_cached, read_ahead, safetensors_index

    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"a": mx.ones((1024, 1024)), "b": mx.ones((1024, 1024))})
    index = safetensors_index(tmp_path)

    def resident(e):
        mm = np.memmap(e["file"], dtype=np.uint8, mode="r", offset=e["offset"], shape=(4 << 20,))
        start = mm.ctypes.data - mm.ctypes.data % mmap.PAGESIZE
        n = (mm.ctypes.data + mm.nbytes - start + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        vec = (ctypes.c_char * n)()
        ctypes.CDLL(None).mincore(ctypes.c_void_p(start), ctypes.c_size_t(n * mmap.PAGESIZE), vec)
        return sum(b[0] & 1 for b in vec) / n

    for e in index.values():
        drop_cached(e)
    assert resident(index["a"]) < 0.1 and resident(index["b"]) < 0.1
    read_ahead([index["a"], index["b"]], enough_memory=lambda nbytes: nbytes < 0).join()
    assert resident(index["a"]) < 0.1  # no memory to spare: skipped
    read_ahead([index["a"]]).join()
    assert resident(index["a"]) > 0.99 and resident(index["b"]) < 0.1
