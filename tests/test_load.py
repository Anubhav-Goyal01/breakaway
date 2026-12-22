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
    model = load(qwen4_path, lazy=True)  # names and shapes only: no second copy of the weights
    params = dict(tree_flatten(model.parameters()))
    assert len(params) == 2271


def test_loading_never_copies_the_host_tables(qwen4_path):
    """The n-gram tables are served from file maps, so loading must not copy them into MLX memory
    first: that transient peak alone pushes a 24 or 32 GB Mac into swap at startup."""
    import mlx.core as mx

    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    model = load(qwen4_path)
    assert model.gathers_on_host
    in_use = mx.get_active_memory() - base
    peak = mx.get_peak_memory() - base
    assert peak <= in_use + 1e9, f"load peak {peak / 1e9:.2f} GB against {in_use / 1e9:.2f} GB in use"


def test_detached_tables_are_checked_against_the_model(qwen4_path, tmp_path):
    """Detached n-gram tables skip the strict load, so detaching itself must refuse a table of the wrong shape
    (say, quantized to other bits than config.json says) and name a missing one."""
    import mlx.core as mx

    from breakaway.models import package_for

    package = package_for(qwen4_path)
    model = package.build(package.Config.from_file(qwen4_path / "config.json"))  # no weights read
    name = next(n for n, _ in tree_flatten(model.parameters()) if n.endswith("ngram_embedding.0.weight"))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {name: mx.zeros((4, 4), mx.uint32)})
    with pytest.raises(ValueError, match="expected shape"):
        model.detach_host_tables(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"other": mx.zeros((1,))})
    with pytest.raises(ValueError, match="parameters missing"):
        package.build(package.Config.from_file(qwen4_path / "config.json")).detach_host_tables(tmp_path)


@pytest.mark.parametrize(
    "name",
    [
        "model.language_model.layers.3.self_attn.q_norm.weight",
        "language_model.model.layers.3.self_attn.q_norm.weight",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
    ],
)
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
    """Host tables mapped from the file give the rows held in memory, bit for bit, via the
    model's CPU gather. The default load reads the same rows on the host instead;
    tests/test_host_gather.py checks that path."""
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
    """read_in drops each copied weight's file pages but keeps a mapped table's, since the
    table's rows are read from them. Dropping them would start every load with the tables cold."""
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
