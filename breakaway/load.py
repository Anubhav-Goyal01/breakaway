"""Load a checkpoint directory into a model, picked by its config's model_type."""

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from breakaway.models import package_for
from breakaway.runtime import MEMORY_RESERVE, available_memory
from breakaway.tables import _DTYPES, drop_cached, map_tensor, read_ahead, safetensors_index


def read_weights(path: Path, is_host_tensor=lambda name: False, side_files=()) -> dict[str, mx.array]:
    """All tensors of all *.safetensors files but `side_files` (files a checkpoint
    ships beside the model, such as a draft head's). mx.load maps them lazily:
    nothing is read yet. Host tables (`is_host_tensor`) are wrapped as memory maps of
    the file instead, so they are never copied into memory (breakaway.tables)."""
    weights = {}
    for file in sorted(f for f in path.glob("*.safetensors") if f.name not in side_files):
        weights.update(mx.load(str(file)))
    return map_host_tables(path, weights, is_host_tensor)


def map_host_tables(path: Path, weights: dict[str, mx.array], is_host_tensor) -> dict[str, mx.array]:
    """`weights` with every host table replaced by a memory map of the file."""
    host = [name for name in weights if is_host_tensor(name)]
    if not host:
        return weights
    index = safetensors_index(path)
    return {**weights, **{name: map_tensor(index[name]) for name in host}}


def load(
    path: str | Path,
    weights: dict[str, mx.array] | None = None,
    options=None,
    map_host: bool = True,
    lazy: bool = False,
    read_tables_ahead: bool = False,
):
    """Build the model named by config.json's model_type and load every checkpoint
    tensor by name.

    Strict: a missing tensor, an extra tensor or a shape mismatch is an error.
    `weights` lets a caller share already-loaded arrays (no second copy in memory);
    host tables among them are still mapped from the file unless map_host=False.
    `options` is the model package's Options: how this instance runs.
    lazy=True skips reading the weights in (see read_in); they load on first use.
    read_tables_ahead: start reading the mapped host tables into the OS cache on a
    background thread (breakaway.tables.read_ahead), while the other weights load.
    Off by default. Tables cold, it cuts the first 2,048-token pass from 4.6 to
    1.2 s; but when something else allocates while it reads (a 10 GB holder
    started after load), macOS swapped 1.3 GB of anonymous memory rather than drop
    the freshly read pages, which were evicted later anyway (no read-ahead: no swap).
    """
    path = Path(path)
    package = package_for(path)
    model = package.build(package.Config.from_file(path / "config.json"), options)
    is_host = getattr(package, "is_host_tensor", lambda name: False) if map_host else (lambda name: False)
    shared = weights is not None
    if weights is None:
        weights = read_weights(path, is_host, getattr(package, "SIDE_FILES", ()))
    else:
        weights = map_host_tables(path, weights, is_host)
    if hasattr(package, "check_layout"):
        package.check_layout(weights)
    _load_strict(model, weights, {n for n in weights if is_host(n)})
    host = [n for n in weights if is_host(n)]
    if host and read_tables_ahead and not lazy:
        index = safetensors_index(path)
        read_ahead([index[n] for n in host], lambda nbytes: available_memory() - MEMORY_RESERVE > nbytes)
    if not lazy:
        mapped = {n for n in weights if is_host(n)}
        del weights  # the model holds them now; stacking must free each original
        read_in(model, path, mapped=mapped)
        # Stacking copies the stacked weights into new buffers: only for weights
        # this call read itself (shared ones would be held twice).
        if not shared and hasattr(model, "stack"):
            model.stack()
        if map_host and host and getattr(model.options, "host_gather", False):
            model.detach_host_tables(path)
            mx.clear_cache()
    return model


def _load_strict(model, weights: dict[str, mx.array], mapped: set[str]) -> None:
    """load_weights(strict=True), except that a mapped host table is the parameter's
    bytes, (..., cols * itemsize) uint8 (breakaway.tables)."""
    params = dict(tree_flatten(model.parameters()))
    if extra := weights.keys() - params.keys():
        raise ValueError(f"{len(extra)} tensors not in the model: {sorted(extra)[:5]}")
    if missing := params.keys() - weights.keys():
        raise ValueError(f"{len(missing)} parameters missing: {sorted(missing)[:5]}")
    for name, p in params.items():
        w = weights[name]
        want = (*p.shape[:-1], p.shape[-1] * p.itemsize) if name in mapped else p.shape
        if w.shape != want or (name in mapped and w.dtype != mx.uint8):
            raise ValueError(f"{name}: expected shape {want}, got {w.shape} ({w.dtype})")
    model.load_weights(list(weights.items()), strict=False)


def read_in(model, path: Path | None = None, piece_bytes: int = 1 << 30, mapped=frozenset()) -> None:
    """Read every weight from disk now, about `piece_bytes` per evaluation.

    mx.load is lazy: left alone, the first forward call would read the whole
    checkpoint while the GPU waits inside one command buffer. From a cold page
    cache (first run after a reboot) that wait can pass Metal's command-buffer
    watchdog and the call fails with kIOGPUCommandBufferCallbackErrorTimeout.
    Reading in pieces up front keeps every wait short. Host tables are memory
    maps, already "evaluated": this does not touch their pages.

    With `path`, each piece's file pages are dropped from the OS cache once read:
    otherwise loading holds the checkpoint twice (our copy plus the file cache),
    and the kernel compressed and then swapped the freshly read weights rather
    than drop the clean file pages (measured: +8.5 GB swap in 12 s on a 48 GB Mac).
    Tensors in `mapped` (host tables) are read through those pages, so theirs are
    kept: dropping them made every load start with the tables cold, and a prompt
    pass reading rows from disk ran at about half speed (3.0 vs 1.4 s per 2,048 tokens).
    """
    index = safetensors_index(path) if path is not None else {}

    def done(names):
        for name in names:
            if name in index and name not in mapped and index[name]["dtype"] in _DTYPES:
                drop_cached(index[name])

    piece, names, size = [], [], 0
    for name, a in tree_flatten(model.parameters()):
        piece.append(a)
        names.append(name)
        size += a.nbytes
        if size >= piece_bytes:
            mx.eval(piece)
            done(names)
            piece, names, size = [], [], 0
    mx.eval(piece)
    done(names)
