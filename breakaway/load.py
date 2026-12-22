"""Load a checkpoint directory into a model, picked by its config's model_type."""

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from breakaway.models import package_for
from breakaway.tables import DTYPES, drop_cached, map_tensor, safetensors_index


def read_weights(path: Path, is_host_tensor=lambda name: False, side_files=()) -> dict[str, mx.array]:
    """All tensors of the *.safetensors files but `side_files`, lazy; host tables are memory maps."""
    weights = {}
    for file in sorted(f for f in path.glob("*.safetensors") if f.name not in side_files):
        weights.update(mx.load(str(file)))
    return map_host_tables(path, weights, is_host_tensor)


def map_host_tables(path: Path, weights: dict[str, mx.array], is_host_tensor) -> dict[str, mx.array]:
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
):
    """Build the model named by config.json's model_type and load every tensor, strictly.

    weights: loaded arrays to share. lazy: read weights on first use.
    """
    path = Path(path)
    package = package_for(path)
    model = package.build(package.Config.from_file(path / "config.json"), options)
    is_host = getattr(package, "is_host_tensor", lambda name: False) if map_host else (lambda name: False)
    shared = weights is not None
    # Gathered on the host, the tables are read from numpy maps of the file and never enter MLX memory.
    detach = map_host and not lazy and getattr(getattr(model, "options", None), "host_gather", False)
    if weights is None:
        weights = read_weights(path, (lambda name: False) if detach else is_host, getattr(package, "SIDE_FILES", ()))
    elif not detach:
        weights = map_host_tables(path, weights, is_host)
    if hasattr(package, "check_layout"):
        package.check_layout(weights)
    host = {n for n in weights if is_host(n)}
    if detach and host:
        if extra := host - dict(tree_flatten(model.parameters())).keys():
            raise ValueError(f"{len(extra)} tensors not in the model: {sorted(extra)[:5]}")
        model.detach_host_tables(path)
        weights = {n: w for n, w in weights.items() if n not in host}
    mapped = set() if detach else host
    if getattr(getattr(model, "options", None), "expert_slots", 0):
        if shared or lazy or not detach:
            raise ValueError("expert_slots needs the weights read from the file, with host_gather")
        weights = model.pool_experts(path, weights)
    _load_strict(model, weights, mapped)
    if not lazy:
        del weights  # so stacking can free each original
        read_in(model, path, mapped=mapped)
        # Stacking copies: shared weights would be held twice.
        if not shared and hasattr(model, "stack"):
            model.stack()
        mx.clear_cache()
    return model


def _load_strict(model, weights: dict[str, mx.array], mapped: set[str]) -> None:
    """load_weights(strict=True), except that a mapped host table is the parameter's raw bytes."""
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


def read_in(model, path: Path | None = None, mapped=frozenset()) -> None:
    """Read every weight now in pieces of about 1 GB; one lazy read can trip Metal's command-buffer watchdog.

    With `path`, each piece's file pages are dropped after, except those of `mapped` host tables."""
    index = safetensors_index(path) if path is not None else {}

    def done(names):
        for name in names:
            if name in index and name not in mapped and index[name]["dtype"] in DTYPES:
                drop_cached(index[name])

    piece, names, size = [], [], 0
    for name, a in tree_flatten(model.parameters()):
        piece.append(a)
        names.append(name)
        size += a.nbytes
        if size >= 1 << 30:
            mx.eval(piece)
            done(names)
            piece, names, size = [], [], 0
    mx.eval(piece)
    done(names)
