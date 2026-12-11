"""Load a checkpoint directory into a model, picked by its config's model_type."""

from pathlib import Path

import mlx.core as mx

from breakaway.models import package_for


def read_weights(path: Path) -> dict[str, mx.array]:
    """All tensors of all *.safetensors files. mx.load maps them lazily: nothing is read yet."""
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        weights.update(mx.load(str(file)))
    return weights


def load(path: str | Path, weights: dict[str, mx.array] | None = None, options=None):
    """Build the model named by config.json's model_type and load every checkpoint
    tensor by name.

    Strict: a missing tensor, an extra tensor or a shape mismatch is an error.
    `weights` lets a caller share already-loaded arrays (no second copy in memory).
    `options` is the model package's Options: how this instance runs.
    """
    path = Path(path)
    package = package_for(path)
    model = package.build(package.Config.from_file(path / "config.json"), options)
    if weights is None:
        weights = read_weights(path)
    if hasattr(package, "check_layout"):
        package.check_layout(weights)
    model.load_weights(list(weights.items()), strict=True)
    return model
