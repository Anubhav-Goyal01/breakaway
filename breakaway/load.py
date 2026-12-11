"""Load a checkpoint directory into a model."""

from pathlib import Path

import mlx.core as mx

from breakaway.models.qwen4 import ngram
from breakaway.models.qwen4.config import Qwen4Config
from breakaway.models.qwen4.model import Qwen4, Qwen4Options


def read_weights(path: Path) -> dict[str, mx.array]:
    """All tensors of all *.safetensors files. mx.load maps them lazily: nothing is read yet."""
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        weights.update(mx.load(str(file)))
    return weights


# Layouts whose norm weights hold w for a (1 + w) scale. This loader expects the
# scale itself (as in MLX conversions), so these are refused, not silently misread.
_UNSUPPORTED_PREFIXES = ("model.language_model.", "language_model.")


def check_layout(names) -> None:
    for name in names:
        if name.startswith(_UNSUPPORTED_PREFIXES) or ".ngram_embedding.shard" in name:
            raise ValueError(
                f"unsupported checkpoint layout (tensor {name!r}): original Hugging Face "
                "and mlx-vlm layouts store norm weights as offsets from 1; use an MLX "
                "text conversion (tensors named model.layers.*)"
            )


def build(config: Qwen4Config, options: Qwen4Options | None = None) -> Qwen4:
    n_tables = (config.ngram_size - 1) * config.heads_per_ngram
    ple_rows = {
        layer_id - 1: ngram.table_rows(config.ngram_vocab_size_base, n_tables, i)
        for i, layer_id in enumerate(config.ple_layer_ids)
    }
    return Qwen4(config, ple_rows, options)


def load(
    path: str | Path, weights: dict[str, mx.array] | None = None, options: Qwen4Options | None = None
) -> Qwen4:
    """Build the model and load every checkpoint tensor by name.

    Strict: a missing tensor, an extra tensor or a shape mismatch is an error.
    `weights` lets a caller share already-loaded arrays (no second copy in memory).
    `options` sets how this instance runs (kernels, compiled decode).
    """
    path = Path(path)
    model = build(Qwen4Config.from_file(path / "config.json"), options)
    if weights is None:
        weights = read_weights(path)
    check_layout(weights)
    model.load_weights(list(weights.items()), strict=True)
    return model
