"""Qwen4 MoE (model_type "qwen4_moe"): hybrid Gated DeltaNet / sparse attention, MoE,
hyper-connections and per-layer n-gram embeddings.

What a model package provides to the loader (breakaway.load): Config (with
from_file), build(config, options), check_layout(tensor names) and
is_host_tensor(name).
"""

from . import ngram
from .config import Qwen4Config as Config
from .model import Qwen4, Qwen4Options as Options

# Layouts whose norm weights hold w for a (1 + w) scale. This package expects the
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


def is_host_tensor(name: str) -> bool:
    """The n-gram embedding tables (weight, scales, biases): mapped from the file and
    read on the CPU (breakaway.tables)."""
    return ".ple.ple_embedding.ngram_embedding." in name


def build(config: Config, options: Options | None = None) -> Qwen4:
    n_tables = (config.ngram_size - 1) * config.heads_per_ngram
    ple_rows = {
        layer_id - 1: ngram.table_rows(config.ngram_vocab_size_base, n_tables, i)
        for i, layer_id in enumerate(config.ple_layer_ids)
    }
    return Qwen4(config, ple_rows, options)
