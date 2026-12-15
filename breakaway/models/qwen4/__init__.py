"""Qwen4 MoE (qwen4_moe): Gated DeltaNet and sparse attention, MoE, hyper-connections, n-gram embeddings."""

from breakaway.nn import set_quantization

from . import ngram
from .config import Qwen4Config as Config
from .model import Qwen4
from .model import Qwen4Options as Options

# These layouts store norm weights as w for a (1 + w) scale; refused rather than misread.
_UNSUPPORTED_PREFIXES = ("model.language_model.", "language_model.")


# Shipped beside the model: the MTP draft head (load_mtp) and an unused vision tower.
SIDE_FILES = ("model-mtp.safetensors", "model-vision.safetensors")


def check_layout(names) -> None:
    for name in names:
        if name.startswith(_UNSUPPORTED_PREFIXES) or ".ngram_embedding.shard" in name:
            raise ValueError(
                f"unsupported checkpoint layout (tensor {name!r}): original Hugging Face "
                "and mlx-vlm layouts store norm weights as offsets from 1; use an MLX "
                "text conversion (tensors named model.layers.*)"
            )


def is_host_tensor(name: str) -> bool:
    """The n-gram embedding tables, mapped from the file and read on the CPU (breakaway.tables)."""
    return ".ple.ple_embedding.ngram_embedding." in name


def build(config: Config, options: Options | None = None) -> Qwen4:
    n_tables = (config.ngram_size - 1) * config.heads_per_ngram
    ple_rows = {
        layer_id - 1: ngram.table_rows(config.ngram_vocab_size_base, n_tables, i)
        for i, layer_id in enumerate(config.ple_layer_ids)
    }
    model = Qwen4(config, ple_rows, options)
    # The draft head quantizes its own "mtp." layers (mtp.py).
    set_quantization(model, {p: q for p, q in config.quantization if not p.startswith("mtp.")})
    return model
