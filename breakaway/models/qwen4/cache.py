"""Per-layer state carried between calls (prompt, then one token at a time).

Plain containers for Phase 1: every field starts as None and is set by the
layer that owns it. Attention keys and values grow by concatenation.
"""

from dataclasses import dataclass

import mlx.core as mx


@dataclass
class DeltaNetState:
    conv: mx.array | None = None  # last (kernel - 1) inputs of the short convolution
    state: mx.array | None = None  # (B, value_heads, value_dim, key_dim), float32


@dataclass
class PLEState:
    history: mx.array | None = None  # last (ngram_size - 1) token ids
    conv: mx.array | None = None  # last inputs of the dilated short convolution


@dataclass
class AttentionState:
    keys: mx.array | None = None  # (B, kv_heads, T, head_dim)
    values: mx.array | None = None
    index_keys: mx.array | None = None  # indexer keys, (B, T, indexer_head_dim)
    block_keys: mx.array | None = None  # one pooled key per complete block of r tokens

    @property
    def offset(self) -> int:
        return 0 if self.keys is None else self.keys.shape[2]


@dataclass
class LayerState:
    mixer: DeltaNetState | AttentionState
    ple: PLEState | None = None


def make_cache(model) -> list[LayerState]:
    out = []
    for layer in model.model.layers:
        mixer = DeltaNetState() if layer.kind == "linear_attention" else AttentionState()
        out.append(LayerState(mixer, PLEState() if hasattr(layer, "ple") else None))
    return out
