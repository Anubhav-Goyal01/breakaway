"""Qwen4's per-layer state. Used standalone (part tests), fields left None are allocated on first use."""

from dataclasses import dataclass

import mlx.core as mx

from breakaway.kernels.delta_rule import delta_rule_replay
from breakaway.runtime import positional, recurrent, tail
from breakaway.switches import on

DEFAULT_PART_MAX_LEN = 8192  # minimum buffer length when a layer allocates on first use
BLOCK = 4  # the indexer's compress ratio r, positions per block (Qwen4Config.indexer_compress_ratio)
INDEX_ROWS = 32  # raw index keys kept: a compiled call's 16 rows at most, and the BLOCK - 1 before them


@dataclass
class DeltaNetState:
    conv: mx.array | None = recurrent()
    state: mx.array | None = recurrent(delta_rule_replay)  # (B, value_heads, value_dim, key_dim), float32


@dataclass
class PLEState:
    history: mx.array | None = recurrent()  # last (ngram_size - 1) token ids
    conv: mx.array | None = recurrent()


@dataclass
class AttentionState:
    keys: mx.array | None = positional(axis=2)  # (B, kv_heads, capacity, head_dim)
    values: mx.array | None = positional(axis=2)
    # Raw index keys, read only to make the key of the block they are in: the last INDEX_ROWS, or every position's.
    index_keys: mx.array | None = tail() if on("indexer-ring") else positional(axis=1)
    block_keys: mx.array | None = positional(axis=1, every=BLOCK)  # row b: key of block b, once it is complete

    @property
    def max_len(self) -> int:
        return self.keys.shape[2]


@dataclass
class LayerState:
    mixer: DeltaNetState | AttentionState
    ple: PLEState | None = None
