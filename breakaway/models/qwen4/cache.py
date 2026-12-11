"""Qwen4's per-layer state, carried between calls (prompt, then one token at a time).

`Qwen4.new_states` allocates every buffer for a capacity; new keys and values are
written in place at the current position, and the runtime grows the positional
buffers as the sequence passes the capacity. The cache, the position and
snapshots are shared engine machinery (breakaway.runtime): fields are marked
positional (one row per position, rolled back by moving the position) or recurrent
(kept by snapshots).

The per-layer states also work on their own (fields left as None), which the part
tests use: buffers are then created on first use.
"""

from dataclasses import dataclass

import mlx.core as mx

from breakaway.runtime import positional, recurrent, state_arrays, set_state_arrays

DEFAULT_PART_MAX_LEN = 8192  # minimum buffer length when a layer allocates on first use


@dataclass
class DeltaNetState:
    conv: mx.array | None = recurrent()  # last (kernel - 1) inputs of the short convolution
    state: mx.array | None = recurrent()  # (B, value_heads, value_dim, key_dim), float32


@dataclass
class PLEState:
    history: mx.array | None = recurrent()  # last (ngram_size - 1) token ids
    conv: mx.array | None = recurrent()  # last inputs of the dilated short convolution


@dataclass
class AttentionState:
    """Buffers only. Which rows are valid is the caller's position, passed to each call."""

    keys: mx.array | None = positional(axis=2)  # (B, kv_heads, capacity, head_dim)
    values: mx.array | None = positional(axis=2)
    index_keys: mx.array | None = positional(axis=1)  # indexer keys, (B, capacity, indexer_head_dim)
    block_keys: mx.array | None = positional(axis=1)  # at row t: key of the block of r rows ending at t

    @property
    def max_len(self) -> int:
        """Rows the buffers hold now (the cache's capacity)."""
        return self.keys.shape[2]

    def arrays(self) -> list:
        return state_arrays(self)

    def set_arrays(self, a) -> None:
        set_state_arrays(self, a)


@dataclass
class LayerState:
    mixer: DeltaNetState | AttentionState
    ple: PLEState | None = None
