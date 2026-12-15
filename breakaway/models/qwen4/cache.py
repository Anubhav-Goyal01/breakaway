"""Qwen4's per-layer state. Used standalone (part tests), fields left None are allocated on first use."""

from dataclasses import dataclass

import mlx.core as mx

from breakaway.runtime import positional, recurrent, state_arrays, set_state_arrays

DEFAULT_PART_MAX_LEN = 8192  # minimum buffer length when a layer allocates on first use


@dataclass
class DeltaNetState:
    conv: mx.array | None = recurrent()
    state: mx.array | None = recurrent()  # (B, value_heads, value_dim, key_dim), float32


@dataclass
class PLEState:
    history: mx.array | None = recurrent()  # last (ngram_size - 1) token ids
    conv: mx.array | None = recurrent()


@dataclass
class AttentionState:
    keys: mx.array | None = positional(axis=2)  # (B, kv_heads, capacity, head_dim)
    values: mx.array | None = positional(axis=2)
    index_keys: mx.array | None = positional(axis=1)
    block_keys: mx.array | None = positional(axis=1)  # row t: key of the block of r rows ending at t

    @property
    def max_len(self) -> int:
        return self.keys.shape[2]

    def arrays(self) -> list:
        return state_arrays(self)

    def set_arrays(self, a) -> None:
        set_state_arrays(self, a)


@dataclass
class LayerState:
    mixer: DeltaNetState | AttentionState
    ple: PLEState | None = None
