"""Qwen4's per-layer state, carried between calls (prompt, then one token at a time).

A full cache (`Qwen4Cache`, from `Qwen4.make_cache`) allocates every buffer once,
at its maximum length, and never grows: new keys and values are written in place
at the current position. Fixed shapes let one compiled decode step serve every
position.

The per-layer states also work on their own (fields left as None), which the
part tests use: buffers are then created on first use.
"""

from dataclasses import dataclass, field

import mlx.core as mx

DEFAULT_PART_MAX_LEN = 8192  # minimum buffer length when a layer allocates on first use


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
    """Buffers only. Which rows are valid is the caller's position, passed to each call."""

    keys: mx.array | None = None  # (B, kv_heads, max_len, head_dim)
    values: mx.array | None = None
    index_keys: mx.array | None = None  # indexer keys, (B, max_len, indexer_head_dim)
    block_keys: mx.array | None = None  # at row t: key of the block of r rows ending at t

    @property
    def max_len(self) -> int:
        return self.keys.shape[2]

    def arrays(self) -> list:
        return [self.keys, self.values, self.index_keys, self.block_keys]

    def set_arrays(self, a) -> None:
        self.keys, self.values, self.index_keys, self.block_keys = a


@dataclass
class LayerState:
    mixer: DeltaNetState | AttentionState
    ple: PLEState | None = None


@dataclass
class Qwen4Cache:
    """Everything one sequence needs to continue: the position and every layer's state."""

    max_len: int
    layers: list[LayerState]
    position: int = 0
    restores: list[int] = field(default_factory=list, repr=False)  # positions restored to, in order

    def arrays(self) -> list[mx.array]:
        """All state arrays in a fixed order (the compiled step's inputs and outputs)."""
        out = []
        for st in self.layers:
            m = st.mixer
            out += m.arrays() if isinstance(m, AttentionState) else [m.conv, m.state]
            if st.ple is not None:
                out += [st.ple.history, st.ple.conv]
        return out

    def set_arrays(self, arrays) -> None:
        it = iter(arrays)
        for st in self.layers:
            m = st.mixer
            if isinstance(m, AttentionState):
                m.set_arrays([next(it) for _ in range(4)])
            else:
                m.conv, m.state = next(it), next(it)
            if st.ple is not None:
                st.ple.history, st.ple.conv = next(it), next(it)


    def recurrent_arrays(self) -> list[mx.array]:
        """The states that summarise all past tokens (DeltaNet, PLE). Attention
        buffers are not among them: they hold one entry per position."""
        out = []
        for st in self.layers:
            if isinstance(st.mixer, DeltaNetState):
                out += [st.mixer.conv, st.mixer.state]
            if st.ple is not None:
                out += [st.ple.history, st.ple.conv]
        return out

    def set_recurrent_arrays(self, arrays) -> None:
        it = iter(arrays)
        for st in self.layers:
            if isinstance(st.mixer, DeltaNetState):
                st.mixer.conv, st.mixer.state = next(it), next(it)
            if st.ple is not None:
                st.ple.history, st.ple.conv = next(it), next(it)


@dataclass(frozen=True)
class Qwen4Snapshot:
    """A position and the recurrent states at it.

    Attention buffers are not kept: after a restore, every entry past the
    position is written again before anything reads it (reads stop at the
    position). Keeping them would also stop the next step from writing them in
    place, forcing a copy of every buffer (1.7 GB at 65,536 tokens).
    """

    position: int
    arrays: tuple = field(repr=False)
    restores_seen: int = 0  # len(cache.restores) when taken


def nbytes(cache: Qwen4Cache) -> int:
    return sum(a.nbytes for a in cache.arrays())
