"""The shared engine machinery (breakaway.runtime) on a toy model, no checkpoint
needed: what a model must provide is only its layers and its state layout."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import pytest

from breakaway.runtime import Runtime, positional, recurrent, ring


@dataclass
class ToyState:
    rows: mx.array | None = positional()  # (1, max_len, D): one row per position
    total: mx.array | None = recurrent()  # (1, D): running sum of all inputs


@dataclass
class ToyOptions:
    compile_decode: bool = True


class Toy(Runtime, nn.Module):
    """Logits = W (running sum + mean of the rows written so far)."""

    def __init__(self, vocab=11, dim=8, options=None):
        super().__init__()
        mx.random.seed(0)
        self.embed = nn.Embedding(vocab, dim)
        self.out = nn.Linear(dim, vocab, bias=False)
        self.options = options or ToyOptions()
        self.vocab_size, self.dim = vocab, dim
        self.variants_seen = []

    def new_states(self, max_len):
        return [ToyState(rows=mx.zeros((1, max_len, self.dim)), total=mx.zeros((1, self.dim)))]

    def decode_variant(self, position, max_len):
        return position // 4  # a new compiled variant every 4 positions

    def __call__(self, tokens, states, pos, variant=None):
        st = states[0]
        x = self.embed(tokens)  # (1, S, D)
        S, T = x.shape[1], st.rows.shape[1]
        start = pos if isinstance(pos, mx.array) else mx.array([pos], dtype=mx.int32)
        st.rows = mx.slice_update(st.rows, x, start, axes=(1,))
        st.total = st.total + x.sum(axis=1)
        last = start + S - 1
        seen = (mx.arange(T) <= last)[None, :, None]
        mean = (st.rows * seen).sum(axis=1) / (last + 1).astype(mx.float32)
        return self.out((st.total + mean)[:, None])  # one prediction per call, (1, 1, vocab)


TOKENS = mx.array([[1, 4, 2, 7, 3, 9, 5, 0, 8, 6, 2, 1]])


def _decode(model, prompt=3, n=8, max_len=32):
    cache = model.make_cache(max_len)
    out = [model.forward(TOKENS[:, :prompt], cache)]
    out += [model.forward(TOKENS[:, t : t + 1], cache) for t in range(prompt, prompt + n)]
    mx.eval(out)
    return out, cache


def test_compiled_step_matches_uncompiled():
    a, ca = _decode(Toy())
    b, _ = _decode(Toy(options=ToyOptions(compile_decode=False)))
    assert ca.position == 11
    for x, y in zip(a, b):
        assert mx.allclose(x, y, atol=1e-6).item()


def test_one_compiled_function_per_variant():
    model = Toy()
    _decode(model, prompt=3, n=8)  # positions 3..10: variants 0, 1, 2
    assert sorted(model._compiled_steps) == [(32, 0), (32, 1), (32, 2)]


def test_snapshot_keeps_only_recurrent_state():
    model = Toy()
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :5], cache)
    snap = model.snapshot(cache)
    assert len(snap.arrays) == 1 and snap.arrays[0] is cache.states[0].total


def test_restore_replays_exactly():
    model = Toy()
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :4], cache)
    snap = model.snapshot(cache)
    first = [model.forward(TOKENS[:, t : t + 1], cache) for t in range(4, 8)]
    model.forward(TOKENS[:, 8:12], cache)  # different tokens over the same positions
    model.restore(cache, snap)
    again = [model.forward(TOKENS[:, t : t + 1], cache) for t in range(4, 8)]
    for x, y in zip(first, again):
        assert mx.array_equal(x, y).item()


def test_stale_snapshot_is_refused():
    model = Toy()
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :3], cache)
    early = model.snapshot(cache)
    model.forward(TOKENS[:, 3:6], cache)
    late = model.snapshot(cache)
    model.restore(cache, early)
    model.forward(TOKENS[:, 6:10], cache)  # rewrites positions 3..6
    with pytest.raises(ValueError, match="stale"):
        model.restore(cache, late)


def test_cache_full_and_unallocated_state_are_errors():
    model = Toy()
    cache = model.make_cache(4)
    model.forward(TOKENS[:, :4], cache)
    with pytest.raises(ValueError, match="cache full"):
        model.forward(TOKENS[:, 4:5], cache)
    model.new_states = lambda max_len: [ToyState(rows=mx.zeros((1, max_len, 8)))]
    with pytest.raises(ValueError, match="unallocated"):
        model.make_cache(4)


# Sliding-window attention with a ring buffer: position p lives in slot p % WINDOW.


WINDOW = 4


@dataclass
class RingState:
    slots: mx.array | None = ring()


@dataclass
class MismarkedRingState:
    slots: mx.array | None = positional()  # wrong on purpose: slots are reused


class RingToy(Runtime, nn.Module):
    """Logits = W (mean of the last WINDOW inputs), kept in a ring buffer."""

    def __init__(self, state_cls, options=None):
        super().__init__()
        mx.random.seed(0)
        self.embed = nn.Embedding(11, 8)
        self.out = nn.Linear(8, 11, bias=False)
        self.options = options or ToyOptions()
        self.vocab_size, self.state_cls = 11, state_cls

    def new_states(self, max_len):
        return [self.state_cls(slots=mx.zeros((1, WINDOW, 8)))]

    def __call__(self, tokens, states, pos, variant=None):
        st = states[0]
        x = self.embed(tokens)
        start = pos if isinstance(pos, mx.array) else mx.array([pos], dtype=mx.int32)
        for i in range(x.shape[1]):
            st.slots = mx.slice_update(st.slots, x[:, i : i + 1], (start + i) % WINDOW, axes=(1,))
        last = start + x.shape[1] - 1
        filled = (mx.arange(WINDOW) <= last)[None, :, None]
        mean = (st.slots * filled).sum(axis=1) / mx.minimum(last + 1, WINDOW).astype(mx.float32)
        return self.out(mean[:, None])


def _guess_then_replay(model):
    """Logits for positions 6..9: once directly, once after guessing 3 wrong tokens
    at 6..8 and restoring to 6."""
    def run(guess):
        cache = model.make_cache(32)
        model.forward(TOKENS[:, :6], cache)
        if guess:
            snap = model.snapshot(cache)
            model.forward(mx.array([[10, 10, 10]]), cache)  # overwrites slots of positions 2..4
            model.restore(cache, snap)
        out = [model.forward(TOKENS[:, t : t + 1], cache) for t in range(6, 10)]
        mx.eval(out)
        return out

    return run(False), run(True)


@pytest.mark.parametrize("compiled", [True, False])
def test_ring_buffer_restore_replays_exactly(compiled):
    model = RingToy(RingState, ToyOptions(compile_decode=compiled))
    plain, replayed = _guess_then_replay(model)
    for x, y in zip(plain, replayed):
        assert mx.array_equal(x, y).item()


def test_ring_buffer_marked_positional_restores_wrong():
    """Why ring() exists: rolled back by position only, the guesses' writes stay in
    slots that still hold in-window tokens."""
    plain, replayed = _guess_then_replay(RingToy(MismarkedRingState))
    assert not all(mx.array_equal(x, y).item() for x, y in zip(plain, replayed))
