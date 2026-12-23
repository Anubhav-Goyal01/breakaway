"""The shared engine machinery (breakaway.runtime) on a toy model, no checkpoint
needed: what a model must provide is only its layers and its state layout."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import pytest

from breakaway.runtime import (
    Runtime,
    keeping_steps,
    positional,
    record_steps,
    recurrent,
    replaying_state,
    ring,
    window_steps,
)


@dataclass
class ToyState:
    rows: mx.array | None = positional(axis=1)  # (1, capacity, D): one row per position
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

    def new_states(self, capacity):
        return [ToyState(rows=mx.zeros((1, capacity, self.dim)), total=mx.zeros((1, self.dim)))]

    def decode_variant(self, position, capacity):
        return position // 4  # a new compiled variant every 4 positions

    def __call__(self, tokens, states, pos, variant=None):
        st = states[0]
        x = self.embed(tokens)  # (1, S, D)
        S, T = x.shape[1], st.rows.shape[1]
        start = pos if isinstance(pos, mx.array) else mx.array([pos], dtype=mx.int32)
        st.rows = mx.slice_update(st.rows, x, start, axes=(1,))
        if keeping_steps():  # the running sum after each token but the last
            record_steps(st, "total", (st.total[:, None] + mx.cumsum(x, axis=1))[:, : S - 1].swapaxes(0, 1))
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
    _decode(model, prompt=3, n=8)  # a 3-token call ending at 2, then positions 3..10: variants 0, 1, 2
    assert sorted(model._compiled_steps) == [(32, 0, 1), (32, 0, 3), (32, 1, 1), (32, 2, 1)]


def test_snapshot_keeps_only_recurrent_state():
    model = Toy()
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :5], cache)
    snap = model.snapshot(cache)
    assert len(snap.arrays) == 1 and snap.arrays[0] is cache.states[0].total


@pytest.mark.parametrize("grow_by", [None, 4], ids=["full", "across_growths"])
def test_restore_replays_exactly(grow_by):
    model = Toy() if grow_by is None else _grown(grow_by)  # 4: the tokens after the snapshot grow it 4 -> 8 -> 12
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :4], cache)
    snap = model.snapshot(cache)
    first = [model.forward(TOKENS[:, t : t + 1], cache) for t in range(4, 8)]
    model.forward(TOKENS[:, 8:12], cache)  # different tokens over the same positions
    assert grow_by is None or cache.capacity == 12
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
    model.restore(cache, early)  # still fine


def test_cache_full_and_unallocated_state_are_errors():
    model = Toy()
    cache = model.make_cache(4)
    model.forward(TOKENS[:, :4], cache)
    with pytest.raises(ValueError, match="cache full"):
        model.forward(TOKENS[:, 4:5], cache)
    model.new_states = lambda capacity: [ToyState(rows=mx.zeros((1, capacity, 8)))]
    with pytest.raises(ValueError, match="unallocated"):
        model.make_cache(4)


# Growth: positional buffers start at grow_by rows and grow by whole bands.


def _grown(grow_by, **kw):
    model = Toy(**kw)
    model.grow_by = grow_by
    return model


@pytest.mark.parametrize("compile_decode", [True, False])
def test_growing_buffers_match_full_allocation(compile_decode):
    opts = ToyOptions(compile_decode=compile_decode)
    a, ca = _decode(_grown(4, options=opts))
    b, cb = _decode(_grown(64, options=opts))
    assert (ca.capacity, cb.capacity) == (12, 32)  # 11 positions: 3 bands of 4; one cache at max_len
    for x, y in zip(a, b):
        assert mx.allclose(x, y, atol=1e-6).item()


def test_growth_keeps_only_current_compiled_steps():
    model = _grown(4)
    _decode(model)
    assert {k[0] for k in model._compiled_steps} == {12}


def test_growth_keeps_the_steps_other_caches_use():
    """A growing cache keeps the compiled steps another live cache still uses, until none does."""
    import gc

    model = _grown(4)
    a, b = model.make_cache(32), model.make_cache(32)
    for c in (a, b):
        model.forward(TOKENS[:, :2], c)
        model.forward(TOKENS[:, 2:3], c)
    at4 = dict(model._compiled_steps)
    assert at4 and {k[0] for k in at4} == {4} and (a.capacity, b.capacity) == (4, 4)
    model.forward(TOKENS[:, 3:4], a)
    model.forward(TOKENS[:, 4:5], a)  # a grows to 8
    assert a.capacity == 8
    model.forward(TOKENS[:, 3:4], b)  # b, still at 4: the same compiled step, not a new trace
    assert b.capacity == 4
    assert {k: f for k, f in model._compiled_steps.items() if k[0] == 4} == at4
    del b, c  # c: the loop's last cache, b
    gc.collect()
    model.forward(TOKENS[:, 5:9], a)  # grows a to 12: no live cache at 4 or 8
    model.forward(TOKENS[:, 9:10], a)
    assert a.capacity == 12 and {k[0] for k in model._compiled_steps} == {12}


@dataclass
class WideState:
    wide: mx.array | None = positional(axis=1)
    a: mx.array | None = positional(axis=1)
    b: mx.array | None = positional(axis=1)
    c: mx.array | None = positional(axis=1)


class ManyFields(Toy):
    def new_states(self, capacity):
        wide = WideState(*(mx.zeros((1, capacity, w * self.dim)) for w in (2, 1, 1, 1)))
        return [*super().new_states(capacity), wide]


def test_growth_needs_the_new_rows_and_the_largest_fields_copy():
    """A grow is refused, the cache unchanged, unless the new rows and the largest field's new copy fit."""
    model = ManyFields()
    model.grow_by = 4
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :4], cache)
    sizes = [getattr(o, n).nbytes for o, n, *_ in cache._positional]
    need = sum(sizes) + 2 * max(sizes)  # 4 to 8 rows
    model.available_memory = lambda: model.memory_reserve + need - 1
    with pytest.raises(MemoryError, match="cannot grow to 8 positions.*Close other apps and try again"):
        model.forward(TOKENS[:, 4:5], cache)
    assert (cache.position, cache.capacity) == (4, 4)
    model.available_memory = lambda: model.memory_reserve + need
    model.forward(TOKENS[:, 4:5], cache)
    assert (cache.position, cache.capacity) == (5, 8)


def test_cap_defaults_to_the_models_default_context():
    model = _grown(4)
    model.max_context = 1000  # a supported length is not a default
    with pytest.raises(ValueError, match="max_len is required"):
        model.make_cache()
    model.default_context = 20
    cache = model.make_cache()
    assert (cache.max_len, cache.capacity) == (20, 4)


# Sliding-window attention with a ring buffer: position p lives in slot p % WINDOW.


WINDOW = 4


@dataclass
class RingState:
    slots: mx.array | None = ring()


@dataclass
class MismarkedRingState:
    # Wrong on purpose: slots are reused. (The runtime also grows it as if it were
    # per-position; the toy reads only the first WINDOW slots.)
    slots: mx.array | None = positional(axis=1)


class RingToy(Runtime, nn.Module):
    """Logits = W (mean of the last WINDOW inputs), kept in a ring buffer."""

    def __init__(self, state_cls, options=None):
        super().__init__()
        mx.random.seed(0)
        self.embed = nn.Embedding(11, 8)
        self.out = nn.Linear(8, 11, bias=False)
        self.options = options or ToyOptions()
        self.vocab_size, self.state_cls = 11, state_cls

    def new_states(self, capacity):
        return [self.state_cls(slots=mx.zeros((1, WINDOW, 8)))]

    def __call__(self, tokens, states, pos, variant=None):
        st = states[0]
        x = self.embed(tokens)
        start = pos if isinstance(pos, mx.array) else mx.array([pos], dtype=mx.int32)
        for i in range(x.shape[1]):
            st.slots = mx.slice_update(st.slots, x[:, i : i + 1], (start + i) % WINDOW, axes=(1,))
        last = start + x.shape[1] - 1
        filled = (mx.arange(WINDOW) <= last)[None, :, None]
        mean = (st.slots[:, :WINDOW] * filled).sum(axis=1) / mx.minimum(last + 1, WINDOW).astype(mx.float32)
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


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_keep_first_tokens_of_a_call(compiled, n):
    """forward(..., keep_steps=True) of 3 tokens, then keep(n): the cache is where
    a call of only the first n tokens leaves it, and decoding goes on from there."""
    model = Toy(options=ToyOptions(compile_decode=compiled))
    ref = model.make_cache(32)
    model.forward(TOKENS[:, :4], ref)
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :4], cache)
    model.forward(TOKENS[:, 4:7], cache, keep_steps=True)
    model.keep(cache, n)
    model.forward(TOKENS[:, 4 : 4 + n], ref)
    assert cache.position == ref.position == 4 + n
    assert mx.allclose(cache.states[0].total, ref.states[0].total, atol=1e-5).item()
    a = model.forward(TOKENS[:, 9:10], cache)
    b = model.forward(TOKENS[:, 9:10], ref)
    assert mx.allclose(a, b, atol=1e-5).item()


@pytest.mark.parametrize("compiled", [True, False])
def test_keep_replays_a_field_from_its_inputs(compiled, monkeypatch):
    """A field with a replay, beside one that records its values: keep(n) of one checked call leaves
    both where n tokens do, also after going back to the call and keeping another count."""

    @dataclass
    class State(ToyState):
        total: mx.array | None = recurrent(lambda n, before, x: before + x[:, :n].sum(axis=1))
        count: mx.array | None = recurrent()  # (1, 1): tokens seen

    class Replayed(Toy):
        def new_states(self, capacity):
            (st,) = super().new_states(capacity)
            return [State(rows=st.rows, total=st.total, count=mx.zeros((1, 1)))]

        def __call__(self, tokens, states, pos, variant=None):
            st, S = states[0], tokens.shape[1]
            out = super().__call__(tokens, states, pos, variant)
            if keeping_steps():
                assert replaying_state()
                record_steps(st, "total", (self.embed(tokens),))
                record_steps(st, "count", st.count + mx.arange(1, S)[:, None, None])
            st.count = st.count + S
            return out

    monkeypatch.setattr("breakaway.runtime.on", lambda name: True)
    model = Replayed(options=ToyOptions(compile_decode=compiled))
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :4], cache)
    model.forward(TOKENS[:, 4:7], cache, keep_steps=True)
    arrays, position, pending = cache.arrays(), cache.position, cache.pending
    for n in (2, 1, 3):
        cache.set_arrays(arrays)
        cache.position, cache.pending = position, pending
        model.keep(cache, n)
        ref = model.make_cache(32)
        model.forward(TOKENS[:, : 4 + n], ref)
        assert cache.position == ref.position
        assert mx.allclose(cache.states[0].total, ref.states[0].total, atol=1e-5).item()
        assert cache.states[0].count.item() == 4 + n


def test_keep_needs_a_kept_call_and_a_valid_count():
    model = Toy()
    cache = model.make_cache(32)
    model.forward(TOKENS[:, :3], cache)
    with pytest.raises(ValueError, match="keep_steps=True"):
        model.keep(cache, 1)
    model.forward(TOKENS[:, 3:5], cache, keep_steps=True)
    with pytest.raises(ValueError, match="1 to 2"):
        model.keep(cache, 3)


def test_a_field_without_recorded_steps_is_an_error():
    class Silent(Toy):
        def __call__(self, tokens, states, pos, variant=None):
            states[0].__dict__.pop("_steps", None)
            with_steps = Toy.__call__(self, tokens, states, pos, variant)
            states[0].__dict__.pop("_steps", None)
            return with_steps

    model = Silent(options=ToyOptions(compile_decode=False))
    cache = model.make_cache(32)
    with pytest.raises(NotImplementedError, match="ToyState.total"):
        model.forward(TOKENS[:, :3], cache, keep_steps=True)


def test_window_steps_are_the_window_after_each_token():
    full = mx.arange(2 + 4)[None]  # a window of 2, then 4 new inputs
    steps = window_steps(full, 2)
    assert steps.tolist() == [[[1, 2]], [[2, 3]], [[3, 4]]]


def test_keep_steps_refuses_long_calls():
    model = Toy()
    cache = model.make_cache(64)
    with pytest.raises(ValueError, match="short calls"):
        model.forward(mx.zeros((1, 17), dtype=mx.int32), cache, keep_steps=True)


def test_a_field_with_a_row_per_few_positions_grows_and_shrinks_with_the_others():
    @dataclass
    class State:
        rows: mx.array | None = positional(axis=1)
        blocks: mx.array | None = positional(axis=1, every=4)

    class Blocks(Toy):
        def new_states(self, capacity):
            return [State(rows=mx.zeros((1, capacity, 2)), blocks=mx.zeros((1, -(-capacity // 4), 2)))]

    model = Blocks()
    model.grow_by = 6
    cache = model.make_cache(30)
    shapes = lambda: (cache.capacity, cache.states[0].blocks.shape[1])
    assert shapes() == (6, 2)
    model.grow(cache, 13)
    assert shapes() == (18, 5)
    model.grow(cache, 30)
    assert shapes() == (30, 8)
    model.shrink(cache, 7)
    assert shapes() == (12, 3)
