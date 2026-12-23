"""Parking a conversation another agent cuts back, on a small model with random weights and a bf16 or an 8-bit
cache, on any device."""

import os
import threading
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from .test_ngram import _TINY_DEFAULTS


def _randomize(module, seed: int) -> None:
    """Random quantized weights and unit norms: a model built without weights has all-zero ones, whose caches are
    all zeros and whose every guess is accepted."""
    from breakaway.nn import Norm

    for i, (_, mod) in enumerate(module.named_modules()):
        k = mx.random.key(seed * 1000 + i)
        if all(hasattr(mod, a) for a in ("weight", "scales", "biases")) and mod.weight.dtype == mx.uint32:
            k1, k2, k3 = mx.random.split(k, 3)
            mod.weight = mx.random.randint(0, 2**31, mod.weight.shape, key=k1).astype(mx.uint32)
            mod.scales = (mx.random.normal(mod.scales.shape, key=k2) * 0.02).astype(mod.scales.dtype)
            mod.biases = (mx.random.normal(mod.biases.shape, key=k3) * 0.01).astype(mod.biases.dtype)
        elif isinstance(mod, Norm):
            mod.weight = mx.ones(mod.weight.shape, dtype=mod.weight.dtype)
    mx.eval(module.parameters())


def _build(random: bool, kv_bits: int = 0, compiled: bool = False):
    from breakaway.models.qwen4 import Options, build
    from breakaway.models.qwen4.config import Qwen4Config
    from breakaway.models.qwen4.mtp import Qwen4MTP

    c = Qwen4Config(**{**_TINY_DEFAULTS, "ple_layer_ids": ()})
    m = build(c, Options(use_kernels=False, compile_decode=compiled, kv_bits=kv_bits))
    if random:
        _randomize(m, 1)
    h = Qwen4MTP(m)
    if random:
        _randomize(h, 2)
    return m, h, c.vocab_size


@pytest.fixture(
    scope="module", params=[(0, False), (8, False), (8, True)], ids=["bf16 cache", "8-bit cache", "compiled"]
)
def tiny(request):
    kv_bits, compiled = request.param
    return _build(random=True, kv_bits=kv_bits, compiled=compiled)


@pytest.fixture(scope="module")
def zeros():
    """All-zero weights: every guess is accepted, so each round is built ahead of the tokens it yields."""
    return _build(random=False)


def _engine(tiny, folder=None, cap=1 << 30, floor=64, max_len=4096):
    from breakaway.park import Park
    from breakaway.prefix_cache import PrefixCache

    m, h, _ = tiny
    park = Park(folder, cap, floor) if folder else None
    return PrefixCache(m, h, max_len=max_len, chunk=32, slots=1, snapshots=2, park=park)


def _ids(tiny, n, seed):
    return np.random.default_rng(seed).integers(0, tiny[2], n).tolist()


def _run(engine, ids, n=8, pin=None, sampling=None):
    s, hit = engine.start(ids, n, sampling, 0, pin=pin)
    out = list(s)
    s.close()
    return hit, out


def _every(entry) -> int:
    return entry[3] if len(entry) > 3 else 1


def _state(engine, P):
    """The rows a request of P tokens reads, in every cache, and the recurrent state, after its prefill."""
    out = []
    for cache, rows in zip(engine._caches().values(), (P - 1, P - 2)):
        for entry in cache._positional:
            obj, name, axis = entry[:3]
            a = getattr(obj, name)
            out.append(np.array(a[(slice(None),) * axis + (slice(0, rows // _every(entry)),)].astype(mx.float32)))
        out += [np.array(a.astype(mx.float32)) for a in cache.kept_arrays()]
    return out


def _reply(engine, ids, pin=None):
    """hit, the state after the prefill, and 16 greedy tokens."""
    s, hit = engine.start(ids, 16, None, 0, pin=pin)
    state = _state(engine, len(ids))
    out = list(s)
    s.close()
    return hit, state, out


def _same(got, want):
    assert got[0] == want[0]
    for x, y in zip(got[1], want[1], strict=True):
        np.testing.assert_array_equal(x, y)
    assert got[2] == want[2]


def test_the_random_model_fills_its_caches(tiny):
    engine = _engine(tiny)
    _run(engine, _ids(tiny, 100, 1))
    for cache in (engine.cache, engine.head_cache):
        assert all(float(mx.abs(getattr(e[0], e[1]).astype(mx.float32)).max()) > 0 for e in cache._positional)


@pytest.mark.parametrize("pin", [None, 64], ids=["no pin", "the other agent leaves at the pin"])
@pytest.mark.parametrize("other_len", [200, 900], ids=["other agent short", "other agent long"])
def test_a_parked_conversation_comes_back_as_if_never_cut(tiny, tmp_path, other_len, pin):
    """A, then another agent B sharing only its start, then A's next turn: A reads back from disk, and both caches
    and the next tokens equal a run where B never came. A short B overwrites only part of A, and only that part is
    written. B leaving exactly at a snapshot (the pin) rewrites the draft head's row before it, which comes back too."""
    a = _ids(tiny, 700, 1)
    b = a[:64] + _ids(tiny, other_len - 64, 2)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(tiny)
    _run(plain, a, pin=pin)
    want = _reply(plain, a2, pin=pin)

    parked = _engine(tiny, tmp_path)
    _run(parked, a, pin=pin)
    _run(parked, b, pin=pin)
    assert parked.last["park"]["parked"] == 699
    written = parked.park.stats["written"]
    got = _reply(parked, a2, pin=pin)
    _same(got, want)
    assert got[0] == 699 and parked.last["park"]["restored"] == 699

    def bytes_of(lo, hi):  # A's rows for positions [lo, hi) in both caches; the draft head's run one behind
        n = 0
        for c, lag in ((parked.cache, 0), (parked.head_cache, 1)):
            for entry in c._positional:
                a_, e = getattr(entry[0], entry[1]), _every(entry)
                n += max((hi - lag) // e - -(-(lo - lag) // e), 0) * a_.nbytes // a_.shape[entry[2]]
        return n

    if other_len == 200:  # B and its reply reach about 460 rows: A's rows past them stayed in the slot
        assert 0 < written < bytes_of(64, 699) * 0.7
    else:
        assert written >= bytes_of(64, 699)  # all of A past the start B shares


def test_a_conversation_that_went_on_from_its_reply_comes_back(tiny, tmp_path):
    """A's second turn starts at the end of A's first reply, so rows the reply wrote are parked with it."""
    a = _ids(tiny, 700, 1)
    b = a[:64] + _ids(tiny, 836, 2)

    def turn(engine, ids):
        hit, out = _run(engine, ids)
        engine.keep_reply(ids + out)
        return hit, ids + out

    def two_turns(engine):
        _, replied = turn(engine, a)
        a2 = replied + _ids(tiny, 40, 3)
        assert turn(engine, a2)[0] == len(replied) - 1
        return a2 + _ids(tiny, 40, 4)

    plain = _engine(tiny)
    a3 = two_turns(plain)
    want = _reply(plain, a3)
    engine = _engine(tiny, tmp_path)
    two_turns(engine)
    turn(engine, b)
    _same(_reply(engine, a3), want)
    assert engine.last["park"]["restored"] == want[0]


def test_two_agents_taking_turns_keep_coming_back(tiny, tmp_path):
    """A, B, A, B, A: every return reads back, and A's third turn equals A's turns run alone."""
    a = _ids(tiny, 700, 1)
    b = a[:64] + _ids(tiny, 836, 2)
    a2, b2 = a + _ids(tiny, 40, 3), b + _ids(tiny, 40, 4)
    a3 = a2 + _ids(tiny, 40, 5)
    plain = _engine(tiny)
    for ids in (a, a2):
        _run(plain, ids)
    want = _reply(plain, a3)
    engine = _engine(tiny, tmp_path)
    hits = [_run(engine, ids)[0] for ids in (a, b, a2, b2)]
    assert hits[2:] == [699, 899]
    _same(_reply(engine, a3), want)


@pytest.mark.parametrize("drafts", [True, False], ids=["draft head", "no draft head"])
@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_rows_a_long_reply_overwrites_are_saved_first(tiny, tmp_path, drafts, sampled):
    """B's prompt is short and its reply runs far over A's rows, past the first ones saved ahead of it."""
    from breakaway.speculative import Sampling

    parts = (tiny[0], tiny[1] if drafts else None, tiny[2])
    a = _ids(tiny, 700, 1)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(parts)
    _run(plain, a)
    want = _reply(plain, a2)
    engine = _engine(parts, tmp_path)
    _run(engine, a)
    _run(engine, a[:64] + _ids(tiny, 136, 2), n=400, sampling=Sampling() if sampled else None)
    _same(_reply(engine, a2), want)


def test_a_reply_resumed_over_parked_rows_saves_them_first(tiny, tmp_path):
    """B's reply is closed and goes on after tokens fed by the caller, which run past the rows saved ahead of it."""
    a = _ids(tiny, 700, 1)
    b, a2, fed = a[:64] + _ids(tiny, 136, 2), a + _ids(tiny, 40, 3), _ids(tiny, 40, 4)
    plain = _engine(tiny)
    _run(plain, a)
    want = _reply(plain, a2)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    s, _ = engine.start(b, 400, None, 0)
    out = [next(s) for _ in range(225)]
    s.close()
    s = engine.resume(len(b) + len(out) + len(fed), [out[-1], *fed], 100, None, 1)
    assert len(list(s)) == 100
    _same(_reply(engine, a2), want)


def test_a_request_cancelled_in_its_prefill_leaves_the_parked_conversation_whole(tiny, tmp_path, monkeypatch):
    from breakaway import speculative as sp

    a = _ids(tiny, 700, 1)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(tiny)
    _run(plain, a)
    want = _reply(plain, a2)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    feed, cancel = sp.feed, threading.Event()

    def cancelled_at_400(model, head, x, cache, *rest):
        out = feed(model, head, x, cache, *rest)
        if cache.position >= 400:
            cancel.set()
        return out

    with monkeypatch.context() as patch:
        patch.setattr(sp, "feed", cancelled_at_400)
        stream, _ = engine.start(a[:64] + _ids(tiny, 836, 2), 8, None, 0, cancel=cancel)
    assert stream is None and 400 <= engine.cache.position < 699
    _same(_reply(engine, a2), want)


def test_a_read_back_keeps_a_snapshot_that_ends_where_it_starts(tiny, tmp_path):
    """B leaves A at the pin, so A's read back starts at the draft head's row 63, the last of its block. The snapshot
    there reads only the rows before it: C, which leaves at the pin too, still starts from it."""
    a = _ids(tiny, 700, 1)
    c = a[:64] + _ids(tiny, 136, 4)
    plain = _engine(tiny)
    _run(plain, a, pin=64)
    want = _reply(plain, c, pin=64)
    assert want[0] == 64
    engine = _engine(tiny, tmp_path)
    for ids in (a, a[:64] + _ids(tiny, 136, 2), a + _ids(tiny, 40, 3)):
        _run(engine, ids, pin=64)
    assert engine.last["park"]["restored"] == 699
    _same(_reply(engine, c, pin=64), want)


def test_a_snapshot_that_no_longer_restores_does_not_stop_a_read_back(tiny, tmp_path):
    """The slot's snapshot at 660 is within the floor of parked A's 699 tokens, but its rows are gone."""
    a = _ids(tiny, 700, 1)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    _run(engine, a[:64] + _ids(tiny, 136, 2))
    _run(engine, a[:680] + _ids(tiny, 40, 4), pin=660)
    engine.cache.restores.append(100)
    assert _run(engine, a + _ids(tiny, 40, 3))[0] == 699


def test_the_cap_never_drops_the_conversation_being_read_back(tiny, tmp_path):
    """A cap that B's rows push past while A is read back drops B, not A."""
    a = _ids(tiny, 700, 1)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(tiny)
    _run(plain, a)
    want = _reply(plain, a2)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    _run(engine, a[:64] + _ids(tiny, 836, 2))
    engine.park.cap = engine.park.parked[0].bytes + 1
    _same(_reply(engine, a2), want)
    assert "restore_error" not in engine.last["park"]


@pytest.mark.parametrize("left", [0, 0.5], ids=["nothing left", "cut short"])
def test_a_failed_read_back_reads_the_prompt_again(tiny, tmp_path, left):
    """A parked file cut to part of its length: the request reads A's prompt again from the shared start and answers
    the same, whatever was read before the failure."""
    a = _ids(tiny, 700, 1)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(tiny)
    _run(plain, a)
    want = _reply(plain, a2)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    _run(engine, a[:64] + _ids(tiny, 836, 2))
    fd = engine.park.parked[0].file.fileno()
    os.truncate(fd, int(os.fstat(fd).st_size * left))
    hit, state, out = _reply(engine, a2)
    assert "restore_error" in engine.last["park"] and hit < 64
    assert out == want[2]


@pytest.mark.parametrize("fault", ["error", "short write", "disk nearly full", "no folder"])
def test_a_failed_write_costs_only_the_parked_conversation(tiny, tmp_path, monkeypatch, fault):
    """A's rows can't be written: B's request answers as without parking, and A's next turn reads its prompt again."""
    from breakaway import park

    a = _ids(tiny, 700, 1)
    b = a[:64] + _ids(tiny, 836, 2)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(tiny)
    _run(plain, a)
    want_b, want_a = _run(plain, b), _run(plain, a2)
    folder = tmp_path / "park"
    if fault == "no folder":
        folder = tmp_path / "file" / "park"  # can't be made: its parent is a file
        folder.parent.touch()
    engine = _engine(tiny, folder)
    _run(engine, a)
    pwrite = os.pwrite

    def fails(fd, data, at):
        if fault == "error":
            raise OSError(28, "No space left on device")
        return pwrite(fd, data[: len(data) // 2], at)

    with monkeypatch.context() as patch:
        if fault == "disk nearly full":
            patch.setattr(park, "FREE", 1 << 62)
        elif fault != "no folder":
            patch.setattr(os, "pwrite", fails)
        assert _run(engine, b) == want_b
    assert "write_error" in engine.last["park"] and engine.park.parked == []
    assert _run(engine, a2) == want_a


def test_a_prefill_that_fails_leaves_no_row_claimed(tiny, tmp_path, monkeypatch):
    """C shares 500 tokens with parked A, and its prefill fails over rows B holds: A still comes back whole."""
    from breakaway import speculative as sp

    a = _ids(tiny, 700, 1)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(tiny)
    _run(plain, a)
    want = _reply(plain, a2)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    _run(engine, a[:64] + _ids(tiny, 836, 2))
    feed = sp.feed

    def fails(model, head, x, cache, *rest):
        if cache.position >= 128:
            raise MemoryError
        return feed(model, head, x, cache, *rest)

    with monkeypatch.context() as patch:
        patch.setattr(sp, "feed", fails)
        with pytest.raises(MemoryError):
            engine.start(a[:500] + _ids(tiny, 100, 4), 8, None, 0)
    _same(_reply(engine, a2), want)


def test_the_open_blocks_row_is_saved_and_given_up(tmp_path):
    """A write that ends inside a block also rewrites that block's row. The conversation parked there gets its own row
    back even when the writer holds the same tokens up to and past that point."""
    from breakaway.park import Park

    ids = tuple(range(101))
    rows, blocks = mx.arange(1, 101).reshape(1, 100, 1), mx.arange(1, 26).reshape(1, 25, 1)
    want = np.array(rows), np.array(blocks)
    cache = SimpleNamespace(rows=mx.array(rows), blocks=mx.array(blocks), restores=[])
    cache._positional = [(cache, "rows", 1), (cache, "blocks", 1, 4)]
    park = Park(tmp_path, 1 << 30, 8)
    park.wrote("main", 0, 100, ids)
    p = park.park(ids, {"main": SimpleNamespace(position=100)}, None, {"main": cache}, {"main": 0})
    park.save_before({"main": cache}, {"main": (40, 42)}, ids)
    park.wrote("main", 40, 42, ids)
    cache.blocks[:, 10] = 0  # block 10 is rows 40 to 43
    park.restore(p, {"main": cache}, lambda name, n: None)
    np.testing.assert_array_equal(np.array(cache.rows), want[0])
    np.testing.assert_array_equal(np.array(cache.blocks), want[1])


def test_few_conversations_stay_parked(tiny, tmp_path):
    """Each parked conversation holds memory, so past KEEP the shortest go, the first parked of equals."""
    from breakaway.park import KEEP

    engine = _engine(tiny, tmp_path)
    prompts = [_ids(tiny, 200, seed) for seed in range(KEEP + 3)]
    for ids in prompts:
        _run(engine, ids)
    assert [p.ids for p in engine.park.parked] == [tuple(ids[:199]) for ids in prompts[2:-1]]
    assert _run(engine, prompts[2] + _ids(tiny, 40, 99))[0] == 199


def test_many_short_helpers_leave_the_long_conversation_parked(tiny, tmp_path):
    """More helpers than KEEP run before A returns: A, parked first and the longest, is still there."""
    from breakaway.park import KEEP

    a = _ids(tiny, 700, 1)
    a2 = a + _ids(tiny, 40, 3)
    plain = _engine(tiny)
    _run(plain, a)
    want = _reply(plain, a2)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    for seed in range(10, 12 + KEEP):
        _run(engine, a[:64] + _ids(tiny, 136, seed))
    assert len(engine.park.parked) == KEEP
    _same(_reply(engine, a2), want)


@pytest.fixture
def clock(monkeypatch):
    """The parking code's clock, stopped at clock.now."""
    from breakaway import park

    c = SimpleNamespace(now=0.0, monotonic=lambda: c.now, perf_counter=time.perf_counter)
    monkeypatch.setattr(park, "time", c)
    return c


def test_a_stale_conversation_goes_first_and_only_over_the_limit(tiny, tmp_path, clock):
    """A, the longest, was parked over STALE seconds ago. It stays while there is room, then goes before the fresh,
    shorter helpers."""
    from breakaway.park import KEEP, STALE

    a = _ids(tiny, 700, 1)
    helpers = [a[:64] + _ids(tiny, 136, seed) for seed in range(10, 11 + KEEP)]
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    _run(engine, helpers[0])
    clock.now = STALE + 1.0
    for ids in helpers[1:-1]:
        _run(engine, ids)
    assert [p.ids for p in engine.park.parked] == [tuple(ids[:-1]) for ids in (a, *helpers[:-2])]  # KEEP of them
    _run(engine, helpers[-1])
    assert [p.ids for p in engine.park.parked] == [tuple(ids[:-1]) for ids in helpers[:-1]]


def test_a_conversation_parked_again_is_fresh(tiny, tmp_path, clock):
    """A comes back and is parked again: its time is the second one, so it outlasts more helpers than KEEP."""
    from breakaway.park import KEEP, STALE

    a = _ids(tiny, 700, 1)
    a2 = a + _ids(tiny, 40, 3)
    helpers = [a[:64] + _ids(tiny, 136, seed) for seed in range(10, 12 + KEEP)]
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    _run(engine, helpers[0])
    clock.now = STALE - 1.0
    assert _run(engine, a2)[0] == 699
    _run(engine, helpers[1])
    assert {len(p.ids): p.parked_at for p in engine.park.parked}[739] == clock.now
    clock.now = STALE + 1.0
    for ids in helpers[2:]:
        _run(engine, ids)
    assert len(engine.park.parked) == KEEP
    assert tuple(a2[:-1]) in [p.ids for p in engine.park.parked]


def test_without_parking_the_other_agent_cuts_the_conversation_back(tiny):
    a = _ids(tiny, 700, 1)
    engine = _engine(tiny)
    _run(engine, a)
    _run(engine, a[:64] + _ids(tiny, 836, 2))
    assert _run(engine, a + _ids(tiny, 40, 3))[0] < 64


def test_parked_rows_are_in_a_private_file_without_a_name(tiny, tmp_path):
    """Nothing is left to find or to clean up, however the server ends."""
    a = _ids(tiny, 700, 1)
    engine = _engine(tiny, tmp_path)
    _run(engine, a)
    _run(engine, a[:64] + _ids(tiny, 836, 2))
    (p,) = engine.park.parked
    st = os.fstat(p.file.fileno())
    assert st.st_size > 0 and st.st_nlink == 0 and st.st_mode & 0o777 == 0o600
    assert list(tmp_path.iterdir()) == []
    engine.park.drop(p)
    assert p.file.closed


def test_parking_needs_one_slot(tiny, tmp_path):
    from breakaway.park import Park
    from breakaway.prefix_cache import PrefixCache

    m, h, _ = tiny
    with pytest.raises(ValueError, match="one cache slot"):
        PrefixCache(m, h, max_len=4096, slots=2, park=Park(tmp_path, 1 << 30, 64))


def test_rows_a_smaller_slot_gives_back_are_parked_first(tiny, tmp_path):
    """Under held_cap a short request shrinks the slot, which frees the rows past it: A's rows there go to disk
    first, and A still comes back as if never cut."""
    m = tiny[0]
    m.grow_by = 256
    try:
        a = _ids(tiny, 700, 1)
        a2 = a + _ids(tiny, 40, 3)
        plain = _engine(tiny)
        plain.held_cap = 1024
        _run(plain, a)
        want = _reply(plain, a2)
        engine = _engine(tiny, tmp_path)
        engine.held_cap = 1024
        _run(engine, a)
        _run(engine, a[:64] + _ids(tiny, 136, 2))
        assert engine.cache.capacity < 699  # the slot gave rows back
        _same(_reply(engine, a2), want)
    finally:
        del m.grow_by


def _rise(zeros, folder, n, held=0):
    """How far memory rises over a request that cuts back a conversation, parked if there is a folder, as a share of
    the caches' size. held: references kept to that many cache buffers, whose next write has to copy them."""
    a = _ids(zeros, 1500, 1)
    engine = _engine(zeros, folder, max_len=65536)
    _run(engine, a)
    for cache, part in ((engine.cache, engine.model), (engine.head_cache, engine.head)):
        part.grow(cache, 65536)
    mx.eval(engine.cache.arrays(), engine.head_cache.arrays())
    size = engine.cache.nbytes + engine.head_cache.nbytes
    fields = [getattr(p[0], p[1]) for c in (engine.cache, engine.head_cache) for p in c._positional]
    keep = fields[:held]
    del fields
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    _run(engine, a[:64] + _ids(zeros, 136, 2), n=n)
    rise = mx.get_peak_memory() - before
    del keep
    assert folder is None or engine.park.stats["written"] > 0
    return rise / size


PARKING_RISE = 1 / 8  # of the caches: runs differ by up to 1/22, and copying the main cache's keys adds 2/9


@pytest.mark.parametrize("n", [8, 600], ids=["short reply", "long reply"])
def test_parking_never_copies_the_cache(zeros, tmp_path, n):
    """Writing parked rows reads them through small evaluated pieces between rounds, never while a round is built
    and unfilled: no reference to the cache's buffers outlives a write, so parking adds no copy of them to what the
    same request takes without it. A long reply writes parked rows ahead of itself many times, after rounds whose
    guesses were all accepted."""
    without = _rise(zeros, None, n)
    assert _rise(zeros, tmp_path, n) - without < PARKING_RISE


@pytest.mark.parametrize("held", [1, 6], ids=["one buffer", "every buffer"])
def test_the_parking_check_sees_a_copied_buffer(zeros, tmp_path, held):
    without = _rise(zeros, None, 8)
    assert _rise(zeros, tmp_path, 8, held) - without > PARKING_RISE
