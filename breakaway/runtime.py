"""Engine machinery shared by every model: the cache, forward, compiled short steps, snapshot, restore.

A model subclasses Runtime (with nn.Module), provides new_states and __call__, and marks its state fields."""

import contextlib
import contextvars
import functools
import os
import re
import subprocess
import weakref
from dataclasses import dataclass, field, fields, is_dataclass

import mlx.core as mx

from breakaway.switches import on

GROW_BY = 8192
MEMORY_RESERVE = 2 << 30

POSITIONAL, RECURRENT, RING, TAIL = "positional", "recurrent", "ring", "tail"
RECORDED = (RECURRENT, RING)  # keep() needs their values after each token
KEPT_BY_SNAPSHOTS = (*RECORDED, TAIL)


def positional(axis: int, every: int = 1):
    """A field with one row per `every` positions along `axis` (row i for positions i * every to i * every + every - 1);
    rolled back by moving the position."""
    return field(default=None, metadata={"kind": POSITIONAL, "axis": axis, "every": every})


def recurrent(replay=None):
    """A field summarising all past tokens; snapshots keep it.

    replay(n, before, *inputs): its value after a call's first n tokens, from the one before the call and the inputs
    record_steps was given."""
    return field(default=None, metadata={"kind": RECURRENT, "replay": replay})


def ring():
    """A ring buffer field; snapshots keep it whole, since moving the position back cannot restore it."""
    return field(default=None, metadata={"kind": RING})


def tail():
    """The rows of the last positions, position p in row p % length, with room for the rows of a short call beside those
    later tokens read: keep() leaves it alone, snapshots keep it whole."""
    return field(default=None, metadata={"kind": TAIL})


_KEEPING = contextvars.ContextVar("keeping_steps", default=False)


_REPLAYING = contextvars.ContextVar("replaying_state", default=False)


_ROWWISE = contextvars.ContextVar("one_row_at_a_time", default=False)


def one_row_at_a_time() -> bool:
    """Whether each row must match a one-token call bit for bit (exact for 2 to 4 tokens)."""
    return _ROWWISE.get()


@functools.lru_cache(maxsize=256)
def index_range(start: int, stop: int | None = None, step: int = 1) -> mx.array:
    """mx.arange as int32, evaluated once per arguments so a step reads it instead of launching an Arange."""
    out = mx.arange(start, stop, step, dtype=mx.int32) if stop is not None else mx.arange(start, dtype=mx.int32)
    mx.eval(out)
    return out


@contextlib.contextmanager
def rows_apart(on: bool = True):
    """If `on`, build this block one row at a time while the rest of the call stays batched."""
    token = _ROWWISE.set(on or _ROWWISE.get())
    try:
        yield
    finally:
        _ROWWISE.reset(token)


_HIDDEN = contextvars.ContextVar("returning_hidden", default=False)


_LAST_LOGITS = contextvars.ContextVar("last_logits", default=False)


_SHORTLIST = contextvars.ContextVar("shortlisting", default=False)


@contextlib.contextmanager
def shortlisting(on: bool):
    """If `on`, a draft head called in this block scores only its draft_ids, in that order."""
    token = _SHORTLIST.set(on)
    try:
        yield
    finally:
        _SHORTLIST.reset(token)


def scoring_shortlist() -> bool:
    """Whether __call__ must score only draft_ids."""
    return _SHORTLIST.get()


def last_logits_only() -> bool:
    """Whether __call__ may score only the last row; hidden states still cover every row."""
    return _LAST_LOGITS.get()


def returning_hidden() -> bool:
    """Whether __call__ must return (logits, hidden), hidden being what this model's draft head reads."""
    return _HIDDEN.get()


def keeping_steps() -> bool:
    """Whether __call__ must record_steps for every recurrent and ring field it writes."""
    return _KEEPING.get()


def replaying_state() -> bool:
    """Whether a field with a replay may record its update's inputs instead of its values."""
    return _REPLAYING.get()


def record_steps(state, name: str, steps: mx.array | tuple) -> None:
    """Record field `name`'s values after each of a call's first S - 1 tokens, as (S - 1, ...), or, if
    replaying_state(), a tuple of the inputs its replay takes."""
    state.__dict__.setdefault("_steps", {})[name] = steps


def window_steps(full: mx.array, length: int, axis: int = 1) -> mx.array:
    """Steps of a field holding the last `length` inputs, from `full` (past window, then the S new inputs)."""
    S = full.shape[axis] - length
    idx = [slice(None)] * full.ndim
    out = []
    for t in range(1, S):
        idx[axis] = slice(t, t + length)
        out.append(full[tuple(idx)])
    return mx.stack(out)


def _fields(states):
    if isinstance(states, (list, tuple)):
        for s in states:
            yield from _fields(s)
    elif is_dataclass(states):
        for f in fields(states):
            if f.metadata.get("kind") is not None:
                yield states, f
            else:
                yield from _fields(getattr(states, f.name))


def _slots(states, kinds=None):
    for obj, f in _fields(states):
        if kinds is None or f.metadata["kind"] in kinds:
            yield obj, f.name


def state_arrays(states, kinds=None) -> list[mx.array]:
    """Every marked array field of `states` (of `kinds`, if given), in a fixed order."""
    return [getattr(obj, name) for obj, name in _slots(states, kinds)]


def set_state_arrays(states, arrays, kinds=None) -> None:
    """Set the fields state_arrays lists, in the same order."""
    slots = list(_slots(states, kinds))
    if len(slots) != len(arrays):
        raise ValueError(f"{len(arrays)} arrays for {len(slots)} state fields")
    for (obj, name), a in zip(slots, arrays):
        setattr(obj, name, a)


def _collect_steps(states) -> list:
    out = []
    for obj, name in _slots(states, RECORDED):
        recorded = obj.__dict__.get("_steps", {})
        if name not in recorded:
            raise NotImplementedError(f"{type(obj).__name__}.{name} recorded no per-token values (record_steps)")
        out.append(recorded.pop(name))
    return out


def _empty_like(states):
    if isinstance(states, (list, tuple)):
        return type(states)(_empty_like(s) for s in states)
    if is_dataclass(states):
        kw = {}
        for f in fields(states):
            if not f.init:
                continue
            v = getattr(states, f.name)
            kw[f.name] = None if f.metadata.get("kind") else _empty_like(v)
        return type(states)(**kw)
    return states


@dataclass(eq=False)  # identity hash: the runtime keeps a WeakSet of its caches
class Cache:
    """One sequence's position and every layer's state."""

    max_len: int
    states: list
    position: int = 0
    restores: list[int] = field(default_factory=list, repr=False)
    pending: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        self._all = list(_slots(self.states))
        self._kept = list(_slots(self.states, KEPT_BY_SNAPSHOTS))
        self._recorded = list(_slots(self.states, RECORDED))
        self._replays = [f.metadata.get("replay") for _, f in _fields(self.states) if f.metadata["kind"] in RECORDED]
        self._positional = [
            (o, f.name, f.metadata["axis"], f.metadata["every"])
            for o, f in _fields(self.states)
            if f.metadata["kind"] == POSITIONAL
        ]

    @property
    def capacity(self) -> int:
        """Positions the buffers hold now, at most max_len."""
        if not self._positional:
            return self.max_len
        obj, name, axis, _ = next(p for p in self._positional if p[3] == 1)
        return getattr(obj, name).shape[axis]

    def arrays(self) -> list[mx.array]:
        return [getattr(obj, name) for obj, name in self._all]

    def set_arrays(self, arrays) -> None:
        for (obj, name), a in zip(self._all, arrays, strict=True):
            setattr(obj, name, a)

    def kept_arrays(self) -> list[mx.array]:
        """What a snapshot keeps: recurrent, ring and tail fields."""
        return [getattr(obj, name) for obj, name in self._kept]

    def set_kept_arrays(self, arrays) -> None:
        for (obj, name), a in zip(self._kept, arrays, strict=True):
            setattr(obj, name, a)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.arrays())


@dataclass(frozen=True)
class Snapshot:
    """Position plus recurrent, ring and tail state; positional buffers are left out so steps write them in place."""

    position: int
    arrays: tuple = field(repr=False)
    restores_seen: int = 0  # len(cache.restores) when taken


def available_memory() -> int:
    """Bytes the OS can hand out without swapping (macOS vm_stat, Linux MemAvailable)."""
    if os.path.exists("/proc/meminfo"):
        text = open("/proc/meminfo").read()
        return int(re.search(r"MemAvailable:\s+(\d+) kB", text).group(1)) * 1024
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    count = lambda name: int(re.search(name + r":\s+(\d+)", out).group(1))
    return page * sum(count(n) for n in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))


class Runtime:
    """breakaway.engine.LanguageModel, shared by every model."""

    max_context: int | None = None
    default_context: int | None = None  # make_cache's cap when none is given
    grow_by: int = GROW_BY
    compiled_lengths: tuple = (1, 2, 3, 4, 8, 16)  # calls of these many tokens use a compiled step
    memory_reserve: int = MEMORY_RESERVE

    def new_states(self, capacity: int) -> list:
        """Per-layer state dataclasses with every marked field allocated for `capacity` positions."""
        raise NotImplementedError

    def decode_variant(self, position: int, capacity: int):
        """What besides shapes a compiled step for a last token at `position` is specialized on."""
        return None

    def compiles(self, position: int, S: int, capacity: int) -> bool:
        """Whether a call of S tokens (S in compiled_lengths) takes the compiled step, not the prompt path."""
        return True

    def available_memory(self) -> int:
        return available_memory()

    def make_cache(self, max_len: int | None = None) -> Cache:
        """A cache for up to max_len tokens (default: default_context), starting at grow_by rows."""
        max_len = max_len or self.default_context
        if not max_len:
            raise ValueError("max_len is required: the model sets no default_context")
        states = self.new_states(min(max_len, self.grow_by))
        missing = [f"{type(obj).__name__}.{name}" for obj, name in _slots(states) if getattr(obj, name) is None]
        if missing:
            raise ValueError(f"new_states left state fields unallocated: {missing}")
        cache = Cache(max_len, states)
        mx.eval(cache.arrays())
        self.__dict__.setdefault("_caches", weakref.WeakSet()).add(cache)
        return cache

    def _prune_steps(self) -> None:
        steps = self.__dict__.get("_compiled_steps", {})
        live = {c.capacity for c in self.__dict__.get("_caches", ())}
        for key in [k for k in steps if k[0] not in live]:
            del steps[key]

    def grow(self, cache: Cache, length: int) -> None:
        """Grow positional buffers to hold `length` positions; MemoryError, cache unchanged, if memory is short."""
        old = cache.capacity
        new = min(cache.max_len, -(-length // self.grow_by) * self.grow_by)
        if new <= old:
            return
        # Fields grow one at a time: the growth so far, plus one field's old buffer and pad beside its new copy.
        sizes = [getattr(o, n).nbytes for o, n, _, _ in cache._positional]
        need = sum(sizes) * (new - old) // old + max(sizes) * new // old
        have = self.available_memory() - self.memory_reserve
        if need > have:
            raise MemoryError(
                f"cache cannot grow to {new} positions: needs {need / 2**30:.1f} GiB, "
                f"{max(have, 0) / 2**30:.1f} GiB available after the reserve. Close other apps and try again."
            )
        for obj, name, axis, every in cache._positional:
            a = getattr(obj, name)
            pad = list(a.shape)
            pad[axis] = -(-new // every) - a.shape[axis]
            b = mx.concatenate([a, mx.zeros(pad, dtype=a.dtype)], axis=axis)
            mx.eval(b)
            del a
            setattr(obj, name, b)
        self._prune_steps()

    def shrink(self, cache: Cache, length: int) -> None:
        """Give back positional rows past `length`, one field at a time so at most one extra copy is alive."""
        if cache.position > length:
            raise ValueError(f"cache is at {cache.position}, past {length}: restore it before shrinking")
        new = max(self.grow_by, -(-length // self.grow_by) * self.grow_by)
        if new >= cache.capacity:
            return
        for obj, name, axis, every in cache._positional:
            a = getattr(obj, name)
            index = [slice(None)] * a.ndim
            index[axis] = slice(0, -(-new // every))
            b = mx.contiguous(a[tuple(index)])
            mx.eval(b)
            del a
            setattr(obj, name, b)
        self._prune_steps()

    def forward(
        self,
        tokens: mx.array,
        cache: Cache,
        keep_steps: bool = False,
        with_hidden: bool = False,
        inputs: tuple = (),
        last_logits: bool = False,
    ):
        """Run `tokens` (1, S) at the cache's position and advance it.

        keep_steps: record recurrent and ring fields after each token, for keep(). with_hidden: (logits, hidden).
        inputs: extra per-token arrays for __call__. last_logits: last row only, on the uncompiled path."""
        tokens = tokens.astype(mx.int32)
        S = tokens.shape[1]
        if keep_steps and S > max(self.compiled_lengths):
            raise ValueError(f"keep_steps is for short calls (at most {max(self.compiled_lengths)} tokens), not {S}")
        keep_steps = keep_steps and S > 1
        cache.pending = None
        if cache.position + S > cache.max_len:
            raise ValueError(f"cache full: {cache.position} + {S} tokens > max_len {cache.max_len}")
        if cache.position + S > cache.capacity:
            self.grow(cache, cache.position + S)
        rowwise = getattr(self.options, "exact_short_calls", False) and 1 < S <= max(self.compiled_lengths)
        mark, row_mark, hid_mark = _KEEPING.set(keep_steps), _ROWWISE.set(rowwise), _HIDDEN.set(with_hidden)
        replay_mark = _REPLAYING.set(on("replay-state"))
        before = [getattr(obj, name) for obj, name in cache._recorded] if keep_steps else []
        last_mark = _LAST_LOGITS.set(False)  # off while a compiled step traces, or the cut is baked in
        try:
            if (
                S in self.compiled_lengths
                and getattr(self.options, "compile_decode", True)
                and self.compiles(cache.position, S, cache.capacity)
            ):
                logits, steps = self._decode_step(tokens, cache, keep_steps, with_hidden, inputs)
            else:
                _LAST_LOGITS.set(last_logits)
                logits = self(tokens, cache.states, cache.position, **({"inputs": inputs} if inputs else {}))
                steps = _collect_steps(cache.states) if keep_steps else None
        finally:
            _KEEPING.reset(mark)
            _REPLAYING.reset(replay_mark)
            _ROWWISE.reset(row_mark)
            _HIDDEN.reset(hid_mark)
            _LAST_LOGITS.reset(last_mark)
        hidden = None
        if with_hidden:
            logits, hidden = logits
        recorded = [a for s in steps or [] for a in (s if isinstance(s, tuple) else (s,))]
        if keep_steps:
            # Only a field that is replayed holds its old value; no kernel writes one in place, so none is copied.
            steps = [(old, *s) if isinstance(s, tuple) else s for old, s in zip(before, steps, strict=True)]
            cache.pending = (cache.position, S, steps)
        cache.position += S
        # Evaluating the logits must also compute the new state; otherwise unread state stays queued.
        logits = mx.depends(logits, cache.arrays() + recorded)
        return (logits, hidden) if with_hidden else logits

    @property
    def splits_steps(self) -> bool:
        """Whether a one-token step can run as begin_step then finish_step."""
        return bool(getattr(self, "split_at", 0)) and getattr(self.options, "compile_decode", True)

    def begin_step(self, token: mx.array, cache: Cache) -> tuple:
        """Dispatch the model's start() of a one-token step; finish_step must follow before anything else
        runs on the cache, since the first split_at layers' state has already moved on."""
        cache.pending = None
        if cache.position + 1 > cache.max_len:
            raise ValueError(f"cache full: {cache.position} + 1 tokens > max_len {cache.max_len}")
        if cache.position + 1 > cache.capacity:
            self.grow(cache, cache.position + 1)
        capacity, head = cache.capacity, cache.states[: self.split_at]
        variant = self.decode_variant(cache.position, capacity)
        steps = self.__dict__.setdefault("_compiled_steps", {})
        key = (capacity, variant, "start")
        if key not in steps:
            template = _empty_like(head)

            def piece(token, pos, *arrays):
                states = _empty_like(template)
                set_state_arrays(states, arrays)
                return (*self.start(token, states, pos, variant), *state_arrays(states))

            steps[key] = mx.compile(piece)
        arrays = state_arrays(head)
        out = steps[key](token.astype(mx.int32), mx.array([cache.position], dtype=mx.int32), *arrays)
        set_state_arrays(head, out[len(out) - len(arrays) :])
        return tuple(out[: len(out) - len(arrays)])

    def finish_step(self, carry: tuple, token: mx.array, cache: Cache, inputs: tuple = ()) -> mx.array:
        """The rest of the step begin_step started: the logits (1, 1, vocab), and the cache advanced."""
        capacity, tail = cache.capacity, cache.states[self.split_at :]
        variant = self.decode_variant(cache.position, capacity)
        steps = self.__dict__.setdefault("_compiled_steps", {})
        key = (capacity, variant, "finish", len(inputs))
        if key not in steps:
            template, n_in, n_carry = _empty_like(tail), len(inputs), len(carry)

            def piece(token, pos, *arrays):
                carry, extra, arrays = arrays[:n_carry], arrays[n_carry : n_carry + n_in], arrays[n_carry + n_in :]
                states = _empty_like(template)
                set_state_arrays(states, arrays)
                return (self.finish(carry, token, states, pos, variant, extra), *state_arrays(states))

            steps[key] = mx.compile(piece)
        pos = mx.array([cache.position], dtype=mx.int32)
        logits, *out = steps[key](token.astype(mx.int32), pos, *carry, *inputs, *state_arrays(tail))
        set_state_arrays(tail, out)
        cache.position += 1
        return mx.depends(logits, cache.arrays())

    def keep(self, cache: Cache, n: int) -> None:
        """After forward(..., keep_steps=True) of S tokens, keep only the first n."""
        if cache.pending is None:
            raise ValueError("keep() needs a forward(..., keep_steps=True) just before it")
        start, S, steps = cache.pending
        cache.pending = None
        if not 1 <= n <= S:
            raise ValueError(f"can keep 1 to {S} tokens, not {n}")
        if n == S:
            return
        for (obj, name), a in zip(cache._recorded, self._after(cache, steps, n), strict=True):
            setattr(obj, name, a)
        cache.position = start + n
        cache.restores.append(cache.position)

    def _after(self, cache: Cache, steps: list, n: int) -> list[mx.array]:
        """The recurrent and ring fields after the first n tokens of the call that recorded `steps`."""
        if not any(isinstance(s, tuple) for s in steps):
            return [s[n - 1] for s in steps]
        replay = self.__dict__.get("_compiled_replay")
        if replay is None:
            rules = cache._replays

            def run(n, recorded):
                return [None if r is None else rule(n, *r) for rule, r in zip(rules, recorded, strict=True)]

            # Compiled, so that a partly accepted round does not build a kernel call per layer.
            replay = self.__dict__["_compiled_replay"] = mx.compile(run)
        replayed = replay(n, [s if isinstance(s, tuple) else None for s in steps])
        return [s[n - 1] if r is None else r for s, r in zip(steps, replayed)]

    def snapshot(self, cache: Cache) -> Snapshot:
        """The cache's position and the recurrent, ring and tail state at it."""
        return Snapshot(cache.position, tuple(cache.kept_arrays()), len(cache.restores))

    def restore(self, cache: Cache, snapshot: Snapshot) -> None:
        """Put the cache back to the snapshot's position and state."""
        # Rows before the snapshot's position are valid only if the cache has not gone back further since.
        lowest = min([cache.position, *cache.restores[snapshot.restores_seen :]])
        if snapshot.position > lowest:
            raise ValueError(
                f"snapshot at {snapshot.position} is stale: the cache has since been at {lowest} and rewritten"
            )
        cache.set_kept_arrays(snapshot.arrays)
        cache.position = snapshot.position
        cache.restores.append(snapshot.position)

    def clear_compiled(self) -> None:
        """Drop compiled steps, e.g. after swapping a part's code."""
        self.__dict__.pop("_compiled_steps", None)
        self.__dict__.pop("_compiled_replay", None)

    def _decode_step(
        self, tokens: mx.array, cache: Cache, keep_steps: bool = False, with_hidden: bool = False, inputs: tuple = ()
    ):
        capacity, S = cache.capacity, tokens.shape[1]
        variant = self.decode_variant(cache.position + S - 1, capacity)
        steps = self.__dict__.setdefault("_compiled_steps", {})
        key = (capacity, variant, S) + (("steps",) if keep_steps else ()) + (("hidden",) if with_hidden else ())
        key += (("shortlist",) if scoring_shortlist() else ()) + ((len(inputs),) if inputs else ())
        if key not in steps:
            template = _empty_like(cache.states)

            n_in = len(inputs)

            def step(tokens, pos, *arrays):
                extra, arrays = arrays[:n_in], arrays[n_in:]
                states = _empty_like(template)
                set_state_arrays(states, arrays)
                out = self(tokens, states, pos, variant, **({"inputs": extra} if n_in else {}))
                kept = _collect_steps(states) if keep_steps else []
                logits, hidden = out if with_hidden else (out, None)
                return (logits, *state_arrays(states), *kept) + ((hidden,) if with_hidden else ())

            steps[key] = mx.compile(step)
        pos = mx.array([cache.position], dtype=mx.int32)
        n = len(cache._all)
        logits, *out = steps[key](tokens, pos, *inputs, *cache.arrays())
        if with_hidden:
            *out, hidden = out
            logits = (logits, hidden)
        cache.set_arrays(out[:n])
        return logits, (out[n:] if keep_steps else None)
