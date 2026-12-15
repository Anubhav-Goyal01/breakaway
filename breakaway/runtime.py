"""Engine machinery shared by every model: the cache, forward, the compiled
one-token step, snapshot and restore.

A model subclasses `Runtime` (with nn.Module) and provides only its own parts:

- `new_states(capacity)`: its per-layer state objects with every buffer allocated
  for `capacity` positions. States are dataclasses (nesting and lists allowed)
  whose array fields are marked `positional(axis)`, `recurrent()` or `ring()`:
    positional: row p holds position p, for every position (full attention keys
      and values), along `axis`. Rolling back is just moving the position: rows
      past it are always written again before they are read. Snapshots do not
      keep them. The runtime grows them (below).
    recurrent: a summary of all past tokens (a linear-attention state, a
      convolution's last inputs). Snapshots keep them.
    ring: slots reused as positions advance (sliding-window attention with a ring
      buffer: position p in slot p % window). A guessed token overwrites a slot that
      still holds an older in-window token, which moving the position back cannot
      restore, so snapshots keep the whole buffer. Marking such a buffer
      positional would make restore silently wrong (tests/test_runtime.py).
- `__call__(tokens, states, pos, variant=None)`: the forward pass. `pos` is the
  position of the first token: a Python int on the prompt path, a (1,) int32
  array inside a compiled short step (S in `compiled_lengths`: one token, or a
  few guessed tokens to check at once).
- `decode_variant(position, capacity)`: anything besides shapes the compiled
  step must be specialized on, for a step whose last token is at `position`
  (default: nothing). One compiled function is built per (capacity, variant, S).
- `options` with `compile_decode` (default True).
- `max_context`: the longest sequence the model supports.
- `default_context`: make_cache's cap when none is given. Set only once the model
  passes its quality bar at that length; until then callers pass max_len.

Positional buffers grow with the sequence instead of being reserved up front: a
cache starts with `grow_by` rows and `forward` extends every positional field to
the next multiple of `grow_by` before a call would pass the end, up to the cache's
`max_len`. Before each growth it checks the OS's available memory, and raises
MemoryError instead of growing into swap. So the practical limit is the machine's
free memory, not a number fixed when the cache is made.
"""

import contextlib
import contextvars
import functools
import os
import re
import subprocess
import weakref

from dataclasses import dataclass, field, fields, is_dataclass

import mlx.core as mx

GROW_BY = 8192  # positional buffers grow by this many rows at a time
MEMORY_RESERVE = 2 << 30  # left free after a growth: activations, other programs

POSITIONAL, RECURRENT, RING = "positional", "recurrent", "ring"
KEPT_BY_SNAPSHOTS = (RECURRENT, RING)


def positional(axis: int):
    """A state field with one row per position along `axis`; rolled back by moving
    the position, grown by the runtime."""
    return field(default=None, metadata={"kind": POSITIONAL, "axis": axis})


def recurrent():
    """A state field that summarises all past tokens; snapshots keep it."""
    return field(default=None, metadata={"kind": RECURRENT})


def ring():
    """A state field whose slots are reused as positions advance (a ring buffer);
    snapshots keep the whole buffer."""
    return field(default=None, metadata={"kind": RING})


# Set while a call keeps per-token values of its kept fields (Runtime.forward(...,
# keep_steps=True)); models read it with keeping_steps().
_KEEPING = contextvars.ContextVar("keeping_steps", default=False)


# Set while a short call (2 to max(compiled_lengths) tokens) must compute each row as
# a one-token call would, bit for bit (options.exact_short_calls). Exact for 2 to 4
# tokens; longer calls still differ in places (Qwen4Options.exact_short_calls).
_ROWWISE = contextvars.ContextVar("one_row_at_a_time", default=False)


def one_row_at_a_time() -> bool:
    """Whether the call being built must give each token's row exactly what a
    one-token call gives. Ops whose rounding depends on the row count (quantized and
    float32 matmuls, top-k over several rows, packed kernels) then run per row.
    Checking guessed tokens this way accepts exactly what one-token greedy decoding
    would emit, at the cost of reading those weights once per row."""
    return _ROWWISE.get()


@functools.lru_cache(maxsize=256)
def index_range(start: int, stop: int | None = None, step: int = 1) -> mx.array:
    """mx.arange(start, stop, step) as int32, built and evaluated once per arguments.
    A decode step needs the same index ranges every token; built in the step, each
    is an Arange kernel launch per token (Qwen4: 160 per step). Inside a compiled
    step the cached array is a constant input."""
    out = mx.arange(start, stop, step, dtype=mx.int32) if stop is not None else mx.arange(start, dtype=mx.int32)
    mx.eval(out)
    return out


@contextlib.contextmanager
def rows_apart(on: bool = True):
    """Within this block, build as one_row_at_a_time() calls do (each row as a
    one-token call computes it), if `on`. For parts of a call whose output must
    not depend on the row count while the rest stays batched."""
    token = _ROWWISE.set(on or _ROWWISE.get())
    try:
        yield
    finally:
        _ROWWISE.reset(token)


# Set while a call must also return the model's hidden state per token
# (Runtime.forward(..., with_hidden=True)).
_HIDDEN = contextvars.ContextVar("returning_hidden", default=False)


# Set while only the last row's logits are needed (a prompt fed in chunks: Runtime.forward(...,
# last_logits=True)). Hidden states are still returned for every row; only the vocab projection is cut.
_LAST_LOGITS = contextvars.ContextVar("last_logits", default=False)


def last_logits_only() -> bool:
    """Whether the model's __call__ may score only the last row (the others' logits are never read)."""
    return _LAST_LOGITS.get()


def returning_hidden() -> bool:
    """Whether the model's __call__ must return (logits, hidden): hidden is whatever
    per-token state a draft head of this model reads (model-specific)."""
    return _HIDDEN.get()


def keeping_steps() -> bool:
    """Whether the call being built must record, for every recurrent and ring field
    it writes, the field's value after each of its tokens but the last
    (record_steps)."""
    return _KEEPING.get()


def record_steps(state, name: str, steps: mx.array) -> None:
    """For a call of S tokens: steps (S - 1, ...) is field `name` of `state` after
    each of its first S - 1 tokens (the field itself holds the value after all S)."""
    state.__dict__.setdefault("_steps", {})[name] = steps


def window_steps(full: mx.array, length: int, axis: int = 1) -> mx.array:
    """Steps of a field that keeps the last `length` inputs along `axis`: `full` is
    the past window followed by the call's S new inputs, so after token t the field
    is full[t : t + length]. Returns (S - 1, ...)."""
    S = full.shape[axis] - length
    idx = [slice(None)] * full.ndim
    out = []
    for t in range(1, S):
        idx[axis] = slice(t, t + length)
        out.append(full[tuple(idx)])
    return mx.stack(out)


def _fields(states):
    """(object, field) of every marked array field, in a fixed order."""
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
    """(object, field name) of every marked array field, in a fixed order."""
    for obj, f in _fields(states):
        if kinds is None or f.metadata["kind"] in kinds:
            yield obj, f.name


def state_arrays(states, kinds=None) -> list[mx.array]:
    return [getattr(obj, name) for obj, name in _slots(states, kinds)]


def set_state_arrays(states, arrays, kinds=None) -> None:
    slots = list(_slots(states, kinds))
    if len(slots) != len(arrays):
        raise ValueError(f"{len(arrays)} arrays for {len(slots)} state fields")
    for (obj, name), a in zip(slots, arrays):
        setattr(obj, name, a)


def _collect_steps(states) -> list[mx.array]:
    """The per-token values recorded for every kept field, in snapshot order."""
    out = []
    for obj, name in _slots(states, KEPT_BY_SNAPSHOTS):
        recorded = obj.__dict__.get("_steps", {})
        if name not in recorded:
            raise NotImplementedError(f"{type(obj).__name__}.{name} recorded no per-token values (record_steps)")
        out.append(recorded.pop(name))
    return out


def _empty_like(states):
    """The same structure with every marked array field set to None."""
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


@dataclass(eq=False)  # identity hash: the runtime keeps a weak set of its caches (_prune_steps)
class Cache:
    """Everything one sequence needs to continue: the position and every layer's state."""

    max_len: int
    states: list
    position: int = 0
    restores: list[int] = field(default_factory=list, repr=False)  # positions restored to, in order
    # After forward(..., keep_steps=True): (first position, tokens, per-token kept arrays).
    pending: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        # The state layout is fixed for the cache's life: find the fields once, not
        # on every token (walking the dataclasses cost ~0.5 ms of Python per step).
        self._all = list(_slots(self.states))
        self._kept = list(_slots(self.states, KEPT_BY_SNAPSHOTS))
        self._positional = [(o, f.name, f.metadata["axis"]) for o, f in _fields(self.states)
                            if f.metadata["kind"] == POSITIONAL]

    @property
    def capacity(self) -> int:
        """Positions the buffers hold now (at most max_len)."""
        if not self._positional:
            return self.max_len
        obj, name, axis = self._positional[0]
        return getattr(obj, name).shape[axis]

    def arrays(self) -> list[mx.array]:
        return [getattr(obj, name) for obj, name in self._all]

    def set_arrays(self, arrays) -> None:
        for (obj, name), a in zip(self._all, arrays, strict=True):
            setattr(obj, name, a)

    def kept_arrays(self) -> list[mx.array]:
        """What a snapshot keeps: recurrent and ring fields."""
        return [getattr(obj, name) for obj, name in self._kept]

    def set_kept_arrays(self, arrays) -> None:
        for (obj, name), a in zip(self._kept, arrays, strict=True):
            setattr(obj, name, a)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.arrays())


@dataclass(frozen=True)
class Snapshot:
    """A position and the recurrent and ring state at it. Positional buffers are not
    kept: keeping a reference would also stop the next step from writing them in
    place, forcing a copy of every buffer. Ring buffers are kept, so the next write
    copies them once; they are window-sized."""

    position: int
    arrays: tuple = field(repr=False)
    restores_seen: int = 0  # len(cache.restores) when taken


def available_memory() -> int:
    """Bytes the OS can hand out without swapping: on macOS free, inactive,
    speculative and purgeable pages (vm_stat); on Linux MemAvailable."""
    if os.path.exists("/proc/meminfo"):
        text = open("/proc/meminfo").read()
        return int(re.search(r"MemAvailable:\s+(\d+) kB", text).group(1)) * 1024
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    count = lambda name: int(re.search(name + r":\s+(\d+)", out).group(1))  # noqa: E731
    return page * sum(count(n) for n in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))


class Runtime:
    """The engine interface (breakaway.engine.LanguageModel), shared by every model."""

    max_context: int | None = None
    default_context: int | None = None  # make_cache's cap when none is given
    grow_by: int = GROW_BY
    compiled_lengths: tuple = (1, 2, 3, 4, 8, 16)  # calls of these many tokens use a compiled step
    memory_reserve: int = MEMORY_RESERVE

    def new_states(self, capacity: int) -> list:
        raise NotImplementedError

    def decode_variant(self, position: int, capacity: int):
        return None

    def compiles(self, position: int, S: int, capacity: int) -> bool:
        """Whether a call of S tokens at `position` (S in compiled_lengths) takes the
        compiled step; otherwise the prompt path. A model can keep some calls on the
        prompt path where its compiled form is not held to the same bar."""
        return True

    def available_memory(self) -> int:
        return available_memory()

    def make_cache(self, max_len: int | None = None) -> Cache:
        """A cache for up to max_len tokens (default: the model's default_context).
        Positional buffers start at grow_by rows and grow as the sequence does."""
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
        """Drop the compiled steps of capacities no live cache has (they are keyed by
        capacity; another slot's cache may still be at an old one)."""
        steps = self.__dict__.get("_compiled_steps", {})
        live = {c.capacity for c in self.__dict__.get("_caches", ())}
        for key in [k for k in steps if k[0] not in live]:
            del steps[key]

    def grow(self, cache: Cache, length: int) -> None:
        """Make the positional buffers hold at least `length` positions: the next
        multiple of grow_by, at most max_len. Raises MemoryError, leaving the cache
        as it was, if the OS has too little memory for the grown buffers."""
        old = cache.capacity
        new = min(cache.max_len, -(-length // self.grow_by) * self.grow_by)
        if new <= old:
            return
        # The old and new buffers are both alive during the copy.
        need = sum(getattr(o, n).nbytes for o, n, _ in cache._positional) * new // old
        have = self.available_memory() - self.memory_reserve
        if need > have:
            raise MemoryError(
                f"cache cannot grow to {new} positions: needs {need / 2**30:.1f} GiB, "
                f"{max(have, 0) / 2**30:.1f} GiB available after the reserve"
            )
        grown = []
        for obj, name, axis in cache._positional:
            a = getattr(obj, name)
            pad = list(a.shape)
            pad[axis] = new - old
            setattr(obj, name, mx.concatenate([a, mx.zeros(pad, dtype=a.dtype)], axis=axis))
            grown.append(getattr(obj, name))
        mx.eval(grown)
        self._prune_steps()

    def shrink(self, cache: Cache, length: int) -> None:
        """Give back the positional rows past `length` (rounded up to grow_by): each
        field is copied to a buffer of the new size, one at a time, and the old one
        released, so at most one extra field is alive. The cache must be at or before
        `length` (restore it first). Compiled steps of the old size go only if no other
        live cache has it (_prune_steps)."""
        if cache.position > length:
            raise ValueError(f"cache is at {cache.position}, past {length}: restore it before shrinking")
        new = max(self.grow_by, -(-length // self.grow_by) * self.grow_by)
        if new >= cache.capacity:
            return
        for obj, name, axis in cache._positional:
            a = getattr(obj, name)
            index = [slice(None)] * a.ndim
            index[axis] = slice(0, new)
            b = mx.contiguous(a[tuple(index)])
            mx.eval(b)
            del a
            setattr(obj, name, b)
        self._prune_steps()

    def forward(
        self, tokens: mx.array, cache: Cache, keep_steps: bool = False, with_hidden: bool = False, inputs: tuple = (),
        last_logits: bool = False,
    ):
        """Run `tokens` (1, S) at the cache's position and advance it. keep_steps (S > 1):
        also keep every recurrent and ring field's value after each token, so
        keep(cache, n) can then accept only the first n tokens (checking guesses).
        with_hidden: return (logits, hidden), hidden being what the model's draft
        head reads (returning_hidden). inputs: per-token arrays the model takes
        besides token ids (a draft head: the main model's hidden states), passed to
        its __call__ as `inputs`. last_logits: the logits returned are the last row's only (1, 1, vocab):
        a prompt fed in chunks reads no other row, and scoring the vocab for every row of a 2,048-token
        chunk is ~2 TFLOP and a ~1 GB array thrown away. Applies to the uncompiled path only; a compiled
        short call still returns every row (callers take [:, -1:] either way)."""
        tokens = tokens.astype(mx.int32)
        S = tokens.shape[1]
        if keep_steps and S > max(self.compiled_lengths):
            # Every recurrent field once per token: for a long call, far more memory
            # than the cache itself (Qwen4: 60 MB per token).
            raise ValueError(f"keep_steps is for short calls (at most {max(self.compiled_lengths)} tokens), not {S}")
        keep_steps = keep_steps and S > 1
        cache.pending = None
        if cache.position + S > cache.max_len:
            raise ValueError(f"cache full: {cache.position} + {S} tokens > max_len {cache.max_len}")
        if cache.position + S > cache.capacity:
            self.grow(cache, cache.position + S)
        rowwise = getattr(self.options, "exact_short_calls", False) and 1 < S <= max(self.compiled_lengths)
        mark, row_mark, hid_mark = _KEEPING.set(keep_steps), _ROWWISE.set(rowwise), _HIDDEN.set(with_hidden)
        last_mark = _LAST_LOGITS.set(False)  # never on while a compiled step traces: it would bake the cut in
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
            _ROWWISE.reset(row_mark)
            _HIDDEN.reset(hid_mark)
            _LAST_LOGITS.reset(last_mark)
        hidden = None
        if with_hidden:
            logits, hidden = logits
        if keep_steps:
            cache.pending = (cache.position, S, steps)
        cache.position += S
        # Make the logits depend on the whole new state, so whatever evaluates the
        # logits also computes the state. Left lazy, state the logits don't read
        # would keep each step's version of its buffers queued until something
        # finally read it.
        logits = mx.depends(logits, cache.arrays() + (steps or []))
        return (logits, hidden) if with_hidden else logits

    def keep(self, cache: Cache, n: int) -> None:
        """After forward(..., keep_steps=True) of S tokens: keep only the first n of
        them. Recurrent and ring fields take their value after token n; the position
        moves back (positional rows past it are rewritten by later calls)."""
        if cache.pending is None:
            raise ValueError("keep() needs a forward(..., keep_steps=True) just before it")
        start, S, steps = cache.pending
        cache.pending = None
        if not 1 <= n <= S:
            raise ValueError(f"can keep 1 to {S} tokens, not {n}")
        if n == S:
            return
        cache.set_kept_arrays([s[n - 1] for s in steps])
        cache.position = start + n
        cache.restores.append(cache.position)

    def snapshot(self, cache: Cache) -> Snapshot:
        return Snapshot(cache.position, tuple(cache.kept_arrays()), len(cache.restores))

    def restore(self, cache: Cache, snapshot: Snapshot) -> None:
        # Positional rows before the snapshot's position must be the ones it saw:
        # the cache must not have gone back further than it since it was taken.
        lowest = min([cache.position, *cache.restores[snapshot.restores_seen :]])
        if snapshot.position > lowest:
            raise ValueError(
                f"snapshot at {snapshot.position} is stale: the cache has since been at {lowest} and rewritten"
            )
        cache.set_kept_arrays(snapshot.arrays)
        cache.position = snapshot.position
        cache.restores.append(snapshot.position)

    def clear_compiled(self) -> None:
        """Drop compiled one-token steps, e.g. after swapping a part's code."""
        self.__dict__.pop("_compiled_steps", None)

    def _decode_step(
        self, tokens: mx.array, cache: Cache, keep_steps: bool = False, with_hidden: bool = False, inputs: tuple = ()
    ):
        """A few tokens through a compiled step. The position is an input array, so
        one compiled function serves every position with the same variant and length;
        the state arrays go in and come out, written in place."""
        capacity, S = cache.capacity, tokens.shape[1]
        variant = self.decode_variant(cache.position + S - 1, capacity)
        steps = self.__dict__.setdefault("_compiled_steps", {})
        key = (capacity, variant, S) + (("steps",) if keep_steps else ()) + (("hidden",) if with_hidden else ())
        key += (len(inputs),) if inputs else ()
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
