"""Engine machinery shared by every model: the cache, forward, the compiled
one-token step, snapshot and restore.

A model subclasses `Runtime` (with nn.Module) and provides only its own parts:

- `new_states(max_len)`: its per-layer state objects with every buffer allocated.
  States are dataclasses (nesting and lists allowed) whose array fields are marked
  `positional()`, `recurrent()` or `ring()`:
    positional: row p holds position p, for every position (full attention keys
      and values). Rolling back is just moving the position: rows past it are
      always written again before they are read. Snapshots do not keep them.
    recurrent: a summary of all past tokens (a linear-attention state, a
      convolution's last inputs). Snapshots keep them.
    ring: slots reused as positions advance (sliding-window attention with a ring
      buffer: position p in slot p % window). A guessed token overwrites a slot that
      still holds an older in-window token, which moving the position back cannot
      restore, so snapshots keep the whole buffer. Marking such a buffer
      positional would make restore silently wrong (tests/test_runtime.py).
- `__call__(tokens, states, pos, variant=None)`: the forward pass. `pos` is the
  position of the first token: a Python int on the prompt path, a (1,) int32
  array inside the compiled one-token step.
- `decode_variant(position, max_len)`: anything besides shapes the compiled
  one-token step must be specialized on (default: nothing). One compiled function
  is built per (max_len, variant).
- `options` with `compile_decode` (default True).
"""

from dataclasses import dataclass, field, fields, is_dataclass

import mlx.core as mx

POSITIONAL, RECURRENT, RING = "positional", "recurrent", "ring"
KEPT_BY_SNAPSHOTS = (RECURRENT, RING)


def positional():
    """A state field with one row per position; rolled back by moving the position."""
    return field(default=None, metadata={"kind": POSITIONAL})


def recurrent():
    """A state field that summarises all past tokens; snapshots keep it."""
    return field(default=None, metadata={"kind": RECURRENT})


def ring():
    """A state field whose slots are reused as positions advance (a ring buffer);
    snapshots keep the whole buffer."""
    return field(default=None, metadata={"kind": RING})


def _slots(states, kinds=None):
    """(object, field name) of every marked array field, in a fixed order."""
    if isinstance(states, (list, tuple)):
        for s in states:
            yield from _slots(s, kinds)
    elif is_dataclass(states):
        for f in fields(states):
            k = f.metadata.get("kind")
            if k is not None:
                if kinds is None or k in kinds:
                    yield states, f.name
            else:
                yield from _slots(getattr(states, f.name), kinds)


def state_arrays(states, kinds=None) -> list[mx.array]:
    return [getattr(obj, name) for obj, name in _slots(states, kinds)]


def set_state_arrays(states, arrays, kinds=None) -> None:
    slots = list(_slots(states, kinds))
    if len(slots) != len(arrays):
        raise ValueError(f"{len(arrays)} arrays for {len(slots)} state fields")
    for (obj, name), a in zip(slots, arrays):
        setattr(obj, name, a)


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


@dataclass
class Cache:
    """Everything one sequence needs to continue: the position and every layer's state."""

    max_len: int
    states: list
    position: int = 0
    restores: list[int] = field(default_factory=list, repr=False)  # positions restored to, in order

    def __post_init__(self):
        # The state layout is fixed for the cache's life: find the fields once, not
        # on every token (walking the dataclasses cost ~0.5 ms of Python per step).
        self._all = list(_slots(self.states))
        self._kept = list(_slots(self.states, KEPT_BY_SNAPSHOTS))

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


class Runtime:
    """The engine interface (breakaway.engine.LanguageModel), shared by every model."""

    def new_states(self, max_len: int) -> list:
        raise NotImplementedError

    def decode_variant(self, position: int, max_len: int):
        return None

    def make_cache(self, max_len: int) -> Cache:
        states = self.new_states(max_len)
        missing = [f"{type(obj).__name__}.{name}" for obj, name in _slots(states) if getattr(obj, name) is None]
        if missing:
            raise ValueError(f"new_states left state fields unallocated: {missing}")
        cache = Cache(max_len, states)
        mx.eval(cache.arrays())
        return cache

    def forward(self, tokens: mx.array, cache: Cache) -> mx.array:
        tokens = tokens.astype(mx.int32)
        S = tokens.shape[1]
        if cache.position + S > cache.max_len:
            raise ValueError(f"cache full: {cache.position} + {S} tokens > max_len {cache.max_len}")
        if S == 1 and getattr(self.options, "compile_decode", True):
            logits = self._decode_step(tokens, cache)
        else:
            logits = self(tokens, cache.states, cache.position)
        cache.position += S
        # Make the logits depend on the whole new state, so whatever evaluates the
        # logits also computes the state. Left lazy, state the logits don't read
        # would keep each step's version of its buffers queued until something
        # finally read it.
        return mx.depends(logits, cache.arrays())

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

    def _decode_step(self, tokens: mx.array, cache: Cache) -> mx.array:
        """One token through a compiled step. The position is an input array, so one
        compiled function serves every position with the same variant; the state
        arrays go in and come out, written in place."""
        variant = self.decode_variant(cache.position, cache.max_len)
        steps = self.__dict__.setdefault("_compiled_steps", {})
        key = (cache.max_len, variant)
        if key not in steps:
            template = _empty_like(cache.states)

            def step(tokens, pos, *arrays):
                states = _empty_like(template)
                set_state_arrays(states, arrays)
                logits = self(tokens, states, pos, variant)
                return (logits, *state_arrays(states))

            steps[key] = mx.compile(step)
        pos = mx.array([cache.position], dtype=mx.int32)
        logits, *arrays = steps[key](tokens, pos, *cache.arrays())
        cache.set_arrays(arrays)
        return logits
