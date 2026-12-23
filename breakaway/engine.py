"""The model interface that generation, speculation and serving use; breakaway.runtime.Runtime implements it."""

from typing import Any, Protocol

import mlx.core as mx


class Cache(Protocol):
    """One sequence's state. The next token goes at `position`; `capacity` grows toward `max_len`."""

    position: int
    max_len: int
    capacity: int


class LanguageModel(Protocol):
    """A model as generation, speculation and serving see it."""

    vocab_size: int

    def make_cache(self, max_len: int | None = None) -> Cache:
        """A cache for up to max_len tokens; growing it raises MemoryError when memory runs short."""

    def forward(
        self,
        tokens: mx.array,
        cache: Cache,
        keep_steps: bool = False,
        with_hidden: bool = False,
        inputs: tuple = (),
        last_logits: bool = False,
    ) -> mx.array:
        """Run tokens (1, S) at cache.position and advance it; evaluating the (1, S, vocab) logits updates it.

        keep_steps: record per-token state so keep() can later cut the call back to its first tokens.
        with_hidden: return (logits, hidden states). inputs: extra per-token arrays the model reads
        (a draft head gets the main model's hidden states). last_logits: only the last position is read.
        """

    def snapshot(self, cache: Cache) -> Any:
        """The cache's current state, unaffected by later forward calls."""

    def restore(self, cache: Cache, snapshot: Any) -> None:
        """Put the cache back to the snapshot's position and state."""


PREFILL_CHUNK = 2048


def prefill(
    model: LanguageModel,
    tokens: mx.array,
    cache: Cache,
    chunk: int = PREFILL_CHUNK,
    wait: bool = True,
    cancel=None,
) -> mx.array | None:
    """Run a prompt (1, S) in chunks to bound peak memory; return the last position's logits (1, 1, vocab).
    wait=False: the last chunk is dispatched but not waited for.
    cancel: an event that a model run a layer at a time also checks between layers. If that stops it, the result is
    None and cache.position tells how far it got."""
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    if getattr(model, "layer_major", False):
        last = model.prefill(tokens, cache, chunk, cancel)
        if wait and last is not None:
            mx.eval(last)
        return last
    S = tokens.shape[1]
    last = None
    for start in range(0, S, chunk):
        last = model.forward(tokens[:, start : start + chunk], cache, last_logits=True)[:, -1:]
        if wait or start + chunk < S:
            mx.eval(last)  # left lazy, every chunk's activations would be alive at once
        else:
            mx.async_eval(last)
    return last
