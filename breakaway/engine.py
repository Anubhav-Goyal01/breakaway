"""The model interface that generation, speculation and serving use; breakaway.runtime.Runtime implements it."""

from typing import Any, Protocol

import mlx.core as mx

from breakaway.switches import on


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


PREFILL_CHUNK = 4096 if on("chunk-4096") else 2048


def builds_ahead(model: LanguageModel, cache: Cache, rows: int) -> bool:
    """Whether the next `rows` tokens' graph can be built while the GPU runs the ones before. Growing the cache then
    would copy buffers the running chunk still holds."""
    return (
        on("prefill-ahead")
        and getattr(model, "builds_ahead", False)
        and min(cache.position + rows, cache.max_len) <= cache.capacity
    )


def prefill(
    model: LanguageModel,
    tokens: mx.array,
    cache: Cache,
    chunk: int = PREFILL_CHUNK,
    wait: bool = True,
    then: int = 0,
    cancel=None,
) -> mx.array | None:
    """Run a prompt (1, S) in chunks to bound peak memory; return the last position's logits (1, 1, vocab).
    wait=False: the last chunk is dispatched but not waited for. then: how many tokens the caller feeds next; if they
    can be built meanwhile, the last chunk is left running for them.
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
    chunks = [tokens[:, start : start + chunk] for start in range(0, S, chunk)]
    if on("prefill-ahead"):
        mx.eval(chunks)  # read on the host while a chunk runs, a slice would wait behind it
    for i, ids in enumerate(chunks):
        last = model.forward(ids, cache, last_logits=True)[:, -1:]
        if on("prefill-ahead"):
            mx.synchronize()  # the chunk before holds the cache's buffers until it ends: writing them now copies them
        after = chunks[i + 1].shape[1] if i + 1 < len(chunks) else then
        if (after and builds_ahead(model, cache, after)) or (i + 1 == len(chunks) and not wait):
            mx.async_eval(last)
        else:
            mx.eval(last)  # left lazy, every chunk's activations would be alive at once
    return last
