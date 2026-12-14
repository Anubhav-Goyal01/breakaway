"""The interface every model in breakaway provides.

Generation, speculative decoding and serving depend only on this, never on a
model's internals; callers treat caches and snapshots as opaque. The
implementation is shared (breakaway.runtime.Runtime): a model provides its
layers and its cache layout.

    cache = model.make_cache(32768)               # up to 32,768 tokens; buffers grow
    logits = model.forward(prompt_ids, cache)     # (1, S, vocab); cache.position += S
    snap = model.snapshot(cache)                  # cheap: references, no copy
    logits = model.forward(guess_ids, cache)      # try several tokens at once
    model.restore(cache, snap)                    # back to the snapshot's position and state
"""

from typing import Any, Protocol

import mlx.core as mx


class Cache(Protocol):
    position: int  # tokens processed so far; the next token goes here
    max_len: int  # position can never exceed this
    capacity: int  # positions the buffers hold now; grows toward max_len


class LanguageModel(Protocol):
    vocab_size: int

    def make_cache(self, max_len: int | None = None) -> Cache:
        """A cache for one sequence of up to max_len tokens (default: the model's
        default context, if it sets one). Buffers grow as the sequence does; growing raises MemoryError
        when the machine is out of free memory."""

    def forward(self, tokens: mx.array, cache: Cache) -> mx.array:
        """Run tokens (1, S) at cache.position. Returns next-token logits (1, S, vocab)
        and advances cache.position by S. Lazy: nothing runs until the logits are
        evaluated, and evaluating them also brings the cache up to date."""

    def snapshot(self, cache: Cache) -> Any:
        """The cache's current state, unaffected by later forward calls."""

    def restore(self, cache: Cache, snapshot: Any) -> None:
        """Put the cache back to the snapshot's position and state."""


PREFILL_CHUNK = 2048


def prefill(model: LanguageModel, tokens: mx.array, cache: Cache, chunk: int = PREFILL_CHUNK) -> mx.array:
    """Run a prompt (1, S) through `forward` in chunks of `chunk` tokens and return the
    logits for its last position (1, 1, vocab).

    One call over the whole prompt keeps every token's activations alive at once
    (about 1 MB per token for Qwen4), so peak memory grows with prompt length.
    Chunks bound it. Each chunk is evaluated before the next is built; left lazy,
    the whole prompt's graph would be held at once and nothing would be saved.

    2,048 (Qwen4, M5 Pro, 5 interleaved rounds): 1,566 / 1,440 tok/s at 8K / 32K,
    against 1,136 / 1,139 at 512 and 1,631 / 1,366 at 4,096; peak above the
    weights 2.9 / 3.2 GB (512: 1.0 / 1.8; 4,096: 4.4 / 5.0). mlx-lm's generate
    also feeds 2,048, so the long quality test compares like with like.
    """
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    S = tokens.shape[1]
    last = None
    for start in range(0, S, chunk):
        last = model.forward(tokens[:, start : start + chunk], cache, last_logits=True)[:, -1:]
        mx.eval(last)
    return last
