"""Internal switches for changes that are not released yet: each is removed once its change is kept or dropped.

BREAKAWAY_OFF and BREAKAWAY_ON take names from NAMES, separated by commas. Both are read once, at import."""

import os

NAMES = {  # name: whether it is on by default
    "copies": False,  # guess tokens copied from the context
    "early-head": True,  # send the draft head's guesses before building their check after a rejected guess
    "early-ngram": True,  # compute the kept n-gram history before the gather needs it
    "grow": True,  # never hold a cache's old buffers while it grows
    "reply-state": True,  # keep the state after a reply for the next request
    "generation-snapshot": True,  # keep a snapshot at the start of the generation prompt
    "hyper-kernel": True,  # hyper-connection up and mix in one kernel for prompts
    "hyper-read": False,  # the hyper-connection read of a decode round in two launches for 4-bit weights
    "prefill-ahead": True,  # build the next prompt chunk's graph while one runs
    "chunk-4096": False,  # read prompts 4,096 tokens at a time
    "bits-2-6": True,  # fused kernels for 2-bit and 6-bit weights
    "one-gather": True,  # one n-gram table gather a round instead of 48 reads
    "late-yield": True,  # hand tokens out after the next round's guesses are dispatched
    "park": False,  # park idle conversations on disk
    "pool-copy": True,  # copy experts already in the pool into a prompt pass
    "parallel-pages": True,  # read cold n-gram table pages in parallel
    "replay-state": True,  # keep DeltaNet's inputs for a check's rows, not a copy of its state for each
    "warm-pool": True,  # fill the expert pool from the prompt's own routing
    "pool-guess": False,  # guess ahead when experts are read from the file
    "small-draft-head": True,  # a 4-bit draft lm_head of only the short list's rows on small plans
    "pool-shrink": False,  # give back expert slots between requests when memory is short
    "sparse-kernels": True,  # score blocks inside the selection kernel and skip padding picks
    "three-guesses": False,  # allow three guesses a round
    "block-verify": True,  # accept or reject a round's guesses as a block
    "bigger-cache": False,  # keep more conversation in memory on 48 GB
    "tools-on-disk": False,  # save the end-of-tools snapshot on disk
    "turn-start": True,  # keep the prompt's start the same across a new turn
    "indexer-ring": True,  # keep only the last raw rows of the sparse-attention indexer's keys, not every position
    "early-experts": False,  # small Macs: send the picks and the shared expert before the CPU reads the picks
}


def _names(variable: str) -> set[str]:
    names = {name for name in os.environ.get(variable, "").split(",") if name}
    if unknown := names - NAMES.keys():
        raise ValueError(f"{variable}: unknown {', '.join(sorted(unknown))}")
    return names


_ON = ({name for name, default in NAMES.items() if default} | _names("BREAKAWAY_ON")) - _names("BREAKAWAY_OFF")


def on(name: str) -> bool:
    if name not in NAMES:
        raise KeyError(name)
    return name in _ON
