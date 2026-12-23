"""Hash constants for Qwen4's n-gram embedding tables: prime row counts and splitmix64 multipliers."""

# The constants, and how rows and multipliers follow from them, are adapted, with changes, from Qwen4's original code,
# Copyright Alibaba Cloud, Apache-2.0 (LICENSES/Apache-2.0.txt). The rest is MIT.

import math

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1, M2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
LAYER_SEED_STEP = 10007


def is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def primes_after(start: int, count: int) -> list[int]:
    out, p = [], start
    while len(out) < count:
        p += 1
        if is_prime(p):
            out.append(p)
    return out


def table_rows(vocab_base: int, n_tables: int, ple_index: int) -> list[int]:
    """Row counts of the n-gram tables of the ple_index-th PLE layer."""
    primes = primes_after(vocab_base - 1, (ple_index + 1) * n_tables)
    return primes[ple_index * n_tables :]


def splitmix64(v: int) -> int:
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * M1) & MASK64
    v = ((v ^ (v >> 27)) * M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def multipliers(vocab_size: int, ngram_size: int, seed: int) -> list[int]:
    """Odd multipliers, small enough that token * multiplier fits in int64."""
    half = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    return [2 * (splitmix64((seed + GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(ngram_size)]


def table_offsets(rows: list[int]) -> list[int]:
    """Start row of each table if the tables were stacked into one."""
    out, total = [], 0
    for r in rows:
        out.append(total)
        total += r
    return out


def layer_seed(seed: int, ple_index: int) -> int:
    return seed + LAYER_SEED_STEP * ple_index
