# SPDX-License-Identifier: Apache-2.0
"""Drafts copied from the context: when the last tokens appeared before, the tokens that followed them.
Ported from oMLX 0.8.8 (https://github.com/jundot/omlx, Apache-2.0, omlx/patches/mlx_lm_mtp/context_copy.py),
whose matching rule follows TensorFold's SuffixLookupProposer (MIT). Changed to copies of one length.
"""

import numpy as np

COPIED = 7  # tokens a copy proposes: with the one before them, an 8-token call
MIN_MATCH = 12  # shorter matches are accepted less often than the draft head's own guesses
MAX_MATCH = 64
CANDIDATES = 32  # earlier places compared, newest first: bounds the time on repetitive text
MISSES = 4  # copies in a row with no token accepted before a pause
PAUSE = 8  # rounds


def _key(a, b, c):
    """Three token ids, under 2**20 each, as one int."""
    return a << 40 | b << 20 | c


class CopyDrafts:
    """One request's tokens, indexed by every three in a row: `ids` in sorted arrays, appended ones in a dict."""

    def __init__(self, ids: list):
        self.ids = list(ids)
        t = np.asarray(self.ids, dtype=np.int64)
        keys = _key(t[:-2], t[1:-1], t[2:])
        order = np.argsort(keys, kind="stable")  # places with one key stay in text order
        self._keys, self._ends = keys[order], order + 2
        self._added: dict[int, list[int]] = {}
        self._misses = self._pause = 0

    def append(self, token: int) -> None:
        ids = self.ids
        ids.append(token)
        if len(ids) >= 3:
            self._added.setdefault(_key(*ids[-3:]), []).append(len(ids) - 1)

    def propose(self) -> list[int]:
        """The COPIED tokens after the longest earlier match of the last tokens, the newest on ties; [] without one."""
        if self._pause:
            self._pause -= 1
            return []
        ids, tail = self.ids, len(self.ids) - 1
        if tail < MIN_MATCH:
            return []
        key = _key(*ids[-3:])
        ends = self._added.get(key, [])[: -CANDIDATES - 1 : -1]
        if len(ends) < CANDIDATES:
            lo, hi = (int(np.searchsorted(self._keys, key, side)) for side in ("left", "right"))
            ends += self._ends[max(lo, hi - CANDIDATES + len(ends)) : hi][::-1].tolist()
        best, longest = 0, MIN_MATCH - 1
        for end in ends:
            if end + COPIED > tail:  # the tail itself, or too close to it to fill a copy
                continue
            length, cap = 3, min(MAX_MATCH, end + 1)
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length > longest:
                best, longest = end, length
                if length == MAX_MATCH:
                    break
        return ids[best + 1 : best + 1 + COPIED] if longest >= MIN_MATCH else []

    def observe(self, accepted: int) -> None:
        """Record how many tokens of the last copy were accepted."""
        self._misses = 0 if accepted else self._misses + 1
        if self._misses == MISSES:
            self._misses, self._pause = 0, PAUSE
