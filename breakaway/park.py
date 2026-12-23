"""Conversations moved to disk when another agent takes the only cache slot, read back when they return.

With one slot, two subagents that take turns cut each other back to the start they share, and each turn reads its
whole conversation again. A parked conversation keeps its token ids, its last snapshot (recurrent and ring state,
in memory) and its positional rows. A row goes to disk only just before something overwrites it, so rows the other
agent never reaches cost no disk. The files have no name and only this user could open them: they hold a
conversation, and they go when the process ends, however it ends. Used only from the worker thread, which owns the
model."""

import errno
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

KEEP = 4  # parked conversations at most: each holds its recurrent state in memory (about 65 MB for Qwen4)
STALE = 1800  # seconds: over KEEP, one parked longer ago than this goes first, however long it is
FREE = 5 << 30  # disk space parking always leaves free
FOLDER = Path.home() / ".breakaway" / "park"
CAP = 8 << 30  # disk the parked conversations may take, in bytes
FLOOR = 8192  # park or read back a conversation only when that saves at least this many tokens of prefill


def common(a: tuple, b: tuple) -> int:
    """Length of the longest shared start of two token sequences."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    x, y = np.asarray(a[:n]), np.asarray(b[:n])
    d = np.flatnonzero(x != y)
    return int(d[0]) if d.size else n


def _cut(spans: list, lo: int, hi: int) -> list:
    """[lo, hi) minus the (sorted, disjoint) spans."""
    out, at = [], lo
    for a, b in spans:
        if b <= at or a >= hi:
            continue
        if a > at:
            out.append((at, a))
        at = max(at, b)
    if at < hi:
        out.append((at, hi))
    return out


def _add(spans: list, lo: int, hi: int) -> list:
    merged = []
    for a, b in sorted([*spans, (lo, hi)]):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _rows(spans: list, every: int, limit: int) -> list:
    """Rows of a field with one row per `every` rows of the part whose rows all lie in the spans, below limit."""
    out = []
    for a, b in spans:
        lo, hi = -(-a // every), min(b // every, limit)
        if hi > lo:
            out.append((lo, hi))
    return out


def _every(entry) -> int:
    return entry[3] if len(entry) > 3 else 1


@dataclass
class _Part:
    """One cache of a parked conversation: each positional field's rows for the part's rows [0, length), in its file.
    A field with one row per `every` rows keeps only complete blocks: an open block's row is rewritten when it
    completes."""

    length: int
    lag: int  # the part's row r depends on tokens [0, r + 1 + lag): the draft head's row r pairs hidden r, token r + 1
    fields: list  # (base offset, slabs before the axis, bytes per row, every, rows) per positional field
    saved: dict = field(default_factory=dict)  # every -> row spans on disk


@dataclass(eq=False)
class Parked:
    ids: tuple
    snapshots: dict  # part name -> Snapshot
    pending: object
    parts: dict  # part name -> _Part
    parked_at: float  # time.monotonic()
    file: object = None  # open and without a name, made by the first write
    bytes: int = 0  # written to its file


class Park:
    """The parked conversations of the one slot, their files, and the cache rows each still holds."""

    def __init__(self, folder: Path, cap_bytes: int, floor: int):
        self.folder, self.cap, self.floor = Path(folder), cap_bytes, floor
        self.parked: list[Parked] = []
        # Per part, what its rows hold: (lo, hi, ids) spans in the part's own rows, row r holding the cache of
        # ids[: r + 1 + lag]; ids None for rows of generated tokens.
        self.rows: dict = {}
        self.stats = {"written": 0, "read": 0}  # bytes over the server's life
        self.last: dict = {}
        self._common: dict = {}

    # -- what the rows hold

    def wrote(self, part: str, lo: int, hi: int, ids) -> None:
        """The part's rows [lo, hi) now hold ids' cache (None: generated tokens)."""
        lo = max(lo, 0)
        if hi <= lo:
            return
        out = []
        for a, b, o in self.rows.get(part, []):
            if b <= lo or a >= hi:
                out.append((a, b, o))
                continue
            if a < lo:
                out.append((a, lo, o))
            if b > hi:
                out.append((hi, b, o))
        out.append((lo, hi, ids))
        merged = []
        for s in sorted(out, key=lambda s: s[0]):
            if merged and merged[-1][2] is s[2] and merged[-1][1] == s[0]:
                merged[-1] = (merged[-1][0], s[1], s[2])
            else:
                merged.append(s)
        self.rows[part] = merged

    def _same(self, o: tuple, p: Parked) -> int:
        key = (id(o), id(p.ids))
        if key not in self._common:
            self._common[key] = (o, common(o, p.ids))  # o kept so its id is not reused while cached
        return self._common[key][1]

    def _held(self, p: Parked, name: str) -> list:
        """Row spans of part `name` that still hold p's cache."""
        part, spans = p.parts[name], []
        for a, b, o in self.rows.get(name, []):
            if o is None:
                continue
            end = min(b, self._same(o, p) - part.lag, part.length)
            if end > a:
                spans = _add(spans, a, end)
        return spans

    @staticmethod
    def _groups(part: _Part) -> dict:
        """every -> how many rows p keeps of the fields with one row per `every` rows of the part."""
        return {f[3]: f[4] for f in part.fields}

    # -- parking

    def park(self, ids: tuple, snapshots: dict, pending, caches: dict, lags: dict) -> Parked:
        """Park the conversation whose last snapshot is `snapshots` (rows stay in the cache until overwritten)."""
        parts, base = {}, 0
        for name, cache in caches.items():
            length = snapshots[name].position
            fields = []
            for entry in cache._positional:
                obj, attr, axis, every = *entry[:3], _every(entry)
                a = getattr(obj, attr)
                slabs = int(np.prod(a.shape[:axis])) if axis else 1
                row = int(np.prod(a.shape[axis + 1 :])) * a.itemsize
                fields.append((base, slabs, row, every, length // every))
                base += slabs * (length // every) * row
            parts[name] = _Part(length, lags[name], fields)
        p = Parked(tuple(ids), dict(snapshots), pending, parts, time.monotonic())
        for q in [q for q in self.parked if q.ids == p.ids]:
            self.drop(q)
        self.parked.append(p)
        return p

    def find(self, ids: list, at_least: int) -> Parked | None:
        """The parked conversation with the longest start of ids, if longer than at_least."""
        best = None
        for p in self.parked:
            n = len(p.ids)
            if at_least < n <= len(ids) - 1 and (best is None or n > len(best.ids)) and tuple(ids[:n]) == p.ids:
                best = p
        return best

    def drop(self, p: Parked) -> None:
        if p.file is not None:
            p.file.close()
        self.parked = [q for q in self.parked if q is not p]

    # -- rows to and from disk

    def save_before(self, caches: dict, spans: dict, owner, keep: Parked | None = None) -> None:
        """Each part's rows spans[part] = (lo, hi) are about to hold owner's cache (None: generated tokens): write
        what parked conversations still hold there and have not written yet, and label the rows None until wrote()
        says they are filled. keep is never dropped; another whose rows can't be written is."""
        self._common = {}
        # A short call also writes the row of the block it leaves open, so that whole block is given up.
        ends = {n: hi + -hi % max(map(_every, caches[n]._positional)) for n, (_, hi) in spans.items()}
        for p in list(self.parked):
            if p is keep:
                continue
            try:
                for name, (lo, hi) in spans.items():
                    part = p.parts[name]
                    same = min(max(self._same(owner, p) - part.lag, 0), hi) if owner is not None else 0
                    held = self._held(p, name)
                    for every, limit in self._groups(part).items():
                        # Rows the write touches, less those owner writes as p has them.
                        start, end = max(lo, same, 0) // every, min(-(-ends[name] // every), limit)
                        for a, b in _rows(held, every, limit):
                            for x, y in _cut(part.saved.get(every, []), max(a, start), min(b, end)):
                                self._write(p, part, caches[name], every, x, y)
            except OSError as e:  # no disk space, or the folder is gone: its next turn reads its prompt again
                self.last["write_error"] = f"{type(e).__name__}: {e}"[:200]
                self.drop(p)
        self._common = {}
        for name, (lo, _) in spans.items():
            self.wrote(name, lo, ends[name], None)
        self._fit(keep)
        self.last["on_disk"] = max(self.last.get("on_disk", 0), sum(p.bytes for p in self.parked))

    def _write(self, p: Parked, part: _Part, cache, every: int, lo: int, hi: int) -> None:
        """Rows [lo, hi) of the fields with one row per `every` rows of the part."""
        t0 = time.perf_counter()
        n = 0
        self.folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.folder).free < FREE:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        if p.file is None:
            p.file = tempfile.TemporaryFile(dir=self.folder, buffering=0)
        for entry, (base, slabs, row, e, rows) in zip(cache._positional, part.fields, strict=True):
            if e != every:
                continue
            obj, attr, axis = entry[:3]
            a = getattr(obj, attr)
            idx = (slice(None),) * axis + (slice(lo, hi),)
            piece = mx.contiguous(a[idx]).view(mx.uint8)
            mx.eval(piece)
            del a  # no reference to the live buffer outlives this call, so steps keep writing it in place
            buf = np.array(piece, copy=False).reshape(slabs, hi - lo, row)
            for s in range(slabs):
                if os.pwrite(p.file.fileno(), buf[s].tobytes(), base + (s * rows + lo) * row) != buf[s].nbytes:
                    raise OSError("short write to a parked conversation's file")
            n += buf.nbytes
            del piece, buf
        part.saved[every] = _add(part.saved.get(every, []), lo, hi)
        p.bytes += n
        self.stats["written"] += n
        self.last["written"] = self.last.get("written", 0) + n
        self.last["write_ms"] = round(self.last.get("write_ms", 0) + (time.perf_counter() - t0) * 1000, 1)

    def restore(self, p: Parked, caches: dict, grow) -> dict:
        """Put p's rows back into the caches; returns, per part, the lowest row rewritten (its length if none).
        Before anything is read each part's restores and row labels already say those rows are rewritten, so a
        failure leaves nothing that claims them."""
        self._common = {}
        lowest, need = {}, {}
        for name, part in p.parts.items():
            held = self._held(p, name)
            lowest[name] = part.length
            for every, limit in self._groups(part).items():
                missing = _cut(_rows(held, every, limit), 0, limit)
                for a, b in missing:
                    if _cut(part.saved.get(every, []), a, b):
                        raise LookupError(f"rows {a} to {b} of a parked conversation are neither held nor saved")
                    # Up to its last row, block a is open: no snapshot that ends there reads its row.
                    lowest[name] = min(lowest[name], a * every + every - 1)
                need[name, every] = missing
        touched = {n: (lowest[n], p.parts[n].length) for n in p.parts if lowest[n] < p.parts[n].length}
        if touched:
            self.save_before(caches, touched, p.ids, keep=p)
        for name, (lo, _) in touched.items():
            caches[name].restores.append(lo)
        t0 = time.perf_counter()
        n = 0
        for (name, every), spans in need.items():
            part, cache = p.parts[name], caches[name]
            grow(name, part.length)
            for a, b in spans:
                n += self._read(p.file, part, cache, every, a, b)
        for name, (lo, hi) in touched.items():
            self.wrote(name, lo, hi, p.ids)
        self.stats["read"] += n
        self.last.update(read=n, read_ms=round((time.perf_counter() - t0) * 1000, 1), restored=len(p.ids))
        return lowest

    def _read(self, f, part: _Part, cache, every: int, lo: int, hi: int) -> int:
        n = 0
        for entry, (base, slabs, row, e, rows) in zip(cache._positional, part.fields, strict=True):
            if e != every:
                continue
            obj, attr, axis = entry[:3]
            buf = np.empty((slabs, hi - lo, row), dtype=np.uint8)
            for s in range(slabs):
                got = os.preadv(f.fileno(), [memoryview(buf[s]).cast("B")], base + (s * rows + lo) * row)
                if got != (hi - lo) * row:
                    raise OSError("short read from a parked conversation's file")
            a = getattr(obj, attr)
            shape = (*a.shape[:axis], hi - lo, *a.shape[axis + 1 :])
            piece = mx.array(buf).view(a.dtype).reshape(shape)
            a[(slice(None),) * axis + (slice(lo, hi),)] = piece
            mx.eval(a)
            n += buf.nbytes
            del a, piece, buf
        return n

    def _fit(self, keep: Parked | None = None) -> None:
        """At most KEEP conversations: over that, those parked more than STALE seconds ago go first, the oldest first,
        then the shortest, which is the cheapest to read again. At most cap bytes of files, the first parked dropped
        first. Never keep."""
        others = [p for p in self.parked if p is not keep]  # in the order they were parked
        while len(others) > KEEP:
            stale = time.monotonic() - others[0].parked_at > STALE
            p = others[0] if stale else min(others, key=lambda p: len(p.ids))
            others.remove(p)
            self.drop(p)
        while others and sum(p.bytes for p in self.parked) > self.cap:
            self.drop(others.pop(0))
