"""The model's cache slots and the snapshots of earlier prompts kept in them, so a follow-up request
feeds only what is new. Used only from the worker thread, which owns the model."""

import itertools
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from breakaway import __version__
from breakaway.switches import NAMES, on


@dataclass
class _Entry:
    ids: tuple
    main: object
    head: object
    pending: object
    pinned: bool = False  # the end of the first turn (the tools): never evicted


@dataclass(eq=False)  # compared by identity (its fields hold arrays)
class _Slot:
    """One cache pair and the snapshots taken in it; a snapshot restores only into its own cache."""

    cache: object
    head_cache: object
    empty: _Entry
    entries: list = field(default_factory=list)
    # The end of the last reply: the state the cache was left with, so it takes no memory until a request moves on.
    reply: _Entry | None = None
    used: int = 0  # when it last served a request (PrefixCache.clock)
    max_len: int = 0  # positions its cache holds
    # The end of its first turn (the tools), 0 before one is taken.
    pin = property(lambda self: max((len(e.ids) for e in self.entries if e.pinned), default=0))
    ends = property(lambda self: [*self.entries, self.reply] if self.reply else self.entries)


DEPTH = 2  # guesses the head chains a round unless --depth says otherwise


class PrefixCache:
    """The model, its cache slots and their prefix caches. Used only from the worker thread."""

    def __init__(
        self,
        model,
        head=None,
        max_len=65536,
        snapshots=8,
        chunk=None,
        slots=2,
        route_after=8192,
        slot_lens=None,
        held_cap=None,
        depth=DEPTH,
        copy_drafts=False,
        park=None,
        tools=None,
    ):
        import mlx.core as mx

        from breakaway.engine import PREFILL_CHUNK

        self.mx, self.model, self.head = mx, model, head
        self.max_len, self.keep, self.chunk = max_len, snapshots, chunk or PREFILL_CHUNK
        self.route_after = route_after
        if depth == 3 and on("three-guesses"):
            if getattr(head, "draft_ids", None) is None:
                raise ValueError("depth 3 needs a draft head that scores its short list of tokens")
        elif depth not in (1, 2):
            raise ValueError(f"depth: 1 or 2, not {depth!r}")
        self.depth = depth
        self.copy_drafts = copy_drafts and head is not None
        self.copies = None  # the current request's CopyDrafts
        self.keep_windows = False  # _divergence: keep the tokens around the split (--log-divergence)
        # slot_lens: slots of different sizes (a long one for the conversation, a short one for
        # side requests); else `slots` slots of max_len.
        lens = list(slot_lens) if slot_lens else [max_len] * max(slots, 1)
        self.max_len = max(lens)
        self.slots = [self._new_slot(n) for n in lens]
        # held_cap: cache rows allocated across all slots; past it, the other slots give rows
        # back, least recently used first.
        self.held_cap = held_cap
        self.slot, self.clock, self.last = self.slots[0], 0, {}
        # park: a breakaway.park.Park, to move a conversation another agent cuts back to disk (one slot only).
        if park is not None and len(self.slots) != 1:
            raise ValueError("parking needs exactly one cache slot")
        self.park = park
        self.tools = tools  # a breakaway.saved_tools.SavedTools, to keep the end of the tools on disk

    def _new_slot(self, n: int) -> _Slot:
        cache = self.model.make_cache(n)
        head_cache = self.head.make_cache(n) if self.head else None
        empty = _Entry((), self.model.snapshot(cache), self.head.snapshot(head_cache) if self.head else None, None)
        return _Slot(cache, head_cache, empty, max_len=n)

    # The slot serving the current request.
    cache = property(lambda self: self.slot.cache)
    head_cache = property(lambda self: self.slot.head_cache)
    empty = property(lambda self: self.slot.empty)
    entries = property(lambda self: self.slot.entries)

    def _choose(self, ids: list, need: int = 0) -> _Slot:
        """The slot holding the longest start of ids, else the least recently used one."""
        P = len(ids)

        def match(slot):
            return max(
                (len(e.ids) for e in slot.ends if len(e.ids) <= P - 1 and tuple(ids[: len(e.ids)]) == e.ids),
                default=0,
            )

        scored = []
        for slot in self.slots:
            if slot.max_len < need:  # too short for this prompt and its reply
                continue
            m = match(slot)
            held = max((len(e.ids) for e in slot.entries), default=0)
            scored.append((m, held - m, slot.used, slot))
        hit, stale, _, slot = max(scored, key=lambda x: (x[0], -x[1], x[2]))
        # Otherwise the shortest slot that fits, then the least recently used, so an unrelated
        # request leaves the conversation's slot warm.
        lru_hit, _, _, lru = min(scored, key=lambda x: (x[3].max_len, x[2]))
        # Leaving the slot inside its first turn, the tools, means another agent, such as a subagent with its
        # own tools: it would cut the conversation back for a start that is cheap to read again.
        if hit == 0 or (stale > self.route_after and (hit - lru_hit <= self.route_after or hit < slot.pin)):
            return lru
        return slot

    def _divergence(self, ids: list) -> dict:
        """Where ids leave the longest prompt (and its reply) the chosen slot has held, and with keep_windows the tokens
        around it."""
        longest = max((e.ids for e in self.slot.ends), key=len, default=())
        if not longest:
            return {}
        n = min(len(ids), len(longest))
        d = next((i for i in range(n) if ids[i] != longest[i]), n)
        out = {"diverge_at": d, "diverge_of": len(longest)}
        if self.keep_windows and d < len(longest):
            window = 24
            out["diverge_window"] = {
                "at": max(d - window, 0),
                "new": list(ids[max(d - window, 0) : d + window]),
                "held": list(longest[max(d - window, 0) : d + window]),
            }
        return out

    def _evict(self, snaps: list) -> set:
        """Indices kept of (length, pinned) snapshots: `keep` unpinned ones, evenly spread over the conversation."""
        left = list(range(len(snaps)))
        while len([i for i in left if not snaps[i][1]]) > max(self.keep, 0):
            ends = [i for i in left[:-1] if snaps[i][0] % self.chunk and not snaps[i][1]]
            if ends:
                left.remove(ends[0])
                continue
            free = [j for j, i in enumerate(left) if not snaps[i][1]]
            if len(free) < 3:
                del left[free[0]]
                continue
            j = min(free[1:-1], key=lambda j: snaps[left[j + 1]][0] - snaps[left[j - 1]][0])
            del left[j]
        return set(left)

    def _rows(self, slot) -> int:
        """Cache rows the slot has allocated (what its memory follows)."""
        return slot.cache.capacity

    def _round(self, n: int) -> int:
        g = self.model.grow_by
        return max(g, -(-n // g) * g)

    def _truncate(self, slot, length: int) -> dict:
        """Cut a slot back to its longest snapshot of at most `length` tokens, its pinned one kept."""
        t0, rows = time.perf_counter(), self._rows(slot)
        keep = max(length, slot.pin)
        kept = [e for e in slot.entries if len(e.ids) <= keep]
        to = max(kept, key=lambda e: len(e.ids), default=slot.empty)
        try:
            self.model.restore(slot.cache, to.main)
            if self.head:
                self.head.restore(slot.head_cache, to.head)
        except ValueError:  # rewritten since: nothing of it is usable
            to, kept = slot.empty, []
            self.model.restore(slot.cache, to.main)
            if self.head:
                self.head.restore(slot.head_cache, to.head)
        slot.entries, slot.reply = [e for e in kept if len(e.ids) <= len(to.ids)], None
        self.model.shrink(slot.cache, len(to.ids))
        if self.head:
            self.head.shrink(slot.head_cache, len(to.ids))
        return {
            "slot": self.slots.index(slot),
            "tokens": len(to.ids),
            "rows_from": rows,
            "rows_to": self._rows(slot),
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _make_room(self, rows: int) -> list:
        """Keep allocated rows within held_cap with `rows` reserved in the current slot."""
        if not self.held_cap:
            return []
        done = []
        if self._rows(self.slot) > self._round(rows):
            t0, before = time.perf_counter(), self._rows(self.slot)
            if self.park is not None:
                self._overwrite(self._round(rows), before, None, head=(self._round(rows), before))
            self.model.shrink(self.cache, rows)
            if self.head:
                self.head.shrink(self.head_cache, rows)
            done.append(
                {
                    "slot": self.slots.index(self.slot),
                    "tokens": None,
                    "rows_from": before,
                    "rows_to": self._rows(self.slot),
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                }
            )
        room = self.held_cap - max(self._rows(self.slot), self._round(rows))
        others = sorted((s for s in self.slots if s is not self.slot), key=lambda s: s.used)
        for slot in others:
            over = sum(self._rows(s) for s in others) - room
            if over <= 0:
                break
            allowed = self._rows(slot) - over  # rows this slot may keep
            g = self.model.grow_by
            done.append(self._truncate(slot, max(allowed // g * g, 0)))
        return done

    def _caches(self) -> dict:
        return {"main": self.cache, **({"head": self.head_cache} if self.head else {})}

    def _overwrite(self, lo: int, hi: int, owner, head: tuple | None = None) -> None:
        """Main rows [lo, hi) are about to hold owner's cache (None: generated tokens); parked rows there go to disk
        first. The draft head writes a row behind: a prompt's [lo - 1, hi - 1), generated tokens up to hi; head
        gives its rows instead."""
        spans = {"main": (lo, hi)}
        if self.head:
            spans["head"] = head or ((lo - 1, hi - 1) if owner is not None else (lo - 1, hi))
        self.park.save_before(self._caches(), spans, owner)

    def _wrote(self, lo: int, hi: int, owner) -> None:
        """Main rows [lo, hi) and the draft head's a row behind hold owner's prompt."""
        self.park.wrote("main", lo, hi, owner)
        if self.head:
            self.park.wrote("head", lo - 1, hi - 1, owner)

    def _valid(self, e: _Entry) -> bool:
        """Whether e's snapshot still restores: the cache has not gone back before it since."""
        seen = e.main.restores_seen
        return e.main.position <= min([self.cache.position, *self.cache.restores[seen:]])

    def _switch(self, ids: list) -> None:
        """Before ids cut the slot back: park the conversation it holds if that leaves at least park.floor of it,
        and read back a parked conversation ids continue if that beats the slot's own match by park.floor."""
        from breakaway.park import common

        park, P = self.park, len(ids)
        park.last = {}
        match = max(
            (
                len(e.ids)
                for e in self.slot.ends
                if len(e.ids) < P and tuple(ids[: len(e.ids)]) == e.ids and self._valid(e)
            ),
            default=0,
        )
        back = park.find(ids, match + park.floor)
        live = max((e for e in self.entries if self._valid(e)), key=lambda e: len(e.ids), default=None)
        if live is not None and len(live.ids) - max(common(tuple(ids), live.ids), match) >= park.floor:
            snaps = {"main": live.main, **({"head": live.head} if self.head else {})}
            park.park(live.ids, snaps, live.pending, self._caches(), {"main": 0, "head": 1})
            park.last["parked"] = len(live.ids)
        if back is None:
            return
        parts = {"main": self.model, "head": self.head}

        def grow(name, n):
            cache = self._caches()[name]
            if cache.capacity < n:
                parts[name].grow(cache, n)

        try:
            park.restore(back, self._caches(), grow)
        except Exception as e:  # noqa: BLE001 - restore has marked what it rewrote: the request reads it again
            park.last["restore_error"] = f"{type(e).__name__}: {e}"[:200]
            park.drop(back)
            return
        for name, cache in self._caches().items():
            snap = back.snapshots[name]
            cache.set_kept_arrays(snap.arrays)
            cache.position = snap.position
        head = self.head.snapshot(self.head_cache) if self.head else None
        self.slot.entries.append(_Entry(back.ids, self.model.snapshot(self.cache), head, back.pending))
        park.drop(back)  # its rows are in the slot again; parking it later writes what is overwritten then

    def _ahead(self) -> None:
        """Before the stream's first step and between steps: parked rows the next positions may overwrite go to disk.
        Called only where no step is built but unfilled, so evaluating cache rows runs nothing early."""
        at = self.cache.position
        if at + 16 > self._saved_to:
            lo, self._saved_to = max(at, self._saved_to), at + 256
            self._overwrite(lo, self._saved_to, None)

    def _rows_before(self, n: int):
        """Each positional field, and the index of its rows for the first n tokens; the draft head is a row behind."""
        for lag, cache in enumerate(self._caches().values()):
            for obj, name, axis, every in cache._positional:
                yield obj, name, (slice(None),) * axis + (slice(0, (n - lag) // every),)

    def _load_tools(self, ids: list, hit: int) -> _Entry | None:
        """The tools' snapshot from disk, put into the slot, if ids start with it and it goes well past hit. None: the
        slot is as it was. The empty snapshot: that failed, and the slot starts over."""
        from breakaway.saved_tools import FLOOR

        saved, n = self.tools.ids, len(self.tools.ids)
        if n - hit < FLOOR or n >= len(ids) or tuple(ids[:n]) != saved:
            return None
        self._restore(self.empty)
        self.slot.entries = []
        try:
            for part, cache in zip((self.model, self.head), self._caches().values()):
                if cache.capacity < n:
                    part.grow(cache, n)
            arrays = self.tools.load(getattr(o, k)[at] for o, k, at in self._rows_before(n))
            if self.park is not None:
                self._overwrite(0, n, saved)
                self._wrote(0, n, None)  # until start() names their owner
            for obj, name, at in self._rows_before(n):
                a = getattr(obj, name)
                a[at] = next(arrays)
                self.mx.eval(a)
            for lag, cache in enumerate(self._caches().values()):
                cache.set_kept_arrays([next(arrays) for _ in cache.kept_arrays()])
                cache.position = n - lag
            pending = next(arrays, None)
        except Exception as e:  # noqa: BLE001 - whatever went wrong, the prompt can still be read from its start
            print(f"breakaway: the saved tools were not used: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            self.tools.forget()
            self._restore(self.empty)
            return self.empty
        e = _Entry(saved, self.model.snapshot(self.cache), self._head_snapshot(), pending, pinned=True)
        self.entries.append(e)
        return e

    def save_tools(self) -> None:
        """Between requests: save the first tools this server reads, unless the file has them. Only the first, so that
        agents with other tools don't take turns rewriting it."""
        from breakaway.saved_tools import FLOOR

        if self.tools is None or self.tools.settled:
            return
        e = next((e for e in self.entries if e.pinned), None)
        if e is None or len(e.ids) < FLOOR or not self._valid(e):
            return
        self.tools.settled = True
        if e.ids != self.tools.ids:
            kept = (*e.main.arrays, *((*e.head.arrays, e.pending) if self.head else ()))
            self.tools.save(
                e.ids,
                lambda: itertools.chain((getattr(o, k)[at] for o, k, at in self._rows_before(len(e.ids))), kept),
            )

    def _head_snapshot(self):
        return self.head.snapshot(self.head_cache) if self.head else None

    def _restore(self, e: _Entry) -> None:
        self.model.restore(self.cache, e.main)
        if self.head:
            self.head.restore(self.head_cache, e.head)

    def start(
        self,
        ids: list,
        n: int,
        sampling,
        seed: int,
        pin: int | None = None,
        reserve: int | None = None,
        cancel=None,
        turn_end: int | None = None,
        copy_from: list | None = None,
    ):
        """A token stream for the reply to ids (sampling None: greedy), and how many prompt tokens came from the cache.
        The last snapshot is taken at turn_end when given, else at P - 1. copy_from: the prompt as copies should read
        it, when that is not ids; it only changes the guesses."""
        from breakaway import speculative as sp
        from breakaway.copy_drafts import CopyDrafts
        from breakaway.engine import prefill

        if cancel is not None and cancel.is_set():
            # Cancelled while queued: touch nothing, so no warm conversation is cut back for it.
            return None, 0
        mx, P = self.mx, len(ids)
        x = mx.array(ids)[None]
        self.slot = self._choose(ids, P + n + 2)  # a speculative round may feed two tokens past the last
        self.clock += 1
        self.slot.used = self.clock
        held = max((len(e.ids) for e in self.slot.ends), default=0)
        div = self._divergence(ids)  # before this slot's snapshots past the match go
        if self.park is not None:
            self._switch(ids)
        start, ends = self.empty, sorted(self.slot.ends, key=lambda e: -len(e.ids))
        reply, self.slot.reply = self.slot.reply, None
        for e in ends:
            if len(e.ids) <= P - 1 and tuple(ids[: len(e.ids)]) == e.ids:
                try:
                    self._restore(e)
                except ValueError:  # its tokens were rewritten since
                    if e is not reply:
                        self.entries.remove(e)
                    continue
                start = e
                break
        if start is self.empty:
            self._restore(self.empty)
        if self.tools is not None:
            start = self._load_tools(ids, len(start.ids)) or start
        hit, pending = len(start.ids), start.pending
        reply = reply if start is reply else None
        start = e = ends = None  # only `reply` still holds the reply's state, until the first call moves on from it
        if hasattr(self.model, "read_pages_ahead"):
            self.model.read_pages_ahead(ids, hit, self.chunk, cancel)
        # Rows from `hit` on are about to be rewritten: only snapshots of a start of this
        # prompt stay valid.
        path = tuple(ids[:hit])
        self.slot.entries = [e for e in self.entries if len(e.ids) <= hit and path[: len(e.ids)] == e.ids]
        self.last = {"slot": self.slots.index(self.slot), "hit": hit, "dropped": max(held - hit, 0), **div}
        if self.park is not None:
            self.last["park"] = self.park.last
            owner = tuple(ids)
            self._wrote(0, hit, owner)
        truncated = self._make_room(P + (n if reserve is None else min(reserve, n)) + 2)
        if truncated:
            self.last["truncated"] = truncated
        # Snapshots fall on chunk multiples, so prompts that share a long start can reuse one
        # even when they differ before the end.
        # A prompt that keeps the conversation but starts a new message where this one starts the reply
        # (Claude Code's compaction) shares it only up to turn_end, so the last snapshot goes there.
        last = turn_end if turn_end is not None and hit < turn_end < P - 1 else P - 1
        ends = list(range((hit // self.chunk + 1) * self.chunk, last, self.chunk)) + [last]
        if pin is not None and hit < pin < last and pin not in ends:
            ends = sorted(ends + [pin])
        todo = ends if hit < last else []
        # Snapshots cost memory while prefill runs, so only those eviction would keep are taken.
        old = len(self.entries)
        take = self._evict([(len(e.ids), e.pinned) for e in self.entries] + [(b, b == pin) for b in todo])
        new = {todo[i - old] for i in take if i >= old}
        if getattr(self.model, "layer_major", False):
            # Each prefill call reads every expert from the file: one call up to each snapshot kept.
            todo = [b for b in todo if b in new]
        ahead = (after - b for b, after in zip(todo, [*todo[1:], P - 1]))  # how many tokens follow each span
        a, stopped = hit, False
        for b in todo:
            if cancel is not None and cancel.is_set():  # the client went away: keep what was made, and where it stopped
                if a == hit:
                    self.slot.reply = reply
                elif a not in new:
                    self.entries.append(
                        _Entry(tuple(ids[:a]), self.model.snapshot(self.cache), self._head_snapshot(), pending)
                    )
                kept = self._evict([(len(e.ids), e.pinned) for e in self.entries])
                self.slot.entries = [e for i, e in enumerate(self.entries) if i in kept]
                mx.synchronize()  # the last chunk may still run
                return None, hit
            # Its own array: a slice would be computed on the GPU, behind the chunk that runs.
            new_ids, then = mx.array([ids[a:b]]), min(next(ahead), self.chunk)
            reply = None
            if self.park is not None:
                self._overwrite(a, b, owner)
            if self.head:
                _, pending = sp.feed(
                    self.model, self.head, new_ids, self.cache, self.head_cache, pending, self.chunk, then
                )
            elif prefill(self.model, new_ids, self.cache, self.chunk, then=then, cancel=cancel) is None:
                if self.park is not None:
                    self._wrote(a, self.cache.position, owner)
                a = self.cache.position
                todo.append(b)  # so the check above runs again, and ends the request there
                continue
            if self.park is not None:
                self._wrote(a, b, owner)
            if b in new:
                self.entries.append(
                    _Entry(
                        tuple(ids[:b]), self.model.snapshot(self.cache), self._head_snapshot(), pending, pinned=b == pin
                    )
                )
            a = b
        reply = None
        if a < P - 1:
            if self.park is not None:
                self._overwrite(a, P - 1, owner)
            if self.head:
                _, pending = sp.feed(
                    self.model, self.head, mx.array([ids[a : P - 1]]), self.cache, self.head_cache, pending, self.chunk
                )
            else:
                rest = mx.array([ids[a : P - 1]])
                stopped = prefill(self.model, rest, self.cache, self.chunk, cancel=cancel) is None
            if self.park is not None:
                self._wrote(a, self.cache.position, owner)
        self.slot.entries = [e for i, e in enumerate(self.entries) if i in take or i >= old]
        if stopped:
            return None, hit
        self.copies = CopyDrafts(copy_from or ids) if self.copy_drafts else None
        return self._stream(x[:, P - 1 :], n, sampling, seed, pending), hit

    def keep_reply(self, ids: list) -> None:
        """Once a stream is closed: keep the state it left for a prompt that goes on from ids, its prompt and the tokens
        it gave. A prompt with any other token there starts from an earlier snapshot."""
        if not on("reply-state"):
            return
        held = self.cache.position  # the last token given may not have been fed
        pending = self.stats.pending if self.head else None
        if held > len(ids) or self.head and (pending is None or self.head_cache.position != held - 1):
            return
        self.slot.reply = _Entry(tuple(ids[:held]), self.model.snapshot(self.cache), self._head_snapshot(), pending)

    def resume(self, position: int, tokens: list, n: int, sampling, seed: int):
        """A stream that goes on from where the last one was closed, feeding `tokens` first; None if it can't."""
        from breakaway import speculative as sp
        from breakaway.engine import prefill

        if self.head and self.stats.pending is None:
            return None
        # Whether tokens[0] is already in the cache depends on how the last stream ended:
        # read it from the cache.
        held = self.cache.position - (position - len(tokens))
        if held == 1 and not self.head and len(tokens) > 1:
            tokens = tokens[1:]
        elif held != 0:
            return None  # the worker rereads from the last snapshot
        x = self.mx.array(tokens)[None]
        if self.park is not None:
            at = self.cache.position
            self._overwrite(at, at + len(tokens), None)
        pending = None
        if x.shape[1] > 1:
            if self.head:
                _, pending = sp.feed(
                    self.model, self.head, x[:, :-1], self.cache, self.head_cache, self.stats.pending, self.chunk
                )
            else:
                prefill(self.model, x[:, :-1], self.cache, self.chunk)
        elif self.head:
            pending = self.stats.pending
        if self.copies is not None:
            for t in tokens[1:]:  # tokens[0] came from the last stream
                self.copies.append(t)
        return self._stream(x[:, -1:], n, sampling, seed, pending)

    def _stream(self, last, n: int, sampling, seed: int, pending):
        from breakaway import speculative as sp

        on_step = None
        if self.park is not None:
            self._saved_to = self.cache.position
            self._ahead()
            on_step = self._ahead
        if not self.head:
            if sampling:
                return sp.sample_stream(self.model, last, sampling, self.cache, seed=seed, n=n, on_step=on_step)
            return sp.greedy_stream(self.model, last, self.cache, n=n, on_step=on_step)
        self.stats = stats = sp.Stats(round_log=[])
        if sampling:
            return sp.speculative_sample_stream(
                self.model,
                self.head,
                last,
                sampling,
                self.cache,
                self.head_cache,
                seed=seed,
                stats=stats,
                n=n,
                pending=pending,
                depth=self.depth,
                copies=self.copies,
                on_step=on_step,
            )
        return sp.speculative_greedy_stream(
            self.model,
            self.head,
            last,
            self.cache,
            self.head_cache,
            stats=stats,
            n=n,
            pending=pending,
            depth=self.depth,
            copies=self.copies,
            on_step=on_step,
        )


MARGIN = 4 << 30
TOOLS_ROWS = 16384  # cache rows a slot cut back to Claude Code's tools keeps


def fits(working_set: int, model_bytes: int, cache_bytes: int) -> bool:
    """Whether the model, its caches at full length and a margin fit the working set."""
    return model_bytes + cache_bytes + MARGIN <= working_set


def cache_bytes(model, slots: int, rows: int, snapshots: int, steps: int = 0) -> int:
    """What `slots` slots take with `rows` cache rows in all, for a model or draft head built without weights.

    steps: how many tokens' states a round records for keep()."""
    from breakaway.runtime import Cache

    # 64 and 128 rows: a field with a row per few positions holds a whole number of them.
    small, large = (Cache(n, model.new_states(n)) for n in (64, 128))
    one = small.nbytes
    per_row = (large.nbytes - one) // 64
    recorded = sum(getattr(obj, name).nbytes for obj, name in small._recorded)
    fixed = one - 64 * per_row
    # A slot keeps its live state, the empty one, the pinned one and the snapshots. The live state can be a view of
    # all the steps its last round recorded, and the round in flight records as many again.
    return rows * per_row + fixed * slots * (snapshots + 3) + recorded * (slots + 1) * steps


def most_rows(lens: list, held_cap: int | None) -> int:
    """The most cache rows slots of these lengths hold in all. held_cap cuts back only the slots not in use, and none
    below its first turn, the tools."""
    if not held_cap:
        return sum(lens)
    return min(sum(lens), max(held_cap, max(lens) + (len(lens) - 1) * TOOLS_ROWS))


def load_engine(args) -> PrefixCache:
    import mlx.core as mx

    from breakaway.copy_drafts import COPIED
    from breakaway.load import load
    from breakaway.models import package_for
    from breakaway.models.qwen4.mtp import Qwen4MTP, load_mtp

    # Unlimited, MLX keeps gigabytes of freed buffers the rest of the machine cannot use.
    mx.set_cache_limit(int(args.cache_limit_gb * (1 << 30)))
    path = Path(args.model_dir)
    package = package_for(path)
    # Sized on a model built without weights: arrays that are never evaluated take no memory.
    probe = package.build(package.Config.from_file(path / "config.json"), package.Options(kv_bits=args.kv_bits))
    lens = args.slot_lens or [args.max_len] * args.slots
    rows = most_rows(lens, args.held_cap)
    park, snapshots = None, args.snapshots
    if on("park") and len(lens) == 1:
        from breakaway.park import CAP, FLOOR, FOLDER, KEEP, Park

        park = Park(FOLDER, CAP, FLOOR)
        snapshots += KEEP  # each parked conversation holds one
    # Checking guesses takes calls of several tokens, and experts read from the file run one token a call.
    mtp = args.mtp if not args.expert_slots or on("pool-guess") else None
    # A copy's check is a longer call than their slots allow for.
    copies = args.copy_drafts and not args.expert_slots
    tools = None
    if on("tools-on-disk"):
        from breakaway.saved_tools import FILE, SavedTools

        files = [path / "config.json", *sorted(path.glob("*.safetensors")), *([Path(mtp)] if mtp else [])]
        made_of = [[f.name, (s := f.stat()).st_size, s.st_mtime_ns] for f in files]
        switches = [name for name in NAMES if on(name)]
        tools = SavedTools(FILE, [__version__, mx.__version__, args.kv_bits, args.expert_slots, switches, made_of])
    parts = [probe, Qwen4MTP(probe)] if mtp else [probe]
    # The two steps of a depth-2 round are left to the margin; a copy's are large enough to count.
    steps = COPIED if mtp and copies else 0
    cache = sum(cache_bytes(part, len(lens), rows, snapshots, steps) for part in parts)
    del probe, parts
    working_set = mx.device_info().get("max_recommended_working_set_size", 0)
    resident = args.tables == "resident"
    if args.tables == "auto":
        files = [*path.glob("model-0*.safetensors"), *([Path(mtp)] if mtp else [])]
        resident = fits(working_set, sum(f.stat().st_size for f in files), cache)
    if args.expert_slots:
        options = package.Options(
            expert_slots=args.expert_slots,
            expert_rows=args.depth + 1 if mtp else 1,
            compile_decode=False,
            kv_bits=args.kv_bits,
        )
        model = load(path, options=options)
    elif resident:
        model = load(path, options=package.Options(host_gather=False, kv_bits=args.kv_bits), map_host=False)
    else:
        model = load(path, options=package.Options(kv_bits=args.kv_bits))
    head = None
    if mtp:
        short_only = getattr(args, "draft_lm_head_rows", "all") == "short"
        head = load_mtp(
            model, Path(mtp), bits=4, draft_lm_head_bits=args.draft_lm_head_bits or None, short_only=short_only
        )
    in_use = mx.get_active_memory()  # before the engine's first cache rows, which `cache` already counts
    engine = PrefixCache(
        model,
        head,
        args.max_len,
        args.snapshots,
        slots=args.slots,
        depth=args.depth,
        route_after=args.route_after,
        slot_lens=args.slot_lens,
        held_cap=args.held_cap or None,
        copy_drafts=copies,
        park=park,
        tools=tools,
    )
    engine.keep_windows = args.log_divergence
    if working_set and not fits(working_set, in_use, cache):
        # Short of memory, macOS compresses the model's buffers and every step unpacks them; wiring slows each
        # request, so only then.
        mx.set_wired_limit(working_set)
    return engine
