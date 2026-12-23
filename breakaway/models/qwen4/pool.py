"""Qwen4's routed experts read from the checkpoint file as tokens need them, for a Mac whose memory can't hold them all.

Each layer keeps Options.expert_slots experts in page-aligned host memory that MLX reads in place. A token's missing
experts are read from the file into the least recently used slots. A prompt routes to nearly every expert, so it
runs a layer at a time: the layer brings all its experts into memory once, copying those in its slots and reading the
rest, and runs every chunk of the prompt. It then leaves the experts of the prompt's last tokens in the slots."""

import ctypes
import fcntl
import mmap
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import mlx.core as mx
import numpy as np

from breakaway.runtime import state_arrays
from breakaway.switches import on
from breakaway.tables import DTYPES, safetensors_index

from .model import _HOST_ROWS, Experts

PARTS = ("gate_proj", "up_proj", "down_proj")
FIELDS = ("weight", "scales", "biases")
# A pass needs every expert, most of them read from the file: seconds. A shorter stretch goes a token at a time.
PASS_FROM = 64
# Tokens a pass runs: every chunk's streams are alive until its last layer.
PASS_ROWS = 16384
# The prompt's last tokens whose experts fill the slots: more than it takes to name an expert for each.
WARM_ROWS = 256
_READERS = ThreadPoolExecutor(8, thread_name_prefix="expert-reads")
_AHEAD = ThreadPoolExecutor(1, thread_name_prefix="expert-layer-ahead")


def _host_array(shape: tuple, dtype) -> np.ndarray:
    """Zeroed, page-aligned host memory, so MLX can wrap it without a copy."""
    n = int(np.prod(shape))
    return np.frombuffer(mmap.mmap(-1, max(n * np.dtype(dtype).itemsize, 1)), dtype=dtype, count=n).reshape(shape)


def _wrap(a: np.ndarray, dtype: mx.Dtype) -> mx.array:
    m = mx.from_dlpack(a, copy=False)
    return m if m.dtype == dtype else m.view(dtype)


def memory_is_short() -> bool:
    """Whether macOS reports memory pressure: 1 is normal, 2 a warning, 4 critical."""
    if sys.platform != "darwin":
        return False
    level, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    name = b"kern.memorystatus_vm_pressure_level"
    failed = ctypes.CDLL(None).sysctlbyname(name, ctypes.byref(level), ctypes.byref(size), None, ctypes.c_size_t(0))
    return not failed and level.value >= 2


def _read(job: tuple) -> None:
    fd, offset, row = job
    if os.preadv(fd, [memoryview(row).cast("B")], offset) != row.nbytes:
        raise OSError(f"short read of an expert at byte {offset}: the model file is incomplete")


class PickLog:
    """early-experts: how often a one-token call's experts were all in their slots, and the host's time from having a
    layer's picks to having sent the next layer's. That is not the GPU's idle time: it leaves out the host's delay in
    waking once the picks are ready, and counts the shared expert's run and any work MLX sends early."""

    EVERY = 128  # tokens a line

    def __init__(self, layers: int):
        self.layers, self.read_at = layers, None  # read_at: the last layer read, whether all were held, when
        self.clear()

    def clear(self) -> None:
        self.calls = [0, 0]  # [some experts missing, all held], as below
        self.gaps, self.seconds = [0, 0], [0.0, 0.0]

    def sent(self, li: int) -> None:
        if self.read_at is not None and self.read_at[0] == li - 1:  # across tokens other work is sent between
            _, held, t = self.read_at
            self.gaps[held] += 1
            self.seconds[held] += time.perf_counter() - t

    def read(self, li: int, held: bool) -> None:
        self.read_at = (li, held, time.perf_counter())
        self.calls[held] += 1
        if sum(self.calls) == self.EVERY * self.layers:
            missing, all_held = (f"{1e3 * s / max(n, 1):.3f} ms" for s, n in zip(self.seconds, self.gaps))
            print(
                f"breakaway: early-experts: {self.EVERY} tokens, all experts held in {self.calls[1]} of "
                f"{sum(self.calls)} layer calls; picks to next send {all_held} a layer when held, {missing} when not",
                file=sys.stderr,
                flush=True,
            )
            self.clear()


class LayerPool:
    """K slots for one layer's experts, and which expert each holds."""

    def __init__(self, li: int, index: dict, K: int, fds: dict):
        prefix = f"model.layers.{li}.mlp.switch_mlp."
        self.li, self.index, self.K, self.fds = li, index, K, fds
        self.source, layout = {}, {}
        for part in PARTS:
            for f in FIELDS:
                entry = index[f"{prefix}{part}.{f}"]
                self.E, *rest = entry["shape"]
                host, dtype = DTYPES[entry["dtype"]]
                self.source[part, f] = (fds[entry["file"]], entry["offset"], int(np.prod(rest)) * host().itemsize)
                layout[part, f] = (tuple(rest), host, dtype)
        # Gate then up in one buffer, rows s and K + s, as the resident model stacks them.
        self.stacked = all(layout["gate_proj", f] == layout["up_proj", f] for f in FIELDS)
        self.rows, self.arrays = {}, {}
        for f in FIELDS:
            rest, host, dtype = layout["down_proj", f]
            self.rows["down_proj", f] = _host_array((K, *rest), host)
            if self.stacked:
                rest, host, dtype = layout["gate_proj", f]
                both = _host_array((2 * K, *rest), host)
                self.rows["gate_proj", f], self.rows["up_proj", f], self.rows["both", f] = both[:K], both[K:], both
            else:
                for part in ("gate_proj", "up_proj"):
                    rest, host, dtype = layout[part, f]
                    self.rows[part, f] = _host_array((K, *rest), host)
        self.dtypes = {key: dtype for key, (_, _, dtype) in layout.items()}
        self.slot_of = np.full(self.E, -1, np.int64)
        self.expert_in = np.full(K, -1, np.int64)
        self.lru: OrderedDict[int, None] = OrderedDict()
        self.free = list(range(K - 1, -1, -1))
        self.picks: list[mx.array] = []  # RecordedExperts: the last two calls' experts
        self.most_picks = K  # PooledExperts: what one call may route to
        self.log: PickLog | None = None

    def ensure(self, ids: np.ndarray, warm: "LayerPool | None" = None) -> np.ndarray:
        """The slots holding experts `ids` (any shape), the missing ones read from the file first.
        Those that `warm`, another pool of this layer, holds are copied from it instead."""
        flat = ids.reshape(-1)
        want = dict.fromkeys(int(e) for e in flat)
        if len(want) > self.K:
            raise ValueError(f"{len(want)} experts in one call, {self.K} slots")
        missing = [e for e in want if self.slot_of[e] < 0]
        for e in want:
            if self.slot_of[e] >= 0:
                self.lru.move_to_end(int(self.slot_of[e]))
        jobs, copies = [], []
        for e in missing:
            if self.free:
                s = self.free.pop()
            else:
                s = next(s for s in self.lru if self.expert_in[s] not in want)
                del self.lru[s]
                self.slot_of[self.expert_in[s]] = -1
            self.slot_of[e], self.expert_in[s] = s, e
            self.lru[s] = None
            if warm is not None and warm.slot_of[e] >= 0:
                copies.extend((self.rows[key][s], warm.rows[key][warm.slot_of[e]]) for key in self.source)
                continue
            for key, (fd, offset, stride) in self.source.items():
                jobs.append((fd, offset + e * stride, self.rows[key][s]))
        reads = [_READERS.submit(_read, job) for job in jobs]
        # One row at a time, on this thread while the readers wait on the disk: no temporary to hold.
        for row, held in copies:
            row[...] = held
        wait(reads)  # every one, even after a failure: a slot given back must not still be being written
        try:
            for r in reads:
                r.result()
        except OSError:
            self._forget(missing)
            raise
        return self.slot_of[flat].reshape(ids.shape)

    def _forget(self, experts: list) -> None:
        for e in experts:
            s = int(self.slot_of[e])
            self.slot_of[e], self.expert_in[s] = -1, -1
            del self.lru[s]
            self.free.append(s)

    def whole(self) -> "LayerPool":
        """Every expert of the layer in its own memory, expert e in row e: those in this pool's slots are copied, the
        rest read from the file. MLX untouched. No slot may be refilled meanwhile."""
        full = LayerPool(self.li, self.index, self.E, self.fds)
        full.ensure(np.arange(self.E), self if on("pool-copy") else None)
        return full

    def warm(self, full: "LayerPool") -> None:
        """Fill the slots from `full`, which holds the whole layer, with the experts its last evaluated calls used,
        the latest first: what the slots would hold had those tokens come one at a time."""
        if not full.picks:
            return
        rows = np.concatenate([np.array(idx).reshape(-1, idx.shape[-1]) for idx in full.picks])[-WARM_ROWS:]
        latest = list(dict.fromkeys(rows[::-1].reshape(-1).tolist()))[: self.K]
        for s in self.ensure(np.array(latest[::-1]), full):
            self.lru.move_to_end(int(s))  # ensure() puts the ones already held before the new ones

    def smaller(self, K: int) -> "LayerPool":
        """A pool of K slots in memory of its own, holding the experts this one used last."""
        new = LayerPool(self.li, self.index, K, self.fds)
        new.most_picks, new.log = self.most_picks, self.log
        if held := [int(self.expert_in[s]) for s in self.lru][-K:]:
            new.ensure(np.array(held), self)
        return new

    def serve(self, experts: Experts, cls: type) -> None:
        """Make this pool's rows the weights `experts` reads, as class cls."""
        if not self.arrays:
            for f in FIELDS:
                self.arrays["down_proj", f] = _wrap(self.rows["down_proj", f], self.dtypes["down_proj", f])
                if self.stacked:
                    both = _wrap(self.rows["both", f], self.dtypes["gate_proj", f])
                    self.arrays["both", f] = both
                    self.arrays["gate_proj", f], self.arrays["up_proj", f] = both[: self.K], both[self.K :]
                else:
                    for part in ("gate_proj", "up_proj"):
                        self.arrays[part, f] = _wrap(self.rows[part, f], self.dtypes[part, f])
        experts.__class__ = cls
        for part in PARTS:
            for f in FIELDS:
                setattr(getattr(experts, part), f, self.arrays[part, f])
        if self.stacked:
            object.__setattr__(experts, "_gate_up", tuple(self.arrays["both", f] for f in FIELDS))
        else:
            experts.__dict__.pop("_gate_up", None)
        object.__setattr__(experts, "_pool", self)


class RecordedExperts(Experts):
    """Experts that leave each call's picks with their pool. A fused one-row call bypasses it and isn't recorded."""

    def __call__(self, x: mx.array, idx: mx.array, both: mx.array | None = None) -> mx.array:
        if idx.size < self.SORT_FROM:  # a larger call goes on to by_expert
            self._record(idx)
        return super().__call__(x, idx, both)

    def by_expert(self, x: mx.array, idx: mx.array, in_place: bool = False):
        self._record(idx)
        return super().by_expert(x, idx, in_place)

    def _record(self, idx: mx.array) -> None:
        pool: LayerPool = self.__dict__["_pool"]
        pool.picks = [*pool.picks[-1:], idx]


class PooledExperts(Experts):
    """Experts whose weights are a LayerPool's slots: Options.expert_rows rows a call, their picks read on the host."""

    resident = False

    def stack_groups(self):
        return []

    def __call__(self, x: mx.array, idx: mx.array, both: mx.array | None = None) -> mx.array:
        pool: LayerPool = self.__dict__["_pool"]
        if idx.size > pool.most_picks:
            raise RuntimeError(
                "pooled experts run one token per call, or the few of Options.expert_rows; "
                "a prompt runs a layer at a time (pool.prefill)"
            )
        picks = np.array(idx)
        if pool.log is not None and idx.size == idx.shape[-1]:
            pool.log.read(pool.li, bool((pool.slot_of[picks] >= 0).all()))
        slots = mx.array(pool.ensure(picks).astype(np.uint32))
        return super().__call__(x, slots, mx.concatenate([slots, slots + pool.K], axis=-1) if pool.stacked else None)

    def send(self, idx: mx.array, *rest: mx.array) -> None:
        """Start the picks on the GPU, then rest, which needs no slot, for it to run while the host reads the picks."""
        # Two calls: MLX makes everything in one readable only when all of it is done.
        mx.async_eval(idx)
        pool: LayerPool = self.__dict__["_pool"]
        if pool.log is not None:
            pool.log.sent(pool.li)
        mx.async_eval(*rest)

    def by_expert(self, x: mx.array, idx: mx.array, in_place: bool = False):
        raise RuntimeError("pooled experts run one token per call; a prompt runs a layer at a time (pool.prefill)")


def attach(model, path: Path, weights: dict) -> dict:
    """Give each layer of model a pool of options.expert_slots experts over the checkpoint in path, empty at first.
    Returns weights with the pools' slots in place of the experts' tensors, which are then never read whole."""
    K = model.options.expert_slots
    if model.options.compile_decode:
        raise ValueError("expert_slots needs compile_decode off: a compiled step can't read the router's picks")
    # Tokens of one call may share no expert, and all of the call's must be in the slots at once.
    picks = model.options.expert_rows * model.config.num_experts_per_tok
    if not picks <= K < model.config.num_experts:
        raise ValueError(f"expert_slots: {picks} to {model.config.num_experts - 1}, not {K}")
    if picks >= Experts.SORT_FROM:
        raise ValueError(f"expert_rows: {picks} picks a call, and pooled experts take under {Experts.SORT_FROM}")
    index, fds = safetensors_index(path), {}
    for file in {entry["file"] for name, entry in index.items() if ".mlp.switch_mlp." in name}:
        fds[file] = os.open(file, os.O_RDONLY)
        if hasattr(fcntl, "F_NOCACHE"):
            # Read past the OS file cache: cached, the experts would take the memory the pool saves.
            fcntl.fcntl(fds[file], fcntl.F_NOCACHE, 1)
    pools, log = [], PickLog(len(model.model.layers)) if on("early-experts") else None
    for li, layer in enumerate(model.model.layers):
        experts = layer.mlp.switch_mlp
        for part in PARTS:
            for f in FIELDS:
                name, want = f"model.layers.{li}.mlp.switch_mlp.{part}.{f}", getattr(getattr(experts, part), f)
                if name not in index:
                    raise ValueError(f"parameters missing: {name}")
                got = (index[name]["shape"], DTYPES.get(index[name]["dtype"], (None, None))[1])
                if got != (want.shape, want.dtype):
                    raise ValueError(f"{name}: expected shape {want.shape}, got {got[0]} ({index[name]['dtype']})")
        pool = LayerPool(li, index, K, fds)
        pool.most_picks, pool.log = picks, log
        pool.serve(experts, PooledExperts)
        pools.append(pool)
    object.__setattr__(model, "_pools", pools)
    if on("parallel-pages"):
        # Where the experts don't fit, the tables' pages don't stay in memory either.
        for li in model._host_layers:
            model.model.layers[li].ple.ple_embedding._pages.reads_few = True
    slots = {
        f"model.layers.{pool.li}.mlp.switch_mlp.{part}.{f}": pool.arrays[part, f]
        for pool in pools
        for part in PARTS
        for f in FIELDS
    }
    return {**weights, **slots}


def shrink(model) -> int:
    """When memory is short, take a quarter of expert_slots from every layer, but never more than half in all; returns
    the slots each layer then has. Only between requests.

    A slot's pages can't be given back while MLX has the buffer around them, so each layer moves to a smaller pool.
    The old one's memory is unmapped, and so back with macOS, once nothing refers to it: MLX never wires or keeps
    memory it didn't allocate. A layer at a time, so only one is held twice."""
    pools, slots = model._pools, model.options.expert_slots
    K = pools[-1].K - slots // 4
    if K < max(slots - slots // 2, pools[-1].most_picks) or not memory_is_short():
        return pools[-1].K
    for li, layer in enumerate(model.model.layers):
        if pools[li].K > K:  # not one that an earlier call, failing halfway, got to
            pools[li] = pools[li].smaller(K)
            pools[li].serve(layer.mlp.switch_mlp, PooledExperts)
    print(f"breakaway: memory is short, keeping {K} experts a layer in memory", file=sys.stderr, flush=True)
    return K


def prefill(model, tokens: mx.array, cache, chunk: int, cancel=None, on_hidden=None) -> mx.array | None:
    """Run tokens (1, S) at the cache's position and advance it; returns the last position's logits (1, 1, vocab).
    From PASS_FROM tokens the chunks end at positions that are multiples of chunk, where PrefixCache ends them.
    cancel: an event; set, the pass under way stops at its next layer, the cache goes back to where that pass started,
    and the result is None.
    on_hidden: called with the hidden states a draft head reads, in order, some rows (1, R, H) at a time."""
    tokens = tokens.astype(mx.int32)
    S = tokens.shape[1]
    if S < PASS_FROM:
        last, hidden = None, []
        for t in range(S):
            if last is not None:
                mx.eval(last)
            last = model.forward(tokens[:, t : t + 1], cache, with_hidden=on_hidden is not None)
            if on_hidden is not None:
                last, h = last
                hidden.append(h)
        if hidden:
            on_hidden(mx.concatenate(hidden, axis=1))
        return last
    ends = [*range(chunk - cache.position % chunk, S, chunk), S]
    chunks = [tokens[:, a:b] for a, b in zip([0, *ends], ends)]
    n = max(PASS_ROWS // chunk, 1)
    for i in range(0, len(chunks), n):
        warm = i + n >= len(chunks) and on("warm-pool")
        last = _pass(model, chunks[i : i + n], cache, warm=warm, cancel=cancel, on_hidden=on_hidden)
        if last is None:
            return None
    return last


def _pass(model, chunks: list, cache, warm: bool, cancel=None, on_hidden=None) -> mx.array | None:
    """One pass over the layers: each brings in all its experts (the next layer's come in meanwhile) and runs
    every chunk, so the pass costs at most one read of the experts in the file instead of one per chunk.
    warm: leave the experts of the last tokens in the slots."""
    S, start = sum(t.shape[1] for t in chunks), cache.position
    cache.pending = None
    if start + S > cache.max_len:
        raise ValueError(f"cache full: {start} + {S} tokens > max_len {cache.max_len}")
    if start + S > cache.capacity:
        model.grow(cache, start + S)
    # Only for a pass that may stop: it keeps the layers' old states alive beside the new ones.
    before = model.snapshot(cache) if cancel is not None else None
    body, pools = model.model, model._pools
    (ple,) = model._host_layers
    carry = [(mx.tile(body.embed_tokens(t), (1, 1, body.hc)), None) for t in chunks]
    ahead = _AHEAD.submit(pools[0].whole)
    try:
        for li, layer in enumerate(body.layers):
            if cancel is not None and cancel.is_set():
                model.restore(cache, before)  # only the layers so far have seen these tokens
                return None
            full = ahead.result()
            if li + 1 < len(body.layers):
                ahead = _AHEAD.submit(pools[li + 1].whole)
            experts, state, at = layer.mlp.switch_mlp, cache.states[li], start
            full.serve(experts, RecordedExperts if warm else Experts)
            try:
                for c, t in enumerate(chunks):
                    h, residual = carry[c]
                    mark = _HOST_ROWS.set(model._host_inputs(t, cache) if li == ple else None)
                    try:
                        h, residual = layer.step(h, residual, t, state, at, 0)
                    finally:
                        _HOST_ROWS.reset(mark)
                    mx.eval(h, residual, state_arrays(state), full.picks)
                    carry[c] = (h, residual)
                    at += t.shape[1]
            finally:
                pools[li].serve(experts, PooledExperts)
            if warm:
                # The GPU is done with this layer, and only the next one's slots are being copied.
                pools[li].warm(full)
            del full
            mx.clear_cache()
    finally:
        # A pass that failed: the next layer's slots may still be being copied, and the next token could refill them.
        wait([ahead])
    _, mixed, _ = body.hyper_connection_mixer.read(*carry[-1])
    logits = model.lm_head(mixed[:, -1:])
    mx.eval(logits)
    cache.position = start + S
    if on_hidden is not None:
        for c in range(len(carry)):
            on_hidden(body.hyper_connection_mixer.read(*carry[c])[0])
            carry[c] = None
    return logits
