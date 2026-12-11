"""Where one decode step's time goes, measured inside the real step.

For each kind of part, swap it for a cheap stand-in with the same output shape
and time the step again; the difference is what that part costs in context
(including the jobs it adds and the overlap it gets). Variants run in
interleaved rounds so all see the same machine state. Times are split into
Python build time and GPU time (eval after the graph is built); in a pipelined
decode loop only GPU time is on the critical path.

Timing parts in isolation overstates small ones: each isolated run pays fixed
launch and wait costs that the real step shares.

usage: python bench/split.py MODEL_DIR [--prompt N] [--rounds R]
"""

import argparse
import contextlib
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from breakaway.load import load  # noqa: E402
from breakaway.models.qwen4 import model as Q  # noqa: E402
from breakaway.models.qwen4.cache import make_cache  # noqa: E402


@contextlib.contextmanager
def patch(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def hc_standin(self, h):
    mixed = h.reshape(*h.shape[:-1], self.hc, -1).mean(axis=-2)
    if not self.inject:
        return mixed
    return mixed, mx.ones((*h.shape[:-1], self.hc), dtype=h.dtype)


STANDINS = {
    "delta rule": lambda: patch(Q, "delta_rule_kernel", lambda q, k, v, d, b, s: (v.astype(q.dtype), s)),
    "deltanet (whole)": lambda: patch(Q.GatedDeltaNet, "__call__", lambda self, x, st: x),
    "attention (whole)": lambda: patch(Q.Attention, "__call__", lambda self, x, st: x),
    "moe (whole)": lambda: patch(Q.MoE, "__call__", lambda self, x: x),
    "moe routed experts": lambda: patch(Q.Experts, "__call__", lambda self, x, idx: mx.broadcast_to(
        x, (*idx.shape, 1, x.shape[-1]))),
    "hyper-connections": lambda: patch(Q.GatedResidual, "__call__", hc_standin),
    "ple": lambda: patch(Q.PLE, "__call__", lambda self, h, ids, st: mx.zeros_like(h)),
}


def fork(cache):
    """A copy of the caches that the step can advance without touching the original."""
    out = []
    for st in cache:
        st = copy.copy(st)
        st.mixer = copy.copy(st.mixer)
        if st.ple is not None:
            st.ple = copy.copy(st.ple)
        out.append(st)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model_dir")
    a.add_argument("--prompt", type=int, default=2016)
    a.add_argument("--rounds", type=int, default=6)
    a.add_argument("--steps", type=int, default=20)
    args = a.parse_args()
    model = load(Path(args.model_dir))
    ids = mx.array(json.loads((REPO / "tests/data/eval_ids.json").read_text())[: args.prompt])[None]
    cache = make_cache(model)
    y = mx.argmax(model(ids, cache)[:, -1], -1)[:, None]
    mx.eval(y)
    mx.clear_cache()

    variants = {"full step": contextlib.nullcontext, **STANDINS}
    build = {n: [] for n in variants}
    gpu = {n: [] for n in variants}
    for r in range(args.rounds + 1):
        for name, ctx in variants.items():
            with ctx():
                c, tok = fork(cache), y
                for i in range(args.steps):
                    t0 = time.perf_counter()
                    nxt = mx.argmax(model(tok, c)[:, -1], -1)[:, None]
                    t1 = time.perf_counter()
                    mx.eval(nxt)
                    t2 = time.perf_counter()
                    if r > 0 and i >= 3:
                        build[name].append(t1 - t0)
                        gpu[name].append(t2 - t1)
                    tok = nxt
    med = {n: (statistics.median(build[n]) * 1e3, statistics.median(gpu[n]) * 1e3) for n in variants}
    b0, g0 = med["full step"]
    print(f"position {args.prompt}, median of {args.rounds} interleaved rounds x {args.steps - 3} steps")
    print(f"{'':22s} {'build ms':>9s} {'gpu ms':>8s} {'gpu saved':>10s}")
    print(f"{'full step':22s} {b0:9.2f} {g0:8.2f}")
    for name in sorted(STANDINS, key=lambda n: med[n][1]):
        b, g = med[name]
        print(f"{name:22s} {b:9.2f} {g:8.2f} {g0 - g:10.2f}")


if __name__ == "__main__":
    main()
