"""Where one decode step's time goes, measured inside the real step.

For each kind of part, swap it for a cheap stand-in with the same output shape
and time the step again; the difference is what that part costs in context
(including the jobs it adds and the overlap it gets). Variants run in
interleaved rounds so all see the same machine state. Times are split into
Python build time and GPU time (eval after the graph is built); in a pipelined
decode loop only GPU time is on the critical path.

Timing parts in isolation overstates small ones: each isolated run pays fixed
launch and wait costs that the real step shares.

--tokens 2: each step is a two-token call with hidden states, as speculative
decoding runs it; compare with the default one-token step to see what the second
row costs per part. Add --keep-steps for the call exactly as served (keep_steps:
the router kernel, the per-row indexer); the stand-ins that would skip recording
a recurrent field's steps (DeltaNet, delta rule, PLE) are left out then.
--ids: the token ids (a JSON list, or an object with "ids"); past the indexer's
budget (2,048) the indexer selects, so position it like the served context.

usage: python bench/split.py MODEL_DIR [--prompt N] [--rounds R] [--tokens T] [--keep-steps] [--ids FILE]
"""

import argparse
import contextlib
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from breakaway.load import load  # noqa: E402
from breakaway.models.qwen4 import model as Q  # noqa: E402


@contextlib.contextmanager
def _both(a, b):
    with a, b:
        yield


@contextlib.contextmanager
def patch(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def hc_standin(self, h, residual=None):
    """Hyper-connection read replaced by a plain mean of the streams (the pending
    residual add kept, so the block that produced it still runs)."""
    if residual is not None:
        h = Q._add_to_streams(h, *residual)
    mixed = h.reshape(*h.shape[:-1], self.hc, -1).mean(axis=-2)
    return h, mixed, (mx.ones((*h.shape[:-1], self.hc), dtype=h.dtype) if self.inject else None)


def moe_fixed_routing(self, x):
    """MoE with the router, top-k and shared-expert gate replaced by constants:
    the experts and the shared expert still run."""
    idx = mx.broadcast_to(mx.arange(self.top_k), (*x.shape[:-1], self.top_k))
    routed = self.switch_mlp(mx.expand_dims(x, (-2, -3)), idx).squeeze(-2).mean(axis=-2).astype(x.dtype)
    s = self.shared_expert
    return routed + s.down_proj(nn.silu(s.gate_proj(x)) * s.up_proj(x))


def moe_no_shared(self, x):
    """MoE without the shared expert and its gate."""
    logits = Q._rowwise_matmul(x.astype(mx.float32), self._router_weight(), axis=1)
    idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
    weights = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    routed = self.switch_mlp(mx.expand_dims(x, (-2, -3)), idx).squeeze(-2)
    return (routed * weights[..., None]).sum(axis=-2).astype(x.dtype)


def hc_glue_only(self, h, residual=None):
    """Hyper-connection read with both projections kept and the glue around them
    (norm, silu, sigmoid, stream mean, inject sigmoid) replaced by one add."""
    if residual is not None:
        h = Q._add_to_streams(h, *residual)
    down = self.input_mix_weight_down(h)
    up = self.input_mix_weight_up(down[..., : self.lowrank])
    mixed = up[..., : self.d] + h[..., : self.d]
    return h, mixed, (down[..., self.lowrank :] if self.inject else None)


def moe_routing_glue_only(self, x):
    """MoE with the router matmul and the gate projection kept, top-k selection and
    the gate's sigmoid replaced by fixed experts."""
    logits = Q._rowwise_matmul(x.astype(mx.float32), self._router_weight(), axis=1)
    weights = mx.softmax(logits[..., : self.top_k], axis=-1)
    idx = mx.broadcast_to(mx.arange(self.top_k), weights.shape)
    routed = self.switch_mlp(mx.expand_dims(x, (-2, -3)), idx).squeeze(-2)
    routed = (routed * weights[..., None]).sum(axis=-2).astype(x.dtype)
    s = self.shared_expert
    return routed + self.shared_expert_gate(x) * s.down_proj(nn.silu(s.gate_proj(x)) * s.up_proj(x))


def ngram_zeros(self, ids, st):
    """The n-gram embedding without the row hash and the table gathers."""
    return mx.zeros((*ids.shape, NGRAM_DIM[0]), dtype=mx.bfloat16)


NGRAM_DIM = [0]  # set in main from the config


def ple_gather_only(self, h, ids, st):
    """PLE with only the n-gram embedding (hash, gathers) and the value projection."""
    v = self.value_proj(self.ple_embedding(ids, st))
    return mx.tile(v, (1, 1, self.hc))


def _fixed_selection(self, x, st, pos, nb, *rest):
    """The indexer replaced by a fixed selection of the same size (the first budget + r
    positions): the attention over a selection still runs."""
    if nb == 0:
        return None
    B, S, _ = x.shape
    tok = mx.broadcast_to(mx.arange(self.budget + self.r, dtype=mx.int32), (B, S, self.budget + self.r))
    return tok, mx.ones(tok.shape, dtype=mx.bool_)


def _select_first(self, scores, cols, n_complete, last_visible, last_row):
    B, S, _ = scores.shape
    tok = mx.broadcast_to(mx.arange(self.budget + self.r, dtype=mx.int32), (B, S, self.budget + self.r))
    return tok, mx.ones(tok.shape, dtype=mx.bool_)


STANDINS = {
    "indexer (whole)": lambda: patch(Q.Indexer, "decode", _fixed_selection),
    "indexer scoring+select": lambda: _both(
        patch(
            Q.Indexer, "_block_scores", lambda self, q, bk: mx.zeros((q.shape[0], q.shape[2], bk.shape[1]), mx.float32)
        ),
        patch(Q.Indexer, "_select", _select_first),
    ),
    "indexer select only": lambda: patch(Q.Indexer, "_select", _select_first),
    "attention over selection": lambda: patch(
        Q.Attention, "_attend_selected", lambda self, q, keys, values, tok, valid: mx.zeros_like(q)
    ),
    "hc glue (matmuls kept)": lambda: patch(Q.GatedResidual, "read", hc_glue_only),
    "moe routing glue (matmuls kept)": lambda: patch(Q.MoE, "__call__", moe_routing_glue_only),
    "ple hash+gathers": lambda: patch(Q.NGramEmbedding, "__call__", ngram_zeros),
    "ple gate+conv": lambda: patch(Q.PLE, "__call__", ple_gather_only),
    "delta rule": lambda: patch(Q, "delta_rule_kernel", lambda q, k, v, d, b, s, **kw: (v.astype(q.dtype), s)),
    "moe router+topk+shared gate": lambda: patch(Q.MoE, "__call__", moe_fixed_routing),
    "moe shared expert+gate": lambda: patch(Q.MoE, "__call__", moe_no_shared),
    "deltanet (whole)": lambda: patch(Q.GatedDeltaNet, "__call__", lambda self, x, st: x),
    "attention (whole)": lambda: patch(Q.Attention, "__call__", lambda self, x, st, pos, n_blocks=0: x),
    "moe (whole)": lambda: patch(Q.MoE, "__call__", lambda self, x: x),
    "moe routed experts": lambda: patch(
        Q.Experts, "__call__", lambda self, x, idx, *rest: mx.broadcast_to(x, (*idx.shape, 1, x.shape[-1]))
    ),
    "hyper-connections": lambda: patch(Q.GatedResidual, "read", hc_standin),
    "ple": lambda: patch(Q.PLE, "__call__", lambda self, h, ids, st: mx.zeros_like(h)),
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model_dir")
    a.add_argument("--prompt", type=int, default=2016)
    a.add_argument("--rounds", type=int, default=6)
    a.add_argument("--steps", type=int, default=20)
    a.add_argument("--tokens", type=int, default=1)
    a.add_argument("--keep-steps", action="store_true")
    a.add_argument("--ids", default=str(REPO / "tests/data/eval_ids.json"))
    args = a.parse_args()
    model = load(Path(args.model_dir))
    config = json.loads((Path(args.model_dir) / "config.json").read_text())
    NGRAM_DIM[0] = config.get("text_config", config)["ple_embed_dim"]
    loaded = json.loads(Path(args.ids).read_text())
    loaded = loaded["ids"] if isinstance(loaded, dict) else loaded
    if len(loaded) < args.prompt:
        raise SystemExit(f"{args.ids} has {len(loaded)} ids, fewer than --prompt {args.prompt}")
    ids = mx.array(loaded[: args.prompt])[None]
    T = args.tokens
    cache = model.make_cache(args.prompt + T * args.steps + 256)
    start = 0
    while args.prompt - start > 2048:  # a long prompt in chunks, as the server feeds it
        mx.eval(model.forward(ids[:, start : start + 2048], cache, last_logits=True))
        start += 2048
    y = mx.argmax(model.forward(ids[:, start:], cache)[:, -1], -1)[:, None]
    mx.eval(y)
    mx.clear_cache()
    start = model.snapshot(cache)

    recording = {"ple hash+gathers", "ple gate+conv", "delta rule", "deltanet (whole)", "ple"}
    standins = {n: f for n, f in STANDINS.items() if not (args.keep_steps and n in recording)}
    variants = {"full step": contextlib.nullcontext, **standins}
    build = {n: [] for n in variants}
    gpu = {n: [] for n in variants}
    for r in range(args.rounds + 1):
        for name, ctx in variants.items():
            with ctx():
                model.clear_compiled()  # the step is traced with whatever code is patched in
                model.restore(cache, start)
                tok = mx.repeat(y, T, axis=1)
                for i in range(args.steps):
                    t0 = time.perf_counter()
                    if T == 1:
                        nxt = mx.argmax(model.forward(tok, cache)[:, -1], -1)[:, None]
                    else:
                        logits, hidden = model.forward(tok, cache, with_hidden=True, keep_steps=args.keep_steps)
                        nxt = mx.argmax(logits, -1)
                    t1 = time.perf_counter()
                    mx.eval(nxt)
                    t2 = time.perf_counter()
                    if r > 0 and i >= 3:
                        build[name].append(t1 - t0)
                        gpu[name].append(t2 - t1)
                    tok = nxt
    med = {n: (statistics.median(build[n]) * 1e3, statistics.median(gpu[n]) * 1e3) for n in variants}
    b0, g0 = med["full step"]
    print(
        f"tokens per call {T}{' (keep_steps)' if args.keep_steps else ''}, position {args.prompt}, median of {args.rounds} interleaved rounds x {args.steps - 3} steps"
    )
    print(f"{'':22s} {'build ms':>9s} {'gpu ms':>8s} {'gpu saved':>10s}")
    print(f"{'full step':22s} {b0:9.2f} {g0:8.2f}")
    for name in sorted(standins, key=lambda n: med[n][1]):
        b, g = med[name]
        print(f"{name:22s} {b:9.2f} {g:8.2f} {g0 - g:10.2f}")


if __name__ == "__main__":
    main()
