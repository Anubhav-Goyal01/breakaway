"""Calibrate the quality bar: measure correct variants of our engine and engines
with planted bugs against the reference (fast kernels on), teacher-forced on the
frozen evaluation text, with the same numbers as tests/test_quality.py.

Correct variants change only rounding; they show how far a correct change can
land from the floor. Planted bugs show how far a real mistake lands. The bar is
set in the gap between them, by hand, and frozen in tests/data/noise_floor.json.
This tool only writes the measurements under "calibration", and refuses if they
are already there.

usage: python tools/calibrate_bar.py MODEL_DIR
"""

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from breakaway.models.qwen4 import model as Q  # noqa: E402
from breakaway.models.qwen4 import ngram  # noqa: E402
from breakaway.nn import Norm  # noqa: E402
from tests.reference import (  # noqa: E402
    DATA,
    load_pair,
    our_step,
    quality,
    reference_step,
    set_reference_kernels,
    teacher_forced_logprobs,
)


@contextlib.contextmanager
def replace(obj, name, value):
    """Set an attribute on one object (not shared with the reference); undo after."""
    had = name in vars(obj)
    old = vars(obj).get(name)
    object.__setattr__(obj, name, value)
    try:
        yield
    finally:
        if had:
            object.__setattr__(obj, name, old)
        else:
            object.__delattr__(obj, name)


@contextlib.contextmanager
def all_of(managers):
    with contextlib.ExitStack() as stack:
        for m in managers:
            stack.enter_context(m)
        yield


def modules(ours, cls):
    return [m for _, m in ours.named_modules() if isinstance(m, cls)]


# Correct variants: same math, different rounding.
@contextlib.contextmanager
def compiled(ours):
    """mx.compile on the stateless parts (hyper-connections, final mixer, MoE): fuses
    their elementwise steps into fewer kernels."""
    originals = {cls: cls.__call__ for cls in (Q.GatedResidual, Q.MoE)}
    fns = {id(m): mx.compile(originals[type(m)].__get__(m)) for cls in originals for m in modules(ours, cls)}

    def call(self, *args):
        f = fns.get(id(self))
        return f(*args) if f is not None else originals[type(self)](self, *args)

    for cls in originals:
        cls.__call__ = call
    try:
        yield
    finally:
        for cls, original in originals.items():
            cls.__call__ = original


def fp32_activations(ours):
    """Everything after the embedding runs in float32."""
    embed = ours.model.embed_tokens
    return replace(ours.model, "embed_tokens", lambda ids: embed(ids).astype(mx.float32))


def unsorted_experts(ours):
    """Prompt path without grouping tokens by expert: a different matmul kernel."""
    return replace_class_attr(Q.Experts, "SORT_FROM", 10**12)


@contextlib.contextmanager
def replace_class_attr(cls, name, value):
    old = getattr(cls, name)
    setattr(cls, name, value)
    try:
        yield
    finally:
        setattr(cls, name, old)


@contextlib.contextmanager
def explicit_attention(ours):
    """Attention written out (scores, softmax, weighted sum) in float32 instead of the
    fused SDPA kernel. Only our model runs while this is active."""
    fast = mx.fast.scaled_dot_product_attention

    def sdpa(q, k, v, scale, mask=None, **_):
        rep = q.shape[1] // k.shape[1]
        k32 = mx.repeat(k, rep, axis=1).astype(mx.float32)
        v32 = mx.repeat(v, rep, axis=1).astype(mx.float32)
        s = (q.astype(mx.float32) * scale) @ k32.swapaxes(-1, -2)
        if isinstance(mask, str):
            S, T = s.shape[-2:]
            mask = mx.arange(T)[None] <= (mx.arange(S)[:, None] + T - S)
        if mask is not None:
            s = mx.where(mask, s, -mx.inf)
        return (mx.softmax(s, axis=-1) @ v32).astype(q.dtype)

    mx.fast.scaled_dot_product_attention = sdpa
    try:
        yield
    finally:
        mx.fast.scaled_dot_product_attention = fast


# Planted bugs.
def ple_dropped(ours):
    ple = ours.model.layers[1].ple
    return _ple_zero(ple)


@contextlib.contextmanager
def _ple_zero(ple):
    cls = type(ple)
    original = cls.__call__

    def call(self, h, ids, st):
        original(self, h, ids, st)  # keep its state moving as normal
        return mx.zeros_like(h)

    cls.__call__ = call
    try:
        yield
    finally:
        cls.__call__ = original


def wrong_seed(ours):
    emb = ours.model.layers[1].ple.ple_embedding
    bad = mx.array(ngram.multipliers(248320, 3, ngram.layer_seed(1235, 0)), dtype=mx.int64)
    return replace(emb, "_mults", bad)


def norm_plus_one(ours):
    """Every norm scale read as (1 + stored), as if the file used the offset layout."""
    return all_of(replace(n, "weight", n.weight + 1) for n in modules(ours, Norm))


def top7(ours):
    return all_of(replace(m, "top_k", m.top_k - 1) for m in modules(ours, Q.MoE))


VARIANTS = {
    "correct": {
        "compiled_parts": compiled,
        "fp32_activations": fp32_activations,
        "unsorted_experts": unsorted_experts,
        "explicit_attention": explicit_attention,
    },
    "bug": {
        "ple_dropped": ple_dropped,
        "ngram_seed_1235": wrong_seed,
        "norm_plus_one": norm_plus_one,
        "top7_experts": top7,
    },
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    args = p.parse_args()
    path = DATA / "noise_floor.json"
    floor = json.loads(path.read_text())
    if "calibration" in floor:
        sys.exit("calibration already recorded")
    raw = (DATA / "eval_ids.json").read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == floor["eval_ids_sha256"]
    ids = mx.array(json.loads(raw))[None]
    prefill = floor["prefill"]

    ref, ours, _ = load_pair(Path(args.model_dir))
    set_reference_kernels(ref, True)
    base = teacher_forced_logprobs(reference_step(ref), ids, prefill)

    out = {}
    for kind, variants in VARIANTS.items():
        for name, make in variants.items():
            t = time.time()
            with make(ours):
                got = quality(base, teacher_forced_logprobs(our_step(ours), ids, prefill), ids)
            got["kind"] = kind
            out[name] = got
            print(
                f"{kind:7s} {name:18s} top1 {got['top1_agreement']:.4f}  dppl {got['perplexity_abs_diff']:.4f}  "
                f"kl_mean {got['kl_mean']:.5f}  kl_p99 {got['kl_p99']:.4f}  ({time.time() - t:.0f}s)",
                flush=True,
            )
    floor["calibration"] = out
    path.write_text(json.dumps(floor, indent=2) + "\n")


if __name__ == "__main__":
    main()
