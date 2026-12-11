"""The reference engine (mlx-lm, pinned in pyproject.toml) and shared scoring.

The reference has two fast GPU kernels: one for Gated DeltaNet and one for
sparse attention during prefill. With them switched off it runs plain MLX ops,
which is the math our engine also uses today.
"""

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

DATA = Path(__file__).parent / "data"


def load_pair(model_dir):
    """The reference and our model, sharing one copy of the weights in memory."""
    from mlx_lm import load as load_reference

    from breakaway.load import load

    ref, tokenizer = load_reference(str(model_dir))
    ours = load(model_dir, weights=dict(tree_flatten(ref.parameters())))
    return ref, ours, tokenizer


def set_reference_kernels(ref, on: bool) -> None:
    """Switch the reference's two fast kernels on (its default) or off."""
    for layer in ref.model.layers:
        if hasattr(layer, "linear_attn"):
            # The reference uses its kernel when not training.
            layer.linear_attn._training = not on
        if hasattr(layer, "self_attn"):
            layer.self_attn.sparse_prefill_fused = on
            # Off: long prompts use the masked path at any length.
            layer.self_attn.sparse_prefill_min_context = 0 if on else 10**9


def reference_step(ref):
    cache = ref.make_cache()
    return lambda ids: ref(ids, cache=cache)


def our_step(ours, max_len: int = 4096, chunk: int = 0):
    """Our engine through its public interface (breakaway.engine.LanguageModel).
    chunk > 0: multi-token calls go through forward in chunks of that many tokens,
    each evaluated before the next (as breakaway.engine.prefill does)."""
    ours.clear_compiled()  # trace again: callers may have swapped code in (calibration variants)
    cache = ours.make_cache(max_len)

    def step(ids):
        if not chunk or ids.shape[1] <= chunk:
            return ours.forward(ids, cache)
        parts = []
        for start in range(0, ids.shape[1], chunk):
            parts.append(ours.forward(ids[:, start : start + chunk], cache))
            mx.eval(parts[-1])
        return mx.concatenate(parts, axis=1)

    return step


def teacher_forced_logprobs(step, ids: mx.array, prefill: int) -> mx.array:
    """Next-token log-probabilities at every position of `ids` (1, T), float32.

    The first `prefill` tokens go in one call (the prompt path), the rest one
    token per call (the decode path). Returns (T, vocab).
    """
    out = []
    logits = step(ids[:, :prefill])[0].astype(mx.float32)
    out.append(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
    mx.eval(out[-1])
    for t in range(prefill, ids.shape[1]):
        logits = step(ids[:, t : t + 1])[0].astype(mx.float32)
        out.append(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
        mx.eval(out[-1])
    return mx.concatenate(out, axis=0)


def quality(base: mx.array, other: mx.array, ids: mx.array) -> dict:
    """Compare `other` to `base` (both from teacher_forced_logprobs on `ids`).

    Position t predicts token t + 1, so the last position is not scored.
    """
    a, b = base[:-1], other[:-1]
    target = ids[0, 1:, None]
    nll_a = -mx.take_along_axis(a, target, axis=-1).mean()
    nll_b = -mx.take_along_axis(b, target, axis=-1).mean()
    kl = (mx.exp(a) * (a - b)).sum(axis=-1)  # KL(base || other) per position
    kl_sorted = mx.sort(kl)
    return {
        "positions": int(a.shape[0]),
        "top1_agreement": (mx.argmax(a, -1) == mx.argmax(b, -1)).astype(mx.float32).mean().item(),
        "perplexity_base": mx.exp(nll_a).item(),
        "perplexity_other": mx.exp(nll_b).item(),
        "perplexity_abs_diff": abs(mx.exp(nll_a).item() - mx.exp(nll_b).item()),
        "kl_mean": kl.mean().item(),
        "kl_p99": kl_sorted[int(0.99 * (kl.shape[0] - 1))].item(),
        "kl_max": kl.max().item(),
    }
