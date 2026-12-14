"""The reference engine (mlx-lm, pinned in pyproject.toml) and shared scoring.

The reference has two fast GPU kernels: one for Gated DeltaNet and one for
sparse attention during prefill. With them switched off it runs plain MLX ops,
which is the math our engine also uses today.
"""

import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

DATA = Path(__file__).parent / "data"


def floor_dir(model_dir) -> Path:
    """Where a checkpoint's frozen floors and limits live (noise_floor*.json,
    part_limits.json, guess_check_margin.json). The uniform 4-bit file's are in
    tests/data, as measured on 12-11; a file quantized otherwise has its own in
    tests/data/floors/<its quantization's hash>, measured once by the same tools
    (tools/measure_*), its bar the main bar's frozen multiples of its own floor."""
    import hashlib

    raw = json.loads((Path(model_dir) / "config.json").read_text())
    q = raw.get("quantization") or {}
    if all(not isinstance(v, (dict, bool)) for v in q.values()) and q.get("bits", 4) == 4 and q.get("group_size", 64) == 64:
        return DATA
    key = hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest()[:12]
    return DATA / "floors" / key


def load_pair(model_dir):
    """The reference and our model, sharing one copy of the weights in memory.

    Ours loads first (breakaway.load reads in pieces and drops each piece's file
    pages); the reference is then built lazily on our arrays. Tables are in memory
    here (map_host=False): the reference gathers table rows on the GPU, which makes a
    mapped table wholly resident (+11.5 GB wired), so a mapped pair is larger, not
    smaller. The mapped default is checked against this pair bit for bit
    (tests/test_load.py).
    """
    from mlx_lm import load as load_reference

    from breakaway.load import load

    ours = load(model_dir, map_host=False)
    ref, tokenizer = load_reference(str(model_dir), lazy=True)
    ref.load_weights(tree_flatten(ours.parameters()), strict=True)
    # Make the weights resident on the GPU in small steps before any test sends a
    # 2,000-token call: a first big call doing it at once swapped near the limit.
    from breakaway.engine import prefill

    warm = mx.array(json.loads((DATA / "eval_ids.json").read_text())[:2048])[None]
    prefill(ours, warm, ours.make_cache(2048), 512)
    mx.clear_cache()
    return ref, ours, tokenizer


def _evaluated_every(n: int):
    """The reference's plain delta-rule loop (mlx_lm.layers.recurrent.gated_delta_ops),
    same ops in the same order, evaluated every n tokens. Left as one lazy graph, a
    2,304-token prompt holds every step's state at once (6.7 GB above the weights,
    measured), which next to the 31 GB pair pushed a 48 GB machine into swap.
    Evaluation points do not change any value; the twin test checks it bit for bit."""
    from mlx_lm.layers import recurrent

    def gated_delta_ops(q, k, v, g, beta, state=None, mask=None):
        B, T, Hk, Dk = q.shape
        Hv, Dv = v.shape[-2:]
        if state is None:
            state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
        if (repeat_factor := Hv // Hk) > 1:
            q = mx.repeat(q, repeat_factor, -2)
            k = mx.repeat(k, repeat_factor, -2)
        ys = []
        for t in range(T):
            m = None if mask is None else mask[:, t]
            y, state = recurrent._gated_delta_step_ops(q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t], state, m)
            ys.append(y)
            if (t + 1) % n == 0 and t + 1 < T:
                mx.eval(state, ys)
        return mx.stack(ys, axis=1), state

    return gated_delta_ops


def set_reference_kernels(ref, on: bool) -> None:
    """Switch the reference's two fast kernels on (its default) or off."""
    from mlx_lm.layers import recurrent

    if not hasattr(recurrent, "_plain_gated_delta_ops"):
        recurrent._plain_gated_delta_ops = recurrent.gated_delta_ops
    recurrent.gated_delta_ops = recurrent._plain_gated_delta_ops if on else _evaluated_every(256)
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


def our_step(ours, max_len: int = 4096, chunk: int = 0, keep_steps: bool = False):
    """Our engine through its public interface (breakaway.engine.LanguageModel).
    chunk > 0: multi-token calls go through forward in chunks of that many tokens,
    each evaluated before the next (as breakaway.engine.prefill does)."""
    ours.clear_compiled()  # trace again: callers may have swapped code in (calibration variants)
    cache = ours.make_cache(max_len)

    def step(ids):
        if not chunk or ids.shape[1] <= chunk:
            return ours.forward(ids, cache, keep_steps=keep_steps and ids.shape[1] <= max(ours.compiled_lengths))
        parts = []
        for start in range(0, ids.shape[1], chunk):
            parts.append(ours.forward(ids[:, start : start + chunk], cache))
            mx.eval(parts[-1])
        return mx.concatenate(parts, axis=1)

    return step


ROWS = 128  # positions per piece when scoring: keeps temporaries ~0.1 GB at a 247k vocab


def _disk_rows(T: int, V: int) -> np.memmap:
    """A (T, V) float32 array in a temporary file (removed when the array is): its
    pages are file pages the OS can drop under pressure instead of swapping. Two
    full sets of log-probabilities next to the 31 GB pair swapped a 48 GB machine."""
    with tempfile.NamedTemporaryFile(prefix="logprobs-", suffix=".f32") as f:
        return np.memmap(f.name, dtype=np.float32, mode="w+", shape=(T, V))


def _log_softmax(logits: mx.array) -> mx.array:
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def teacher_forced_logprobs(step, ids: mx.array, prefill: int, per_call: int = 1) -> np.ndarray:
    """Next-token log-probabilities at every position of `ids` (1, T), float32.

    The first `prefill` tokens go in one call (the prompt path), the rest one
    token per call (the decode path; per_call > 1: that many per call, as when
    checking guesses). Returns (T, vocab) as a numpy array on disk
    (see _disk_rows); each row is computed exactly as on a whole array.
    """
    logits = step(ids[:, :prefill])[0]
    mx.eval(logits)
    out = _disk_rows(ids.shape[1], logits.shape[-1])
    for s in range(0, prefill, ROWS):
        e = min(s + ROWS, prefill)
        out[s:e] = np.array(_log_softmax(logits[s:e]))
    del logits
    for t in range(prefill, ids.shape[1], per_call):
        e = min(t + per_call, ids.shape[1])
        out[t:e] = np.array(_log_softmax(step(ids[:, t:e])[0]))
    return out


LONG_WINDOWS = (8192, 16384, 32768, 65536)  # long-context windows start here
LONG_STEPS = 300  # one-token steps per window


def teacher_forced_windows(
    feed, step, ids: mx.array, windows=LONG_WINDOWS, n: int = LONG_STEPS, per_call: int = 1
) -> list:
    """Teacher-forced log-probabilities in windows of one long sequence.

    For each start P: the prompt path brings the sequence to P (`feed(ids)`: any
    number of tokens, returns the last logits), then `n` one-token calls
    (`step(ids)`) consume tokens P..P+n-1. Returns, per window, (n + 1, vocab)
    log-probabilities for positions P-1..P+n-1, paired with ids[P-1 : P+n].
    """
    out, pos = [], 0
    for P in windows:
        lp = [feed(ids[:, pos:P])[0, -1:].astype(mx.float32)]
        for t in range(P, P + n, per_call):
            lp.append(step(ids[:, t : min(t + per_call, P + n)])[0].astype(mx.float32))
            mx.eval(lp[-1])
        lp = mx.concatenate(lp, axis=0)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        mx.eval(lp)
        out.append((lp, ids[:, P - 1 : P + n]))
        pos = P + n
    return out


def chunked_feed(call, chunk: int):
    """A feed for teacher_forced_windows: `call(ids)` on chunks, each evaluated."""

    def feed(ids):
        last = None
        for s in range(0, ids.shape[1], chunk):
            last = call(ids[:, s : s + chunk])[:, -1:]
            mx.eval(last)
        return last

    return feed


def quality_windows(base: list, other: list) -> dict:
    """quality() over several windows from teacher_forced_windows, pooled: each
    window's last position is dropped on its own (it predicts a token outside it)."""
    a = mx.concatenate([lp[:-1] for lp, _ in base])
    b = mx.concatenate([lp[:-1] for lp, _ in other])
    target = mx.concatenate([ids[0, 1:] for _, ids in base])[None]
    return _quality(a, b, target[0, :, None])


def quality(base: mx.array, other: mx.array, ids: mx.array) -> dict:
    """Compare `other` to `base` (both from teacher_forced_logprobs on `ids`).

    Position t predicts token t + 1, so the last position is not scored.
    """
    return _quality(base[:-1], other[:-1], ids[0, 1:, None])


def _quality(a, b, target: mx.array) -> dict:
    """a, b: (N, vocab) log-probabilities (mx arrays or numpy arrays on disk). Per-
    position values are computed ROWS positions at a time, then reduced exactly as
    on whole arrays."""
    nll_a, nll_b, kl, same = [], [], [], []
    for s in range(0, a.shape[0], ROWS):
        x, y, t = mx.array(a[s : s + ROWS]), mx.array(b[s : s + ROWS]), target[s : s + ROWS]
        nll_a.append(-mx.take_along_axis(x, t, axis=-1))
        nll_b.append(-mx.take_along_axis(y, t, axis=-1))
        kl.append((mx.exp(x) * (x - y)).sum(axis=-1))  # KL(base || other) per position
        same.append(mx.argmax(x, -1) == mx.argmax(y, -1))
        mx.eval(nll_a[-1], nll_b[-1], kl[-1], same[-1])
    nll_a, nll_b = mx.concatenate(nll_a).mean(), mx.concatenate(nll_b).mean()
    kl, same = mx.concatenate(kl), mx.concatenate(same)
    kl_sorted = mx.sort(kl)
    return {
        "positions": int(a.shape[0]),
        "top1_agreement": same.astype(mx.float32).mean().item(),
        "perplexity_base": mx.exp(nll_a).item(),
        "perplexity_other": mx.exp(nll_b).item(),
        "perplexity_abs_diff": abs(mx.exp(nll_a).item() - mx.exp(nll_b).item()),
        "kl_mean": kl.mean().item(),
        "kl_p99": kl_sorted[int(0.99 * (kl.shape[0] - 1))].item(),
        "kl_max": kl.max().item(),
    }
