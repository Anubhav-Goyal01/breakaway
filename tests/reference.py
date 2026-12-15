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


def eval_ids(name: str = "eval_ids.json") -> list[int]:
    """The token ids of an evaluation text in tests/data."""
    return json.loads((DATA / name).read_text())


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


# Frozen reference: the reference's teacher-forced log-probabilities, computed once per
# checkpoint by tools/freeze_reference.py (load_pair, kernels on, the helpers above), so
# the quality tests load only our model. Full-vocab float32, the exact arrays the tests
# would compute live: a drop-in for the live base, not an approximation. The arrays
# (~4 GB) live outside git under REFERENCE_DIR/<weights key>; the committed record
# (floor_dir/frozen_reference.json) holds each array's sha256 and shape and what made it.
# The weights key hashes the weight files' bytes: floor_dir keys on the quantization only,
# and two checkpoints quantized alike must not share a reference.
FROZEN = ("main", "short", "long")
REFERENCE_DIR = Path(
    __import__("os").environ.get("BREAKAWAY_REFERENCE_DIR", Path.home() / ".cache" / "breakaway" / "reference")
)


def _sha256(path: Path, block: int = 1 << 24) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def weights_key(model_dir) -> str:
    """sha256 (16 hex) over the checkpoint's *.safetensors bytes, in name order. Cached
    in REFERENCE_DIR/weights_keys.json by (name, size, mtime) of every file."""
    import hashlib

    files = sorted(Path(model_dir).glob("*.safetensors"))
    stamp = [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    cache_file = REFERENCE_DIR / "weights_keys.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    hit = cache.get(str(Path(model_dir).resolve()))
    if hit and hit["files"] == stamp:
        return hit["key"]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(_sha256(f).encode())
    key = h.hexdigest()[:16]
    cache[str(Path(model_dir).resolve())] = {"files": stamp, "key": key}
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache, indent=1))
    return key


def frozen_record_path(model_dir) -> Path:
    return floor_dir(model_dir) / "frozen_reference.json"


def frozen_files(model_dir, name: str, record: dict) -> list:
    """The .npy files of one frozen array: one, or one per long window."""
    d = REFERENCE_DIR / record["weights_key"]
    if name == "long":
        return [d / f"long_{P}.npy" for P in record["arrays"]["long"]["windows"]]
    return [d / f"{name}.npy"]


_FROZEN_CACHE: dict = {}


def frozen_reference(model_dir):
    """{"main": (T, V) memmap, "short": memmap, "long": [(lp, ids-slice), ...]} when this
    checkpoint has all three frozen and present, else None (the tests then compute the
    reference live on the pair). A record that does not match these weights, or an
    array whose bytes do not match its recorded sha256, fails: never a silent skip."""
    key = str(Path(model_dir).resolve())
    if key in _FROZEN_CACHE:
        return _FROZEN_CACHE[key]
    rec_path = frozen_record_path(model_dir)
    if not rec_path.exists():
        _FROZEN_CACHE[key] = None
        return None
    record = json.loads(rec_path.read_text())
    if any(n not in record.get("arrays", {}) for n in FROZEN):
        _FROZEN_CACHE[key] = None
        return None
    files = {n: frozen_files(model_dir, n, record) for n in FROZEN}
    if not all(f.exists() for fs in files.values() for f in fs):
        print(f"\nfrozen reference recorded in {rec_path} but not present under {REFERENCE_DIR}: computing it live")
        _FROZEN_CACHE[key] = None
        return None
    assert weights_key(model_dir) == record["weights_key"], ("frozen reference made from other weights", rec_path)
    fdir, a = floor_dir(model_dir), record["arrays"]
    main_f = json.loads((fdir / "noise_floor.json").read_text())
    short_f = json.loads((fdir / "noise_floor_short.json").read_text())
    long_f = json.loads((fdir / "noise_floor_long.json").read_text())
    assert (a["main"]["prefill"], a["main"]["eval_ids_sha256"]) == (main_f["prefill"], main_f["eval_ids_sha256"]), rec_path
    assert (a["short"]["prefill"], a["short"]["end"], a["short"]["eval_ids_sha256"]) == (
        short_f["prefill"], short_f["end"], short_f["eval_ids_sha256"]), rec_path
    assert (tuple(a["long"]["windows"]), a["long"]["long_eval_ids_sha256"]) == (
        LONG_WINDOWS, long_f["long_eval_ids_sha256"]), rec_path
    out = {}
    for n in FROZEN:
        meta = record["arrays"][n]
        shas = meta["sha256"] if n == "long" else [meta["sha256"]]
        arrs = []
        for f, sha in zip(files[n], shas, strict=True):
            assert _sha256(f) == sha, ("frozen reference changed on disk", f)
            arrs.append(np.load(f, mmap_mode="r"))
        out[n] = arrs if n == "long" else arrs[0]
    long_ids = mx.array(json.loads((DATA / "long_eval_ids.json").read_text()))[None]
    out["long"] = [
        (mx.array(np.asarray(lp)), long_ids[:, P - 1 : P + LONG_STEPS])
        for P, lp in zip(record["arrays"]["long"]["windows"], out["long"], strict=True)
    ]
    _FROZEN_CACHE[key] = out
    return out
