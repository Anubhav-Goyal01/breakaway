"""The correctness bar: our engine against the reference with its kernels on, teacher-forced on a
frozen ~2,500-token text. The floor (data/noise_floor.json) is the reference with kernels off against
itself with kernels on. The floor is measured from the reference alone; the bar is a fixed multiple
of it, set between correct variants and planted bugs (tools/calibrate_bar.py).
"""

import hashlib
import json

import mlx.core as mx
import pytest

from .reference import (
    DATA,
    LONG_STEPS,
    LONG_WINDOWS,
    chunked_feed,
    eval_ids,
    floor_dir,
    frozen_reference,
    our_step,
    quality,
    quality_windows,
    reference_step,
    set_reference_kernels,
    teacher_forced_logprobs,
    teacher_forced_windows,
)


def _ours(request, frozen):
    """Our model: alone when the reference is frozen, else the pair's (shared weights)."""
    return request.getfixturevalue("ours_alone") if frozen else request.getfixturevalue("pair")[1]


def _live(request, compute):
    """The reference's log-probabilities computed now, on the pair, kernels on."""
    ref = request.getfixturevalue("pair")[0]
    set_reference_kernels(ref, True)
    return compute(ref)


def _live_long(request, ids):
    def compute(ref):
        ref_cache = ref.make_cache()
        ref_call = lambda x: ref(x, cache=ref_cache)
        return teacher_forced_windows(chunked_feed(ref_call, 2048), ref_call, ids)

    base = _live(request, compute)
    mx.clear_cache()
    return base


KNOWN_MISS = pytest.mark.xfail(strict=True, reason="perplexity over its bar; listed in the README's Known issues")


@pytest.mark.parametrize(
    "chunk", [0, pytest.param(512, marks=KNOWN_MISS)], ids=["prompt_in_one_call", "prompt_in_chunks_of_512"]
)
def test_within_noise_floor(request, chunk, qwen4_path):
    frozen = frozen_reference(qwen4_path)
    ours = _ours(request, frozen)
    floor = json.loads((floor_dir(qwen4_path) / "noise_floor.json").read_text())
    raw = (DATA / "eval_ids.json").read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == floor["eval_ids_sha256"], "evaluation text changed"
    ids = mx.array(json.loads(raw))[None]

    base = (
        frozen["main"]
        if frozen
        else _live(request, lambda ref: teacher_forced_logprobs(reference_step(ref), ids, floor["prefill"]))
    )
    got = quality(base, teacher_forced_logprobs(our_step(ours, chunk=chunk), ids, floor["prefill"]), ids)
    f, bar = floor["floor"], floor["bar"]
    print("\n%-20s %12s %12s %12s" % ("", "ours", "floor", "bar"))
    limits = {
        "top1_agreement": bar["top1_agreement_min"],
        "perplexity_abs_diff": bar["perplexity_abs_diff_max"],
        "kl_mean": bar["kl_mean_max"],
        "kl_p99": bar["kl_p99_max"],
    }
    for k, limit in limits.items():
        print("%-20s %12.6f %12.6f %12.6f" % (k, got[k], f[k], limit))

    assert got["top1_agreement"] >= limits["top1_agreement"]
    assert got["perplexity_abs_diff"] <= limits["perplexity_abs_diff"]
    assert got["kl_mean"] <= limits["kl_mean"]
    assert got["kl_p99"] <= limits["kl_p99"]


@KNOWN_MISS
def test_short_context_within_noise_floor(request, qwen4_path):
    """Positions 100-399, below the indexer budget, where our compiled decode step
    rounds differently from the plain path (masked attention over a fixed number of
    rows instead of exactly the past tokens). Floor and bar frozen in
    data/noise_floor_short.json (tools/measure_short_floor.py)."""
    frozen = frozen_reference(qwen4_path)
    ours = _ours(request, frozen)
    floor = json.loads((floor_dir(qwen4_path) / "noise_floor_short.json").read_text())
    raw = (DATA / "eval_ids.json").read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == floor["eval_ids_sha256"], "evaluation text changed"
    P, end = floor["prefill"], floor["end"]
    ids = mx.array(json.loads(raw))[None][:, :end]

    base = (
        frozen["short"] if frozen else _live(request, lambda ref: teacher_forced_logprobs(reference_step(ref), ids, P))
    )
    got = teacher_forced_logprobs(our_step(ours), ids, P)
    scored = slice(P - 1, None)
    q = quality(base[scored], got[scored], ids[:, scored])
    f, bar = floor["floor"], floor["bar"]
    print("\nshort context %-20s %12s %12s %12s" % ("", "ours", "floor", "bar"))
    limits = {
        "top1_agreement": bar["top1_agreement_min"],
        "perplexity_abs_diff": bar["perplexity_abs_diff_max"],
        "kl_mean": bar["kl_mean_max"],
        "kl_p99": bar["kl_p99_max"],
    }
    for k, limit in limits.items():
        print("%-20s %12.6f %12.6f %12.6f" % (k, q[k], f[k], limit))
    assert q["top1_agreement"] >= limits["top1_agreement"], q
    for k in ("perplexity_abs_diff", "kl_mean", "kl_p99"):
        assert q[k] <= limits[k], (k, q)


def test_long_context_within_noise_floor(request, qwen4_path):
    """Windows of 300 one-token steps at 8K, 16K, 32K and 64K of a code-heavy text,
    where the indexer's sparse selection and the cache's growth do the real work.
    The prompt pass goes through breakaway.engine.prefill (its default chunks, 2,048,
    as the reference is fed), the cache
    starts at one band and grows. Floor and bar frozen in data/noise_floor_long.json
    (tools/measure_long_floor.py): top-1 and KL pooled over the windows, perplexity
    per window (pooled, a window that rises cancels one that falls). Passing it is
    what lets Qwen4 set default_context to the longest window's length."""
    from breakaway.engine import prefill

    frozen = frozen_reference(qwen4_path)
    ours = _ours(request, frozen)
    # The default cap may not exceed what this test checks.
    assert ours.default_context <= LONG_WINDOWS[-1] + LONG_STEPS
    floor = json.loads((floor_dir(qwen4_path) / "noise_floor_long.json").read_text())
    raw = (DATA / "long_eval_ids.json").read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == floor["long_eval_ids_sha256"], "evaluation text changed"
    assert tuple(floor["windows"]) == LONG_WINDOWS
    ids = mx.array(json.loads(raw))[None]

    base = frozen["long"] if frozen else _live_long(request, ids)

    ours.clear_compiled()
    cache = ours.make_cache(ours.max_context)
    got = teacher_forced_windows(lambda x: prefill(ours, x, cache), lambda x: ours.forward(x, cache), ids)
    assert cache.capacity < cache.max_len  # grown per band, not reserved
    q = quality_windows(base, got)
    f, bar = floor["floor"], floor["bar"]
    print("\nlong context %-20s %12s %12s %12s" % ("", "ours", "floor", "bar"))
    limits = {"top1_agreement": bar["top1_agreement_min"], "kl_mean": bar["kl_mean_max"], "kl_p99": bar["kl_p99_max"]}
    for k, limit in limits.items():
        print("%-20s %12.6f %12.6f %12.6f" % (k, q[k], f[k], limit))
    ppl = {}
    for P, b, o in zip(LONG_WINDOWS, base, got):
        w = quality_windows([b], [o])
        ppl[P] = w["perplexity_abs_diff"]
        print(
            "window %6d: ppl diff %.5f (floor %.5f, bar %.5f)  top1 %.4f  kl_mean %.5f  kl_p99 %.4f"
            % (
                P,
                ppl[P],
                floor["floor_per_window"][str(P)]["perplexity_abs_diff"],
                bar["perplexity_abs_diff_max_per_window"][str(P)],
                w["top1_agreement"],
                w["kl_mean"],
                w["kl_p99"],
            )
        )
    assert q["top1_agreement"] >= limits["top1_agreement"], q
    for k in ("kl_mean", "kl_p99"):
        assert q[k] <= limits[k], (k, q)
    for P, d in ppl.items():
        assert d <= bar["perplexity_abs_diff_max_per_window"][str(P)], ("perplexity_abs_diff", P, ppl)


@KNOWN_MISS
def test_checking_guesses_within_noise_floor(request, qwen4_path):
    """Decoding as speculative decoding does without exact_short_calls: after the
    prompt, two tokens per call, keeping per-token state (the guess-checking call).
    Its rounding differs from one-token calls; it must still pass the same frozen
    bars: the main one and the long-context one."""
    from breakaway.engine import prefill

    frozen = frozen_reference(qwen4_path)
    ours = _ours(request, frozen)
    floor = json.loads((floor_dir(qwen4_path) / "noise_floor.json").read_text())
    ids = mx.array(eval_ids())[None]
    base = (
        frozen["main"]
        if frozen
        else _live(request, lambda ref: teacher_forced_logprobs(reference_step(ref), ids, floor["prefill"]))
    )
    got = quality(
        base, teacher_forced_logprobs(our_step(ours, keep_steps=True), ids, floor["prefill"], per_call=2), ids
    )
    bar = floor["bar"]
    print(
        "\nchecking guesses: top1 %.4f ppl diff %.5f kl_mean %.5f kl_p99 %.4f"
        % (got["top1_agreement"], got["perplexity_abs_diff"], got["kl_mean"], got["kl_p99"])
    )
    assert got["top1_agreement"] >= bar["top1_agreement_min"]
    assert got["perplexity_abs_diff"] <= bar["perplexity_abs_diff_max"]
    assert got["kl_mean"] <= bar["kl_mean_max"]
    assert got["kl_p99"] <= bar["kl_p99_max"]

    long = json.loads((floor_dir(qwen4_path) / "noise_floor_long.json").read_text())
    lids = mx.array(eval_ids("long_eval_ids.json"))[None]
    lbase = frozen["long"] if frozen else _live_long(request, lids)
    ours.clear_compiled()
    cache = ours.make_cache(ours.max_context)
    lgot = teacher_forced_windows(
        lambda x: prefill(ours, x, cache), lambda x: ours.forward(x, cache, keep_steps=True), lids, per_call=2
    )
    q, lbar = quality_windows(lbase, lgot), long["bar"]
    print(
        "checking guesses, long: top1 %.4f kl_mean %.5f kl_p99 %.4f" % (q["top1_agreement"], q["kl_mean"], q["kl_p99"])
    )
    assert q["top1_agreement"] >= lbar["top1_agreement_min"], q
    assert q["kl_mean"] <= lbar["kl_mean_max"] and q["kl_p99"] <= lbar["kl_p99_max"], q
    for P, b, o in zip(LONG_WINDOWS, lbase, lgot):
        d = quality_windows([b], [o])["perplexity_abs_diff"]
        print("  window %6d: ppl diff %.5f (bar %.5f)" % (P, d, lbar["perplexity_abs_diff_max_per_window"][str(P)]))
        assert d <= lbar["perplexity_abs_diff_max_per_window"][str(P)], (P, d)
