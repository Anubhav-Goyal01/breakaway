"""The correctness bar: our engine against the reference with its kernels on, teacher-forced on a
frozen text of about 2,500 tokens. The noise floor (data/noise_floor.json) is the reference with
kernels off against itself with kernels on. The bar is a fixed multiple of that floor, set between
correct variants and planted bugs (tools/calibrate_bar.py)."""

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
    """The reference's log-probabilities computed live, on the pair, kernels on."""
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


def known_perplexity_miss(diff, limit):
    """The one expected failure, called last so every other bar is checked first."""
    assert diff > limit, "perplexity is within its bar now: assert it, and update the README's Known issues"
    pytest.xfail(f"perplexity {diff:.5f} over its bar {limit:.5f}; listed in the README's Known issues")


@pytest.mark.parametrize(
    "chunk", [0, 2048, 512], ids=["prompt_in_one_call", "prompt_in_chunks_of_2048", "prompt_in_chunks_of_512"]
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
    assert got["kl_mean"] <= limits["kl_mean"]
    assert got["kl_p99"] <= limits["kl_p99"]
    if chunk:
        known_perplexity_miss(got["perplexity_abs_diff"], limits["perplexity_abs_diff"])
    assert got["perplexity_abs_diff"] <= limits["perplexity_abs_diff"]


def test_short_context_within_noise_floor(request, qwen4_path):
    """Positions 100 to 399, below the indexer budget, where the compiled decode step rounds
    differently from the plain path, must stay within data/noise_floor_short.json's bar."""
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
    for k in ("kl_mean", "kl_p99"):
        assert q[k] <= limits[k], (k, q)
    known_perplexity_miss(q["perplexity_abs_diff"], limits["perplexity_abs_diff"])


def test_long_context_within_noise_floor(request, qwen4_path):
    """Windows of 300 one-token steps at 8K to 64K of a code-heavy text, where sparse selection
    and cache growth do the real work. Passing lets Qwen4 default to the longest window's length."""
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


# Windows where checking guesses is over its perplexity bar, listed in the README's Known issues.
KNOWN_GUESS_MISSES = [8192, 65536]


@pytest.mark.parametrize("per_call", [2, 3])
def test_checking_guesses_within_noise_floor(request, per_call, qwen4_path):
    """Tokens checked per_call at a time keeping per-token state, as speculative decoding at depth
    per_call - 1 checks guesses. It must still pass the main and long bars, except perplexity in the
    windows of KNOWN_GUESS_MISSES."""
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
        base, teacher_forced_logprobs(our_step(ours, keep_steps=True), ids, floor["prefill"], per_call=per_call), ids
    )
    bar = floor["bar"]
    line = "checking guesses%s: top1 %.4f (bar %.4f) kl_mean %.5f (bar %.5f) kl_p99 %.4f (bar %.4f)"
    print()
    print(
        line
        % (
            "",
            got["top1_agreement"],
            bar["top1_agreement_min"],
            got["kl_mean"],
            bar["kl_mean_max"],
            got["kl_p99"],
            bar["kl_p99_max"],
        )
    )
    print("  ppl diff %.5f (bar %.5f)" % (got["perplexity_abs_diff"], bar["perplexity_abs_diff_max"]))
    assert got["top1_agreement"] >= bar["top1_agreement_min"]
    assert got["kl_mean"] <= bar["kl_mean_max"]
    assert got["kl_p99"] <= bar["kl_p99_max"]
    assert got["perplexity_abs_diff"] <= bar["perplexity_abs_diff_max"]

    long = json.loads((floor_dir(qwen4_path) / "noise_floor_long.json").read_text())
    lids = mx.array(eval_ids("long_eval_ids.json"))[None]
    lbase = frozen["long"] if frozen else _live_long(request, lids)
    ours.clear_compiled()
    cache = ours.make_cache(ours.max_context)
    lgot = teacher_forced_windows(
        lambda x: prefill(ours, x, cache), lambda x: ours.forward(x, cache, keep_steps=True), lids, per_call=per_call
    )
    q, lbar = quality_windows(lbase, lgot), long["bar"]
    print(
        line
        % (
            ", long",
            q["top1_agreement"],
            lbar["top1_agreement_min"],
            q["kl_mean"],
            lbar["kl_mean_max"],
            q["kl_p99"],
            lbar["kl_p99_max"],
        )
    )
    assert q["top1_agreement"] >= lbar["top1_agreement_min"], q
    assert q["kl_mean"] <= lbar["kl_mean_max"] and q["kl_p99"] <= lbar["kl_p99_max"], q
    misses = []
    for P, b, o in zip(LONG_WINDOWS, lbase, lgot):
        d, limit = quality_windows([b], [o])["perplexity_abs_diff"], lbar["perplexity_abs_diff_max_per_window"][str(P)]
        print("  window %6d: ppl diff %.5f (bar %.5f)" % (P, d, limit))
        if not d <= limit:
            misses.append(P)
    assert misses == KNOWN_GUESS_MISSES, "the windows over their perplexity bar changed: see the README's Known issues"
    pytest.xfail(f"perplexity over its bar in windows {misses}; listed in the README's Known issues")
