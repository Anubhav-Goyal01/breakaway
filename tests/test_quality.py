"""The correctness bar: our engine against the reference as it normally runs
(fast kernels on), teacher-forced on a frozen ~2,500-token text.

The noise floor in data/noise_floor.json is how far the reference with its
kernels off lands from the reference with its kernels on: two correct
implementations of the same math. A correct change to our engine rounds
differently and can land a little past the floor, so the bar is a multiple of
it, set in the gap between measured correct variants and planted bugs
(tools/calibrate_bar.py). Floor and bar were set once, before any speed work,
and are never moved to make this test pass.
"""

import hashlib
import json

import mlx.core as mx

from .reference import DATA, our_step, quality, reference_step, set_reference_kernels, teacher_forced_logprobs


def test_within_noise_floor(pair):
    ref, ours, _ = pair
    floor = json.loads((DATA / "noise_floor.json").read_text())
    raw = (DATA / "eval_ids.json").read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == floor["eval_ids_sha256"], "evaluation text changed"
    ids = mx.array(json.loads(raw))[None]

    set_reference_kernels(ref, True)
    base = teacher_forced_logprobs(reference_step(ref), ids, floor["prefill"])
    got = quality(base, teacher_forced_logprobs(our_step(ours), ids, floor["prefill"]), ids)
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
