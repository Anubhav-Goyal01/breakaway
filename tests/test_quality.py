"""The correctness bar: our engine against the reference as it normally runs
(fast kernels on), teacher-forced on a frozen ~2,500-token text.

The noise floor in data/noise_floor.json is how far the reference with its
kernels off lands from the reference with its kernels on: two correct
implementations of the same math. We must land at least that close. The floor
was measured once by tools/measure_noise_floor.py and is never re-measured or
moved to make this test pass.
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
    f = floor["floor"]
    print("\n%-20s %12s %12s" % ("", "ours", "floor"))
    for k in ["top1_agreement", "perplexity_abs_diff", "kl_mean", "kl_p99", "kl_max"]:
        print("%-20s %12.6f %12.6f" % (k, got[k], f[k]))

    assert got["top1_agreement"] >= f["top1_agreement"]
    assert got["perplexity_abs_diff"] <= f["perplexity_abs_diff"]
    assert got["kl_mean"] <= f["kl_mean"]
    assert got["kl_p99"] <= f["kl_p99"]
