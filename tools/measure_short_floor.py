"""Measure the short-context noise floor: the reference with its kernels off against
the reference with its kernels on, on positions 100-399 of the frozen evaluation text
(below the indexer budget of 2,048 tokens).

The main floor (tests/data/noise_floor.json) is measured at positions 2,304+. Short
context has higher entropy, so any change in rounding flips more top-1 choices, and
our compiled decode step rounds differently there (masked attention over a fixed
number of rows). The bar applies the main bar's multiples to this floor. Written once
to tests/data/noise_floor_short.json and never re-measured to make a test pass.

usage: python tools/measure_short_floor.py MODEL_DIR
"""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.reference import (  # noqa: E402
    DATA,
    floor_dir,
    load_pair,
    quality,
    reference_step,
    set_reference_kernels,
    teacher_forced_logprobs,
)

PREFILL = 100  # first 100 tokens in one call, then one token per call
END = 400  # positions PREFILL - 1 .. END - 1 are scored


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    args = p.parse_args()
    out = floor_dir(args.model_dir) / "noise_floor_short.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        sys.exit(f"{out} exists; the floor is measured once")

    raw = (DATA / "eval_ids.json").read_text()
    ids = mx.array(json.loads(raw))[None][:, :END]
    ref, _, _ = load_pair(Path(args.model_dir))
    scored = slice(PREFILL - 1, None)

    set_reference_kernels(ref, True)
    kernels = teacher_forced_logprobs(reference_step(ref), ids, PREFILL)
    set_reference_kernels(ref, False)
    plain = teacher_forced_logprobs(reference_step(ref), ids, PREFILL)
    set_reference_kernels(ref, True)

    f = quality(kernels[scored], plain[scored], ids[:, scored])
    m = json.loads((DATA / "noise_floor.json").read_text())["bar"]["multiples_of_floor"]
    commit = (REPO / "pyproject.toml").read_text().split("mlx-lm.git@")[1][:40]
    floor = {
        "about": "reference kernels off vs reference kernels on (base), teacher-forced, "
        f"prefill {PREFILL}, scored positions {PREFILL - 1}-{END - 1} of tests/data/eval_ids.json",
        "eval_ids_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "prefill": PREFILL,
        "end": END,
        "mlx": version("mlx"),
        "mlx_lm_commit": commit,
        "floor": f,
        "bar": {
            "top1_agreement_min": 1 - m["top1_disagreement"] * (1 - f["top1_agreement"]),
            "perplexity_abs_diff_max": m["perplexity_abs_diff"] * f["perplexity_abs_diff"],
            "kl_mean_max": m["kl_mean"] * f["kl_mean"],
            "kl_p99_max": m["kl_p99"] * f["kl_p99"],
            "multiples_of_floor": m,
            "why": "the main bar's multiples (tests/data/noise_floor.json), applied to this floor",
        },
    }
    out.write_text(json.dumps(floor, indent=2) + "\n")
    print(json.dumps(floor, indent=2))


if __name__ == "__main__":
    main()
