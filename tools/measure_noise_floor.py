"""Measure the noise floor: how far the reference with its kernels off lands from
the reference with its kernels on, on the frozen evaluation text.

Both are correct implementations of the same model; they differ only in rounding.
Our engine must land at least this close to the reference with kernels on. The
result is written once to tests/data/noise_floor.json and never re-measured to
make a test pass.

usage: python tools/measure_noise_floor.py MODEL_DIR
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

# First 2,304 tokens in one call (past 2,048, so sparse prefill runs), then one
# token per call (sparse decode).
PREFILL = 2304


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    args = p.parse_args()
    out = floor_dir(args.model_dir) / "noise_floor.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        sys.exit(f"{out} exists; the floor is measured once")

    raw = (DATA / "eval_ids.json").read_text()
    ids = mx.array(json.loads(raw))[None]
    ref, _, _ = load_pair(Path(args.model_dir))

    set_reference_kernels(ref, True)
    kernels = teacher_forced_logprobs(reference_step(ref), ids, PREFILL)
    again = teacher_forced_logprobs(reference_step(ref), ids, PREFILL)
    set_reference_kernels(ref, False)
    plain = teacher_forced_logprobs(reference_step(ref), ids, PREFILL)
    set_reference_kernels(ref, True)

    commit = (REPO / "pyproject.toml").read_text().split("mlx-lm.git@")[1][:40]
    floor = {
        "about": "reference kernels off vs reference kernels on (base), teacher-forced on tests/data/eval_ids.json",
        "rule": "ours vs reference kernels on: top1_agreement >= floor, perplexity_abs_diff <= floor, kl_mean <= floor, kl_p99 <= floor",
        "eval_ids_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "prefill": PREFILL,
        "mlx": version("mlx"),
        "mlx_lm_commit": commit,
        "floor": quality(kernels, plain, ids),
        "kernels_on_repeat": quality(kernels, again, ids),
    }
    if out.parent != DATA:
        # Another checkpoint: its bar is the main bar's frozen multiples (set 2026-12-11 by
        # tools/calibrate_bar.py on the uniform 4-bit file) applied to its own floor.
        m = json.loads((DATA / "noise_floor.json").read_text())["bar"]["multiples_of_floor"]
        f = floor["floor"]
        floor["bar"] = {
            "top1_agreement_min": 1 - m["top1_disagreement"] * (1 - f["top1_agreement"]),
            "perplexity_abs_diff_max": m["perplexity_abs_diff"] * f["perplexity_abs_diff"],
            "kl_mean_max": m["kl_mean"] * f["kl_mean"],
            "kl_p99_max": m["kl_p99"] * f["kl_p99"],
            "multiples_of_floor": m,
            "why": "tests/data/noise_floor.json's frozen multiples, applied to this checkpoint's floor",
        }
    out.write_text(json.dumps(floor, indent=2) + "\n")
    print(json.dumps(floor, indent=2))


if __name__ == "__main__":
    main()
