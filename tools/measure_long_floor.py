"""Measure the long-context noise floor: the reference with its kernels off against
the reference with its kernels on, teacher-forced in windows of one long sequence
(tests/data/long_eval_ids.json, code-heavy text: this repository's history and
source). Windows of 300 one-token steps start at 8,192, 16,384, 32,768 and 65,536,
where the indexer's sparse selection does the real work. The prompt pass between
windows goes in chunks of 2,048 tokens (mlx-lm's own default).

The bar applies the main bar's multiples: top-1 and KL to the pooled floor (1,200
positions), perplexity to each window's own floor. Pooled perplexity is one ratio
over all windows, and a window that rises cancels one that falls (window floors
0.0034-0.0355, pooled 0.0016), so it is not a bar.
Written to tests/data/noise_floor_long.json and never re-measured to make a test
pass.

usage: python tools/measure_long_floor.py MODEL_DIR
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
    LONG_STEPS,
    LONG_WINDOWS,
    chunked_feed,
    quality_windows,
    set_reference_kernels,
    teacher_forced_windows,
)


def reference_windows(ref, ids, kernels: bool):
    set_reference_kernels(ref, kernels)
    cache = ref.make_cache()
    call = lambda x: ref(x, cache=cache)  # noqa: E731
    out = teacher_forced_windows(chunked_feed(call, 2048), call, ids)
    set_reference_kernels(ref, True)
    mx.clear_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument(
        "--refreeze", metavar="REASON",
        help="rewrite the bar from a new measurement that must equal the frozen floor exactly",
    )
    args = p.parse_args()
    out = floor_dir(args.model_dir) / "noise_floor_long.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(out.read_text()) if out.exists() else None
    if frozen and not args.refreeze:
        sys.exit(f"{out} exists; the floor is measured once (--refreeze REASON changes only the bar)")
    from mlx_lm import load as load_reference

    mx.set_cache_limit(512 * 1024**2)  # freed buffers handed back: changes no value

    raw = (DATA / "long_eval_ids.json").read_text()
    ids = mx.array(json.loads(raw))[None]
    ref = load_reference(args.model_dir)[0]
    base = reference_windows(ref, ids, True)
    plain = reference_windows(ref, ids, False)
    f = quality_windows(base, plain)
    per_window = {str(P): quality_windows([b], [o]) for P, b, o in zip(LONG_WINDOWS, base, plain)}
    m = json.loads((DATA / "noise_floor.json").read_text())["bar"]["multiples_of_floor"]
    commit = (REPO / "pyproject.toml").read_text().split("mlx-lm.git@")[1][:40]
    floor = {
        "about": "reference kernels off vs reference kernels on (base), teacher-forced in windows of "
        f"{LONG_STEPS} one-token steps starting at {list(LONG_WINDOWS)} of tests/data/long_eval_ids.json, "
        "prompt pass in chunks of 2,048",
        "long_eval_ids_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "windows": list(LONG_WINDOWS),
        "steps": LONG_STEPS,
        "mlx": version("mlx"),
        "mlx_lm_commit": commit,
        "floor": f,
        "floor_per_window": per_window,
        "bar": {
            "top1_agreement_min": 1 - m["top1_disagreement"] * (1 - f["top1_agreement"]),
            "perplexity_abs_diff_max_per_window": {
                P: m["perplexity_abs_diff"] * w["perplexity_abs_diff"] for P, w in per_window.items()
            },
            "kl_mean_max": m["kl_mean"] * f["kl_mean"],
            "kl_p99_max": m["kl_p99"] * f["kl_p99"],
            "multiples_of_floor": m,
            "why": "the main bar's multiples (tests/data/noise_floor.json): top-1 and KL on the pooled "
            "floor, perplexity on each window's floor (pooled perplexity cancels across windows)",
        },
    }
    if frozen:
        for k in ("long_eval_ids_sha256", "floor", "floor_per_window"):
            if floor[k] != frozen[k]:
                sys.exit(f"re-measured {k} differs from the frozen one; not rewriting")
        floor["refrozen"] = [*frozen.get("refrozen", []), args.refreeze]
    out.write_text(json.dumps(floor, indent=2) + "\n")
    print(json.dumps(floor, indent=2))


if __name__ == "__main__":
    main()
