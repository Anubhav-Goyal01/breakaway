"""Measure a part's limit for a new kernel, before the kernel is written: how far
the reference's plain-ops version of that part lands from the reference's own
kernel version, on recorded real inputs (prompt, then 3 single-token steps).

Writes tests/data/part_limits.json[PART] once; refuses if PART is already there.

usage: python tools/measure_part_limit.py MODEL_DIR CAPTURE.safetensors [CAPTURE ...] --part deltanet
"""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.reference import DATA  # noqa: E402
from tests.tolerance import errors  # noqa: E402

PHASES = ["prefill", "decode0", "decode1", "decode2"]
# Multiple of the measured difference allowed to a new kernel: same margin as the
# whole-model bar on perplexity and KL (see noise_floor.json "bar").
MARGIN = 2.0


def deltanet_cases(ref, capture):
    """(case name, reference ops output, reference kernel output) per layer and phase."""
    for i in (0, 1, 20):
        layer = ref.model.layers[i].linear_attn
        outs = {}
        for use_kernel in (False, True):
            layer._training = not use_kernel
            cache = ref.make_cache()[i]
            outs[use_kernel] = []
            for phase in PHASES:
                x = capture[f"{phase}/layers.{i}.mixer/call/in.x"]
                y = layer(x, cache=cache)
                mx.eval(y)
                outs[use_kernel].append(y)
        layer._training = False
        for p, a, b in zip(PHASES, outs[False], outs[True]):
            yield f"layer {i} {p}", a, b


PARTS = {"deltanet": deltanet_cases}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model_dir")
    a.add_argument("captures", nargs="+")
    a.add_argument("--part", required=True, choices=list(PARTS))
    args = a.parse_args()
    path = DATA / "part_limits.json"
    limits = json.loads(path.read_text()) if path.exists() else {}
    if args.part in limits:
        sys.exit(f"{args.part} already measured")

    from mlx_lm import load

    ref, _ = load(args.model_dir)
    worst_max = worst_mean = 0.0
    cases = {}
    for cap in args.captures:
        capture = mx.load(cap)
        for name, ops, kernel in PARTS[args.part](ref, capture):
            e = errors(ops, kernel)
            cases[f"{Path(cap).stem} {name}"] = {"max_rel": e[0], "mean_rel": e[1]}
            worst_max, worst_mean = max(worst_max, e[0]), max(worst_mean, e[1])
            print(f"{Path(cap).stem:10s} {name:22s} max {e[0]:.2e}  mean {e[1]:.2e}")
    commit = (REPO / "pyproject.toml").read_text().split("mlx-lm.git@")[1][:40]
    limits[args.part] = {
        "about": "reference plain ops vs reference kernel on this part, recorded inputs",
        "mlx": version("mlx"),
        "mlx_lm_commit": commit,
        "measured": {"max_rel": worst_max, "mean_rel": worst_mean, "cases": cases},
        "margin": MARGIN,
        "limit": {"max_rel": MARGIN * worst_max, "mean_rel": MARGIN * worst_mean},
    }
    path.write_text(json.dumps(limits, indent=2) + "\n")
    print("limit:", limits[args.part]["limit"])


if __name__ == "__main__":
    main()
