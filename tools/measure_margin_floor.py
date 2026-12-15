"""The guess-check margin's floor: mlx-lm against itself, kernels on vs off, one-token calls,
teacher-forced on the windows in the checkpoint's guess_check_margin.json. Each cache is fed its
prompt with its own setting, in 2,048-token chunks. Prints the floor; the allowed margin is twice
its largest flipped margin, the multiple the other bars use.
usage: python tools/measure_margin_floor.py MODEL_DIR
"""

import json
import statistics
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load as load_reference

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.reference import DATA, floor_dir, set_reference_kernels  # noqa: E402


def main():
    model_dir = Path(sys.argv[1])
    ref = load_reference(str(model_dir))[0]
    ids = json.loads((DATA / "long_eval_ids.json").read_text())
    windows = json.loads((floor_dir(model_dir) / "guess_check_margin.json").read_text())["windows"]

    def call(cache, x, on):
        set_reference_kernels(ref, on)
        return ref(x, cache=cache)

    rows = []
    for start, n in windows:
        caches = {on: ref.make_cache() for on in (True, False)}
        for on, c in caches.items():
            for s in range(0, start, 2048):
                mx.eval(call(c, mx.array([ids[s : min(s + 2048, start)]]), on)[:, -1:])
            mx.clear_cache()
        for p in range(start, start + n):
            x = mx.array([[ids[p]]])
            a = call(caches[True], x, True)[0, -1].astype(mx.float32)
            b = call(caches[False], x, False)[0, -1].astype(mx.float32)
            top2 = mx.topk(a, 2)
            d, flip, margin = mx.stack(
                [mx.abs(a - b).max(), (mx.argmax(a) != mx.argmax(b)).astype(mx.float32), top2.max() - top2.min()]
            ).tolist()
            rows.append((d, bool(flip), margin))
        del caches
        mx.clear_cache()
    diffs = sorted(d for d, _, _ in rows)
    flipped = [m for _, f, m in rows if f]
    largest = max(flipped, default=None)
    print(
        json.dumps(
            {
                "positions": len(rows),
                "max_abs_logit_diff_median": statistics.median(diffs),
                "max_abs_logit_diff_p99": diffs[int(0.99 * len(diffs))],
                "argmax_flips": len(flipped),
                "largest_margin_flipped": largest,
                "allowed_margin": None if largest is None else 2 * largest,
            }
        )
    )


if __name__ == "__main__":
    main()
