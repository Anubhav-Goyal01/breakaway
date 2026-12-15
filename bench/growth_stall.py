"""The stall when a cache's buffers grow: per-step decode latency across band edges.

The cache's positional buffers grow by grow_by positions when the sequence
reaches their end (Runtime.grow): a copy into bigger buffers, and the compiled
decode step traced again for the new size. This fills a cache to just below each
of --edges, then decodes one token per step, each finished before the next (so
every step's time is its own), and reports the steps around the edge against the
median step.
usage: python bench/growth_stall.py MODEL_DIR [--edges 8192 16384 32768] [--around 6]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from breakaway.engine import prefill  # noqa: E402
from breakaway.load import load  # noqa: E402

DATA = REPO / "tests" / "data"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--edges", type=int, nargs="+", default=[8192, 16384, 32768])
    p.add_argument("--around", type=int, default=6, help="steps decoded on each side of the edge")
    args = p.parse_args()
    model = load(Path(args.model_dir))
    ids = json.loads((DATA / "eval_ids.json").read_text())
    text = (ids * (max(args.edges) // len(ids) + 2))[: max(args.edges) + args.around]
    cache = model.make_cache(model.max_context)
    for edge in args.edges:
        start = edge - args.around
        y = mx.argmax(prefill(model, mx.array(text[cache.position : start])[None], cache)[:, -1:], -1)
        mx.eval(y)
        steps = []
        for _ in range(2 * args.around):
            before = cache.capacity
            t = time.perf_counter()
            y = mx.argmax(model.forward(y, cache)[:, -1:], -1)
            mx.eval(y)
            steps.append(
                {
                    "position": cache.position - 1,
                    "ms": round((time.perf_counter() - t) * 1e3, 2),
                    "grew": cache.capacity != before,
                }
            )
        typical = statistics.median(s["ms"] for s in steps if not s["grew"])
        stall = [s for s in steps if s["grew"]]
        print(
            json.dumps(
                {
                    "edge": edge,
                    "typical_step_ms": typical,
                    "growth_steps": stall,
                    "steps_after_growth_ms": [s["ms"] for s in steps if s["position"] >= edge][:4],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
