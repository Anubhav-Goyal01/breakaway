"""How close our outputs must be to the reference's, fixed before any comparison.

bfloat16 keeps 8 significant bits, so two correct orderings of the same math can differ by a
few roundings. A real bug misses these limits by orders of magnitude. Never loosen them to make
a test pass. Find the difference instead."""

import mlx.core as mx

MAX_REL = 2.0**-6
MEAN_REL = 2.0**-9


def errors(ours: mx.array, ref: mx.array) -> tuple[float, float]:
    a = ours.astype(mx.float32)
    b = ref.astype(mx.float32)
    diff = mx.abs(a - b)
    max_rel = (diff.max() / mx.maximum(mx.abs(b).max(), 1e-30)).item()
    mean_rel = (diff.mean() / mx.maximum(mx.abs(b).mean(), 1e-30)).item()
    return max_rel, mean_rel


def assert_close(ours: mx.array, ref: mx.array, what: str = "") -> None:
    assert ours.shape == ref.shape, f"{what}: shape {ours.shape} vs {ref.shape}"
    max_rel, mean_rel = errors(ours, ref)
    assert max_rel <= MAX_REL and mean_rel <= MEAN_REL, (
        f"{what}: max rel {max_rel:.2e} (limit {MAX_REL:.2e}), mean rel {mean_rel:.2e} (limit {MEAN_REL:.2e})"
    )
