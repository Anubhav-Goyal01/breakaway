"""How close our outputs must be to the reference's. Fixed before any comparison.

The model runs in bfloat16, which keeps 8 significant bits: one rounding changes
a value by at most 2^-9 of its size. Two correct implementations of the same
math can round at different points (different op order, fused vs separate ops,
fp32 vs bf16 intermediates), so an output can differ by a few roundings.

Limits, relative to the reference's own scale:
- largest error <= 2^-6 of the largest reference value (8 worst-case roundings)
- average error <= 2^-9 of the average reference value (one rounding)

A real bug (wrong sign, wrong index, missing term) misses these by orders of
magnitude. Never loosen these to make a test pass; find the difference instead.

These limits apply to the plain parts. A part that gets its own kernel gets its
own limit, set before the kernel is written: the difference between the
reference's plain ops and the reference's kernel for that part, on recorded
inputs. The kernel must land within it. Whole-model correctness is judged by
test_quality.py, not by these limits.
"""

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
        f"{what}: max rel {max_rel:.2e} (limit {MAX_REL:.2e}), "
        f"mean rel {mean_rel:.2e} (limit {MEAN_REL:.2e})"
    )
