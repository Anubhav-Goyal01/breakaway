"""Twin test: our engine against the reference with its fast kernels switched off.

With our kernels and compiled decode switched off, our forward pass uses the same plain MLX ops in
the same order as the reference's plain path, so the two must agree exactly,
bit for bit. Any difference
means a changed computation, not rounding. This is a regression test for the
plain engine only: retire a case once the code it covers reorders or fuses ops
on purpose. The correctness bar is test_quality.py.
"""

import json

import tempfile

import mlx.core as mx
import numpy as np
import pytest

from .reference import DATA, our_step, reference_step, set_reference_kernels

CALLS = {
    "prompt 2304 (sparse prefill), then 8 single tokens": [2304] + [1] * 8,
    "prompt 2040, then 16 single tokens across 2048": [2040] + [1] * 16,
    "prompt in two chunks, 1500 + 1060": [1500, 1060],
    "prompt 2043 (not a multiple of 4), then 4, 8, 1, 3 tokens": [2043, 4, 8, 1, 3],
    "prompt 61, then 4 (no expert sort), 8 (expert sort), 1": [61, 4, 8, 1],
}


def _to_disk(x: mx.array) -> np.ndarray:
    """x's raw bits (bf16 as uint16) in a temporary file the OS can drop, not swap."""
    mx.eval(x)
    with tempfile.NamedTemporaryFile(prefix="twin-", suffix=".u16") as f:
        out = np.memmap(f.name, dtype=np.uint16, mode="w+", shape=x.shape)
    out[:] = np.array(x.view(mx.uint16))
    return out


@pytest.fixture(scope="module")
def plain_reference(pair):
    """The reference with its kernels off."""
    ref = pair[0]
    set_reference_kernels(ref, False)
    yield ref
    set_reference_kernels(ref, True)


@pytest.fixture(scope="module")
def plain_ours(qwen4_with):
    """Ours with our kernels and compiled decode off."""
    return qwen4_with(use_kernels=False, compile_decode=False)


@pytest.mark.parametrize("name", CALLS)
def test_twin_exact(plain_reference, plain_ours, name):
    ids = mx.array(json.loads((DATA / "eval_ids.json").read_text()))[None]
    ref_step, step = reference_step(plain_reference), our_step(plain_ours)
    pos = 0
    for n in CALLS[name]:
        x = ids[:, pos : pos + n]
        # One model at a time, the reference's logits parked on disk: next to the
        # 31 GB pair, both 2,304-token plain prompt passes at once swapped.
        a = _to_disk(ref_step(x))
        mx.clear_cache()
        b = step(x)
        mx.eval(b)
        assert np.array_equal(a, np.array(b.view(mx.uint16))), f"{name}: differs in call of {n} tokens at position {pos}"
        pos += n
