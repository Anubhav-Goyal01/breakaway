import os
from pathlib import Path

import pytest

if os.environ.get("BREAKAWAY_DEVICE") == "cpu":
    # CI runners may have no Metal device; the model-free tests run the same on CPU.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)


@pytest.fixture(scope="session")
def qwen4_path() -> Path:
    path = os.environ.get("BREAKAWAY_QWEN4")
    if not path:
        pytest.skip("set BREAKAWAY_QWEN4 to a Qwen4 MLX checkpoint directory")
    return Path(path)


@pytest.fixture(scope="session")
def capture():
    """Reference inputs/outputs recorded by tools/capture_reference.py."""
    path = os.environ.get("BREAKAWAY_CAPTURE")
    if not path:
        pytest.skip("set BREAKAWAY_CAPTURE to a file from tools/capture_reference.py")
    import mlx.core as mx

    return mx.load(path)


@pytest.fixture(scope="session")
def pair(qwen4_path):
    """(reference, ours, tokenizer), sharing one copy of the weights."""
    from .reference import load_pair

    return load_pair(qwen4_path)


@pytest.fixture(scope="session")
def qwen4(pair):
    return pair[1]


@pytest.fixture(scope="session")
def qwen4_with(pair, qwen4_path):
    """Another instance of our model with other options, on the same weights (no
    second copy in memory). Usage: qwen4_with(compile_decode=False)."""
    from mlx.utils import tree_flatten

    from breakaway.load import load
    from breakaway.models import package_for

    built = {}

    def make(**options):
        key = tuple(sorted(options.items()))
        if key not in built:
            weights = dict(tree_flatten(pair[1].parameters()))
            built[key] = load(qwen4_path, weights=weights, options=package_for(qwen4_path).Options(**options))
        return built[key]

    return make
