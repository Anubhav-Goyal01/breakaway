import os
from pathlib import Path

import pytest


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
