import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def qwen4_path() -> Path:
    path = os.environ.get("BREAKAWAY_QWEN4")
    if not path:
        pytest.skip("set BREAKAWAY_QWEN4 to a Qwen4 MLX checkpoint directory")
    return Path(path)
