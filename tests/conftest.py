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
def mtp_path() -> Path:
    path = os.environ.get("BREAKAWAY_QWEN4_MTP")
    if not path:
        pytest.skip("set BREAKAWAY_QWEN4_MTP to Qwen's mtp.* tensors (safetensors file or directory)")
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
def ours_alone(qwen4_path):
    """Our model alone, loaded as served (tables on the host): for the quality tests
    when the checkpoint's reference is frozen (tests/reference.frozen_reference), so
    the reference is never in memory. Warmed in small steps as load_pair does."""
    import json

    import mlx.core as mx

    from breakaway.engine import prefill
    from breakaway.load import load

    from .reference import DATA

    ours = load(qwen4_path)
    warm = mx.array(json.loads((DATA / "eval_ids.json").read_text())[:2048])[None]
    prefill(ours, warm, ours.make_cache(2048), 512)
    mx.clear_cache()
    return ours


@pytest.fixture(scope="session")
def qwen4(pair):
    return pair[1]


def layer_stacks(layer) -> list:
    """(module, attr) of each stack a served decoder layer can hold, listed here
    independently of the model's own list, so a stack the model forgets to share
    still shows: experts' gate+up, the shared expert's in, the mixer's in
    (attention's q, k, v and indexer projection, or DeltaNet's qkv, z, b, a)."""
    mixer = layer.linear_attn if layer.kind == "linear_attention" else layer.self_attn
    return [(layer.mlp.switch_mlp, "_gate_up"), (layer.mlp, "_shared_in"), (mixer, "_in")]


def assert_same_stacks(model, served) -> None:
    """Every stacked buffer the served model holds, this instance holds too, the same
    buffer: it runs the served paths."""
    n = 0
    for mine, theirs in zip(model.model.layers, served.model.layers, strict=True):
        for (dst, attr), (src, _) in zip(layer_stacks(mine), layer_stacks(theirs), strict=True):
            if attr in src.__dict__:
                assert dst.__dict__.get(attr) is src.__dict__[attr], f"{type(dst).__name__}.{attr} not shared"
                n += 1
    assert n, "the served model has no stacks"


@pytest.fixture(scope="session")
def qwen4_with(pair, qwen4_path):
    """Another instance of our model with other options, on the same weights (no
    second copy in memory), stacked as the served model is: load() does not stack
    shared weights, so the instance takes the main one's stacked buffers, which its
    parameters are views of. Usage: qwen4_with(compile_decode=False)."""
    from mlx.utils import tree_flatten

    from breakaway.load import load
    from breakaway.models import package_for

    built = {}

    def make(**options):
        key = tuple(sorted(options.items()))
        if key not in built:
            weights = dict(tree_flatten(pair[1].parameters()))
            model = load(qwen4_path, weights=weights, options=package_for(qwen4_path).Options(**options), map_host=False)
            model.share_stacks(pair[1])
            if model.options.use_kernels and model.options.stack_projections:  # else it runs unstacked by design
                assert_same_stacks(model, pair[1])
            built[key] = model
        return built[key]

    return make


def pytest_configure(config):
    """Keep at most 0.5 GB of freed buffers for reuse (MLX's default is ~38 GB here).
    Next to the 31 GB pair only ~6 GB is free, and the reference's 2,304-token prompt
    pass swapped with the default; with 0.5 GB it peaks at 1.5 GB free, no swap.
    Changes no result: which freed buffer gets reused, not what is computed."""
    import mlx.core as mx

    mx.set_cache_limit(512 * 1024**2)


@pytest.fixture(autouse=True)
def _free_buffer_cache():
    """Hand MLX's cache of freed buffers back after each test. Kept, buffers from
    earlier tests stack on the 31 GB pair and the next big prompt pass swaps."""
    yield
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()
