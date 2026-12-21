import os
from pathlib import Path

import pytest

if os.environ.get("BREAKAWAY_DEVICE") == "cpu":
    # CI runners may have no Metal device; the model-free tests run the same on CPU.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)


def share_stacks(model, other) -> None:
    """Give model, loaded on other's parameters, other's stacked buffers (stacking them again would copy)."""
    from breakaway.models.qwen4.model import layer_stack_groups
    from breakaway.nn import same_quantization

    if not (model.options.use_kernels and model.options.stack_projections):
        return
    for mine, theirs in zip(model.model.layers, other.model.layers, strict=True):
        for (dst, attr, parts), (src, _, their_parts) in zip(
            layer_stack_groups(mine), layer_stack_groups(theirs), strict=True
        ):
            stacked = src.__dict__.get(attr)
            if stacked is None and not same_quantization(their_parts):
                continue
            if stacked is None:
                raise ValueError(f"the other instance is not stacked ({type(src).__name__}.{attr})")
            for m, o in zip(parts, their_parts, strict=True):
                if any(getattr(m, n) is not getattr(o, n) for n in ("weight", "scales", "biases")):
                    raise ValueError(f"not loaded on the other instance's parameters ({type(src).__name__}.{attr})")
            object.__setattr__(dst, attr, stacked)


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
    """Our model alone, loaded as served with tables on the host, for quality tests whose
    reference is frozen. The reference is then never in memory."""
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
    """(module, attr) of each stack a served decoder layer can hold. Listed apart from the
    model's own list, so a stack the model forgets to share still shows."""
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
    """Another instance of our model with other options, on the same weights and stacked as
    served. Usage: qwen4_with(compile_decode=False)."""
    from mlx.utils import tree_flatten

    from breakaway.load import load
    from breakaway.models import package_for

    built = {}

    def make(**options):
        key = tuple(sorted(options.items()))
        if key not in built:
            weights = dict(tree_flatten(pair[1].parameters()))
            model = load(
                qwen4_path, weights=weights, options=package_for(qwen4_path).Options(**options), map_host=False
            )
            share_stacks(model, pair[1])
            if model.options.use_kernels and model.options.stack_projections:  # else it runs unstacked by design
                assert_same_stacks(model, pair[1])
            built[key] = model
        return built[key]

    return make


def _needs_weights(item) -> bool:
    import inspect

    if {"qwen4", "pair", "mtp_path"} & set(item.fixturenames):
        return True
    funcs = [d.func for name in item.fixturenames for d in item._fixtureinfo.name2fixturedefs.get(name, ())]
    return any(" load(" in inspect.getsource(f) for f in [*funcs, item.function])


def pytest_collection_modifyitems(config, items):
    """With BREAKAWAY_QWEN4 a folder holding only the tokenizer and config (as in CI), the tests that need the
    weights are skipped and the rest run."""
    path = os.environ.get("BREAKAWAY_QWEN4")
    if not path or any(Path(path).glob("model*.safetensors")):
        return
    skip = pytest.mark.skip(reason="BREAKAWAY_QWEN4 holds no weights")
    for item in items:
        if "qwen4_path" in item.fixturenames and _needs_weights(item):
            item.add_marker(skip)


def pytest_configure(config):
    """Keep at most 0.5 GB of freed buffers, so the reference's prompt pass fits beside the pair.
    No result changes."""
    import mlx.core as mx

    mx.set_cache_limit(512 * 1024**2)


@pytest.fixture(autouse=True)
def _free_buffer_cache():
    """Hand MLX's freed buffers back after each test, so they don't pile up beside the pair."""
    yield
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()
