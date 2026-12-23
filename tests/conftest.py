import os
from pathlib import Path

import pytest

if os.environ.get("BREAKAWAY_DEVICE") == "cpu":
    # CI runners may have no Metal device; the model-free tests run the same on CPU.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)


@pytest.fixture(autouse=True)
def nothing_saved_in_the_home_folder(monkeypatch, tmp_path):
    from breakaway import park, saved_tools

    monkeypatch.setattr(park, "FOLDER", tmp_path / "park")
    monkeypatch.setattr(saved_tools, "FILE", tmp_path / "tools.cache")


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


# The pair keeps the whole checkpoint in MLX memory, which can only go to swap; the served model
# keeps its n-gram tables in the file. A process holds one of the two, so each fits beside other apps.
_LOADED: set[str] = set()


def _one_model(kind: str) -> None:
    if other := _LOADED - {kind}:
        pytest.fail(
            f"{kind} and {other.pop()} in one process: run test_twin, test_host_gather, test_kernels,"
            " test_load and test_quality each alone, and the other tests in a sixth run"
        )
    _LOADED.add(kind)


@pytest.fixture(scope="session")
def pair(qwen4_path):
    """(reference, ours, tokenizer), sharing one copy of the weights."""
    from .reference import load_pair

    _one_model("pair")
    return load_pair(qwen4_path)


@pytest.fixture(scope="session")
def ours_alone(qwen4_path):
    """Our model alone, loaded as served with tables on the host. The reference is never in memory."""
    import json

    import mlx.core as mx

    from breakaway.engine import prefill
    from breakaway.load import load

    from .reference import DATA

    _one_model("served")
    ours = load(qwen4_path)
    warm = mx.array(json.loads((DATA / "eval_ids.json").read_text())[:2048])[None]
    prefill(ours, warm, ours.make_cache(2048), 512)
    mx.clear_cache()
    return ours


@pytest.fixture(scope="session")
def qwen4(ours_alone):
    return ours_alone


def kept_arrays(cache) -> list:
    """What snapshots keep, as far as later tokens read it: of the raw index keys, only the 3 before the position."""
    import mlx.core as mx

    out = []
    for obj, name in cache._kept:
        a = getattr(obj, name)
        if name == "index_keys":
            a = a[:, mx.arange(max(cache.position - 3, 0), cache.position) % a.shape[1]]
        out.append(a)
    return out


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


def _instances(base, qwen4_path, map_host: bool):
    """make(**options): another instance of our model with other options, on base's weights and
    stacked as served."""
    from mlx.utils import tree_flatten

    from breakaway.load import load, read_weights
    from breakaway.models import package_for

    package = package_for(qwen4_path)
    built = {}

    def make(**options):
        key = tuple(sorted(options.items()))
        if key not in built:
            weights = dict(tree_flatten(base.parameters()))
            if map_host:  # base serves its tables from the file, so its parameters hold none; nothing is read here
                weights |= {n: w for n, w in read_weights(qwen4_path).items() if package.is_host_tensor(n)}
            model = load(qwen4_path, weights=weights, options=package.Options(**options), map_host=map_host)
            share_stacks(model, base)
            if model.options.use_kernels and model.options.stack_projections:  # else it runs unstacked by design
                assert_same_stacks(model, base)
            built[key] = model
        return built[key]

    return make


@pytest.fixture(scope="session")
def qwen4_with(ours_alone, qwen4_path):
    """Another instance of the served model with other options. Usage: qwen4_with(compile_decode=False)."""
    return _instances(ours_alone, qwen4_path, map_host=True)


@pytest.fixture(scope="session")
def pair_with(pair, qwen4_path):
    """Another instance of the pair's model, tables in memory, with other options."""
    return _instances(pair[1], qwen4_path, map_host=False)


def pytest_collection_modifyitems(config, items):
    """With BREAKAWAY_QWEN4 a folder holding only the tokenizer and config (as in CI's run of test_server.py), the
    tests whose fixtures load the weights are skipped and the rest run."""
    path = os.environ.get("BREAKAWAY_QWEN4")
    if not path or any(Path(path).glob("model*.safetensors")):
        return
    skip = pytest.mark.skip(reason="BREAKAWAY_QWEN4 holds no weights")
    for item in items:
        if {"qwen4", "pair", "ours_alone", "mtp_path"} & set(item.fixturenames):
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
