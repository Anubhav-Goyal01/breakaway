import pytest
from mlx.utils import tree_flatten

from breakaway.load import load
from breakaway.models.qwen4 import check_layout


def test_strict_load(qwen4_path):
    model = load(qwen4_path, lazy=True)  # names and shapes only: a second 20 GB copy next to the pair swaps
    params = dict(tree_flatten(model.parameters()))
    assert len(params) == 2271


@pytest.mark.parametrize("name", [
    "model.language_model.layers.3.self_attn.q_norm.weight",
    "language_model.model.layers.3.self_attn.q_norm.weight",
    "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
])
def test_refuses_offset_norm_layouts(name):
    with pytest.raises(ValueError, match="unsupported checkpoint layout"):
        check_layout([name])


def test_accepts_mlx_text_layout():
    check_layout(["model.layers.3.self_attn.q_norm.weight", "lm_head.weight"])


def test_unknown_model_type_is_refused(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "not_a_model"}')
    with pytest.raises(ValueError, match="unsupported model_type 'not_a_model'"):
        load(tmp_path)


def test_model_type_picks_the_package(qwen4_path):
    from breakaway.models import package_for

    assert package_for(qwen4_path).__name__ == "breakaway.models.qwen4"





def test_mapped_host_tables_match_in_memory(pair, qwen4_path):
    """The default load maps host tables from the file (breakaway.tables); the test
    pair keeps them in memory, and nothing else differs between the two. So: every
    table, mapped, gives the same rows as in memory, through the model's own CPU
    gather (first, last and 4,096 spread rows), bit for bit. One shard at a time: a
    whole mapped second instance next to the 31 GB pair pushed the machine into swap."""
    import gc

    import mlx.core as mx

    from breakaway.models.qwen4 import is_host_tensor
    from breakaway.tables import drop_cached, map_tensor, safetensors_index, take_rows

    _, ours, _ = pair
    in_memory = dict(tree_flatten(ours.parameters()))
    index = safetensors_index(qwen4_path)
    names = [n for n in index if is_host_tensor(n)]
    assert len(names) == 48
    for name in names:
        mapped = map_tensor(index[name])
        n = mapped.shape[0]
        rows = mx.concatenate([mx.array([0, n - 1]), mx.random.randint(0, n, (4096,), key=mx.random.key(len(name)))])
        a = take_rows(mapped, rows, in_memory[name].dtype)
        b = mx.take(in_memory[name], rows, axis=0, stream=mx.cpu)
        assert mx.array_equal(a, b).item(), name
        del mapped, a, b
        drop_cached(index[name])  # the rows read in are file cache the kernel would keep over the pair
        gc.collect()
