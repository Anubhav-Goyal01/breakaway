import pytest
from mlx.utils import tree_flatten

from breakaway.load import load
from breakaway.models.qwen4 import check_layout


def test_strict_load(qwen4_path):
    model = load(qwen4_path)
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
