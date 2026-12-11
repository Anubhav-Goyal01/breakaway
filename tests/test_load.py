import pytest
from mlx.utils import tree_flatten

from breakaway.load import check_layout, load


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
