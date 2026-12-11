from mlx.utils import tree_flatten

from breakaway.load import load
from breakaway.models.qwen4 import ngram


def test_ngram_table_rows():
    rows = ngram.table_rows(10_000_000, 16, 0)
    assert rows[0] == 10_000_019 and len(rows) == 16
    assert all(ngram.is_prime(r) for r in rows)


def test_strict_load(qwen4_path):
    model = load(qwen4_path)
    params = dict(tree_flatten(model.parameters()))
    assert len(params) == 2271
