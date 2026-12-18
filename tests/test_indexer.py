"""The indexer's prompt path on a small config, on any device."""

import mlx.core as mx
import pytest

from breakaway.models.qwen4 import model as qwen4_model
from breakaway.models.qwen4.cache import AttentionState
from breakaway.models.qwen4.config import Qwen4Config

from .test_ngram import _TINY_DEFAULTS

HEADS, DIM, PAST, S = 4, 64, 6144, 2048


def _indexer_call(use_kernels=False):
    c = Qwen4Config(**{**_TINY_DEFAULTS, "indexer_n_heads": HEADS, "indexer_head_dim": DIM})
    ix = qwen4_model.Indexer(c, use_kernels=use_kernels)
    mx.random.seed(0)
    st = AttentionState(
        index_keys=mx.zeros((1, PAST + S, DIM), dtype=mx.bfloat16),
        block_keys=mx.random.normal((1, PAST + S, DIM)).astype(mx.bfloat16),
    )
    qk = mx.random.normal((1, S, (HEADS + 1) * DIM)).astype(mx.bfloat16)
    mx.eval(st.index_keys, st.block_keys, qk)
    return lambda: ix(mx.zeros((1, S, c.hidden_size), dtype=mx.bfloat16), st, PAST, qk)


def test_a_long_prompt_scores_its_blocks_a_few_rows_at_a_time():
    """A 2,048-token piece 8,192 tokens in: all its scores at once are heads x rows x blocks in
    float32, 64 MB here and gigabytes in a long context. The rows are scored in parts."""
    call = _indexer_call()
    full = 4 * HEADS * S * (PAST + S) // 4
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    tok, valid = call()
    mx.eval(tok, valid)
    assert mx.get_peak_memory() - before < full / 2


def test_scoring_in_parts_picks_the_same_blocks(monkeypatch):
    call = _indexer_call()
    parts = call()
    monkeypatch.setattr(qwen4_model, "SCORE_ROWS", S)
    whole = call()
    assert all(mx.array_equal(a, b).item() for a, b in zip(parts, whole))


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="the block choice's kernel runs on the GPU")
@pytest.mark.parametrize("rows", [257, 2047])
def test_the_kernel_picks_the_same_blocks_in_parts(monkeypatch, rows):
    call = _indexer_call(use_kernels=True)
    monkeypatch.setattr(qwen4_model, "SCORE_ROWS", rows)
    parts = call()
    monkeypatch.setattr(qwen4_model, "SCORE_ROWS", S)
    whole = call()
    assert all(mx.array_equal(a, b).item() for a, b in zip(parts, whole))
