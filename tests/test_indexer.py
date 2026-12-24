"""The indexer's prompt path on a small config, on any device."""

import mlx.core as mx
import pytest

from breakaway.models.qwen4 import model as qwen4_model
from breakaway.models.qwen4.cache import AttentionState
from breakaway.models.qwen4.config import Qwen4Config

from .test_ngram import _TINY_DEFAULTS

HEADS, DIM, PAST, S = 4, 64, 6144, 2048
BLOCKS = (PAST + S) // 4


def _indexer_call(use_kernels=False, bits=4):
    c = Qwen4Config(**{**_TINY_DEFAULTS, "indexer_n_heads": HEADS, "indexer_head_dim": DIM, "bits": bits})
    ix = qwen4_model.Indexer(c, use_kernels=use_kernels)
    mx.random.seed(0)
    st = AttentionState(
        index_keys=mx.zeros((1, PAST + S, DIM), dtype=mx.bfloat16),
        block_keys=mx.random.normal((1, PAST + S, DIM)).astype(mx.bfloat16),
    )
    qk = mx.random.normal((1, S, (HEADS + 1) * DIM)).astype(mx.bfloat16)
    mx.eval(st.index_keys, st.block_keys, qk)
    return lambda: ix(mx.zeros((1, S, c.hidden_size), dtype=mx.bfloat16), st, PAST, qk)


ON_GPU = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="the block choice's kernel runs on the GPU")


@pytest.mark.parametrize("use_kernels", [False, pytest.param(True, marks=ON_GPU)])
def test_a_long_prompt_scores_its_blocks_a_few_rows_at_a_time(monkeypatch, use_kernels):
    """A 2,048-token piece 8,192 tokens in: all its scores at once are heads x rows x blocks in
    float32, 64 MB here and gigabytes in a long context. Without whole-chunk-scores the rows are scored in parts."""
    monkeypatch.setattr(qwen4_model, "on", lambda name: False)
    call = _indexer_call(use_kernels)
    full = 4 * HEADS * S * (PAST + S) // 4
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    tok, valid = call()
    mx.eval(tok, valid)
    assert mx.get_peak_memory() - before < full / 2


@pytest.mark.parametrize(
    "use_kernels, rows", [(False, None), pytest.param(True, 257, marks=ON_GPU), pytest.param(True, 2047, marks=ON_GPU)]
)
def test_scoring_in_parts_picks_the_same_blocks(monkeypatch, use_kernels, rows):
    monkeypatch.setattr(qwen4_model, "on", lambda name: False)
    call = _indexer_call(use_kernels)
    monkeypatch.setattr(qwen4_model, "SCORE_ROWS", rows or qwen4_model.SCORE_ROWS)
    parts = call()
    monkeypatch.setattr(qwen4_model, "SCORE_ROWS", S)
    whole = call()
    assert all(mx.array_equal(a, b).item() for a, b in zip(parts, whole))


@pytest.mark.parametrize("use_kernels", [False, pytest.param(True, marks=ON_GPU)])
@pytest.mark.parametrize(
    "bits, memory_gb, cap, parts",
    [
        (4, 48, 4 * HEADS * S * BLOCKS, [S]),
        (4, 48, 4 * HEADS * S * BLOCKS - 1, [256] * 8),
        (4, 36, 4 * HEADS * S * BLOCKS, [256] * 8),
        (3, 48, 4 * HEADS * S * BLOCKS, [256] * 8),
        (2, 48, 4 * HEADS * S * BLOCKS, [256] * 8),
    ],
)
def test_whole_chunk_scores_keep_to_the_memory_cap(monkeypatch, use_kernels, bits, memory_gb, cap, parts):
    """The whole chunk if its scores fit the cap and the model is the 4-bit one, 256 rows at a time if not; one part
    is left lazy, same picks."""
    call = _indexer_call(use_kernels, bits)
    with monkeypatch.context() as m:
        m.setattr(qwen4_model, "on", lambda name: False)
        want = call()
    scored, waits = [], []
    info, scores, evaluate = mx.device_info(), qwen4_model.Indexer._block_scores, mx.eval

    def counted(self, q, block_keys):
        scored.append(q.shape[2])
        return scores(self, q, block_keys)

    with monkeypatch.context() as m:
        m.setattr(qwen4_model, "on", lambda name: name == "whole-chunk-scores")
        m.setattr(qwen4_model, "SCORE_BYTES", cap)
        m.setattr(mx, "device_info", lambda *a: {**info, "memory_size": memory_gb << 30})
        m.setattr(qwen4_model.Indexer, "_block_scores", counted)
        m.setattr(mx, "eval", lambda *a: (waits.append(1), evaluate(*a)))
        got = call()
    assert scored == parts
    assert len(waits) == (len(parts) if len(parts) > 1 else 0)
    assert all(mx.array_equal(a, b).item() for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize(
    "tokens, call, rows",
    [(4096, 2048, 2048), (65536, 2048, 2048), (65536, 1000, 1000), (65540, 2048, 256), (65540, 1000, 256)],
)
def test_whole_chunk_scores_stop_at_64k_tokens(monkeypatch, tokens, call, rows):
    monkeypatch.setattr(qwen4_model, "on", lambda name: name == "whole-chunk-scores")
    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 48 << 30})
    assert qwen4_model._score_rows(4, call, tokens // 4) == rows
