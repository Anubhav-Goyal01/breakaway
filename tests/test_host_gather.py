"""Host gather (Qwen4Options.host_gather): the n-gram rows the host computes in numpy are
the rows the graph computes (NGramEmbedding.rows), bit for bit, with end-of-sequence
blocking in the new tokens and in the history. CPU only; the model check is in
test_host_gather_logits_match (needs BREAKAWAY_QWEN4)."""

import types

import mlx.core as mx
import numpy as np
import pytest

from breakaway.models.qwen4 import ngram
from breakaway.models.qwen4.cache import PLEState
from breakaway.models.qwen4.model import NGramEmbedding

VOCAB, N, HEADS, EOS, BASE = 248320, 3, 8, 248044, 1_000_003  # Qwen4's vocab, sizes and eos; a smaller table base


def _tables(ple_index=0, seed=1234):
    n_tables = (N - 1) * HEADS
    rows = ngram.table_rows(BASE, n_tables, ple_index)
    s = ngram.layer_seed(seed, ple_index)
    e = types.SimpleNamespace(n=N, heads=HEADS, eos=EOS)
    e._mults = mx.array(ngram.multipliers(VOCAB, N, s), dtype=mx.int64)
    e._rows = mx.array(rows, dtype=mx.int64)
    e._np_mults = np.array(ngram.multipliers(VOCAB, N, s), dtype=np.int64)
    e._np_rows = np.array(rows, dtype=np.int64)
    return e


@pytest.mark.parametrize("S", [1, 2, 3, 4, 8, 333, 2048])
def test_host_rows_are_the_graph_rows(S):
    e = _tables()
    rng = np.random.default_rng(S)
    with mx.stream(mx.cpu):
        for trial in range(6):
            ids = rng.integers(0, VOCAB, size=(1, S))
            ids[rng.random((1, S)) < 0.05] = EOS
            past = rng.integers(0, VOCAB, size=(1, N - 1))
            if trial % 2:
                past[0, -1] = EOS
            st = PLEState(history=mx.array(past, dtype=mx.int32), conv=None)
            graph = np.array(NGramEmbedding.rows(e, mx.array(ids, dtype=mx.int32), st))
            host = NGramEmbedding.host_rows(e, ids.astype(np.int64), past.astype(np.int64))
            assert host.shape == graph.shape == (1, S, (N - 1) * HEADS)
            assert (host == graph).all()
            assert (host >= 0).all() and (host < e._np_rows).all()


def test_host_gathered_rows_give_the_same_logits(pair, qwen4_with, qwen4_path):
    """A model whose n-gram tables were handed to the host (detach_host_tables) gives
    the in-memory pair's logits bit for bit: a prompt in chunks (prompt path), then
    one-token calls (the compiled step) fed greedily."""
    import json
    from pathlib import Path

    _, ours, _ = pair
    host = qwen4_with(host_gather=True, stack_projections=True)
    freed = host.detach_host_tables(qwen4_path)
    assert freed > 10e9  # the tables MLX no longer wraps
    ids = json.loads((Path(__file__).parent / "data" / "eval_ids.json").read_text())[:700]
    a, b = ours.make_cache(4096), host.make_cache(4096)
    for s in range(0, 700, 256):
        x = mx.array(ids[s : s + 256])[None]
        la, lb = ours.forward(x, a), host.forward(x, b)
        assert mx.array_equal(la, lb).item(), s
    t = mx.argmax(la[:, -1:], axis=-1)
    for _ in range(12):
        la, lb = ours.forward(t, a), host.forward(t, b)
        assert mx.array_equal(la, lb).item()
        t = mx.argmax(la[:, -1:], axis=-1)
