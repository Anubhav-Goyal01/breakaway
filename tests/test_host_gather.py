"""Host gather (Qwen4Options.host_gather): the n-gram rows the host computes in numpy equal the
rows the graph computes (NGramEmbedding.rows), bit for bit, with end-of-sequence blocking in
the new tokens and the history. The tests that load the model need BREAKAWAY_QWEN4."""

import types

import mlx.core as mx
import numpy as np
import pytest

from breakaway.models.qwen4 import ngram
from breakaway.models.qwen4.cache import PLEState
from breakaway.models.qwen4.model import NGramEmbedding

from .reference import eval_ids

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


def test_host_gathered_rows_give_the_same_logits(pair, pair_with, qwen4_path):
    """A model whose n-gram tables were handed to the host gives the in-memory pair's logits bit
    for bit, on a chunked prompt and then on greedy one-token calls."""

    _, ours, _ = pair
    host = pair_with(host_gather=True, stack_projections=True)
    freed = host.detach_host_tables(qwen4_path)
    assert freed > 10e9  # the tables MLX no longer wraps
    ids = eval_ids()[:700]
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


def _host_model(pair_with, qwen4_path):
    host = pair_with(host_gather=True, stack_projections=True)
    if not getattr(host, "_host_layers", None):
        host.detach_host_tables(qwen4_path)
    return host


@pytest.mark.parametrize("sampled", [False, True])
def test_deferred_gathers_change_no_speculative_token(pair, pair_with, qwen4_path, sampled, mtp_path):
    """Speculative decoding on a host-gather model defers each round's gather. Tokens, rounds and
    acceptances match the in-memory pair, greedy and sampled, deferring on or off."""

    from breakaway import speculative as sp
    from breakaway.models.qwen4.mtp import load_mtp

    _, ours, _ = pair
    host = _host_model(pair_with, qwen4_path)
    ids = eval_ids()[:700]
    prompt = mx.array(ids)[None]

    def run(model):
        head = load_mtp(model, mtp_path, bits=4)
        stats = sp.Stats()
        c, hc = model.make_cache(4096), head.make_cache(4096)
        if sampled:
            g = sp.speculative_sample_stream(model, head, prompt, sp.Sampling(), c, hc, seed=3, stats=stats, n=160)
        else:
            g = sp.speculative_greedy_stream(model, head, prompt, c, hc, stats=stats, n=160)
        return list(g), stats.rounds, stats.accepted

    want = run(ours)
    assert want[1] * sp.DEPTH > want[2] > 0  # accepted and rejected guesses both happened
    assert run(host) == want
    object.__setattr__(host, "deferring", None)  # each round waits for its tokens while it is built, as before
    try:
        assert run(host) == want
    finally:
        del host.__dict__["deferring"]


@pytest.mark.parametrize("start", [0, 1, 300])
def test_pages_read_ahead_are_the_gathers_pages(pair_with, qwen4_path, monkeypatch, start):
    """The background read-ahead asks for the rows the prompt's own gathers will ask for, from the
    history at `start`, in order and in blocks."""
    from breakaway.engine import prefill
    from breakaway.tables import PageReader

    host = _host_model(pair_with, qwen4_path)
    ids = eval_ids()[:700]
    asked, gathered = [], []
    monkeypatch.setattr(PageReader, "read_ahead", lambda self, blocks, cancel: asked.extend(b.copy() for b in blocks()))
    host.read_pages_ahead(ids, start, 256)
    assert [r.shape[1] for r in asked] == [min(256, len(ids) - start - a) for a in range(0, len(ids) - start, 256)]
    cache = host.make_cache(1024)
    if start:
        prefill(host, mx.array(ids[:start])[None], cache)
    monkeypatch.setattr(PageReader, "read", lambda self, rows: gathered.append(rows.copy()))
    prefill(host, mx.array(ids[start:])[None], cache, 256)
    assert np.array_equal(np.concatenate(asked, axis=1), np.concatenate(gathered, axis=1))


@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("P", [700, 2100])
def test_split_step_is_the_one_step(pair, pair_with, qwen4_path, gather, P):
    """A one-token step run as layer 0 and then the rest gives the single compiled step's logits
    and cache bit for bit, step after step, below and above the indexer budget."""
    from breakaway.engine import prefill

    _, ours, _ = pair
    model = _host_model(pair_with, qwen4_path) if gather else ours
    prompt = mx.array(eval_ids()[:P])[None]
    a, b = model.make_cache(4096), model.make_cache(4096)
    t = mx.argmax(prefill(model, prompt, a)[:, -1:], axis=-1)
    prefill(model, prompt, b)
    for _ in range(20):
        la = model.forward(t, a)
        lb = model.finish_step(model.begin_step(t, b), t, b)
        assert mx.array_equal(la, lb).item() and a.position == b.position
        t = mx.argmax(la[:, -1:], axis=-1)
    for x, y in zip(a.arrays(), b.arrays(), strict=True):
        assert mx.array_equal(x, y).item()


@pytest.mark.parametrize("sampled", [False, True])
def test_deferred_gathers_change_no_plain_token(pair, pair_with, qwen4_path, sampled, monkeypatch):
    """Plain decoding on a host-gather model builds each step before reading the token it needs.
    Tokens match the in-memory pair, and a stream closed early leaves the cache as building after
    the read does."""

    from breakaway import speculative as sp

    _, ours, _ = pair
    host = _host_model(pair_with, qwen4_path)
    prompt = mx.array(eval_ids()[:700])[None]

    def run(model, n=None, take=None):
        cache = model.make_cache(4096)
        if sampled:
            g = sp.sample_stream(model, prompt, sp.Sampling(), cache, seed=3, n=n)
        else:
            g = sp.greedy_stream(model, prompt, cache, n=n)
        tokens = list(g) if take is None else [next(g) for _ in range(take)]
        g.close()
        return tokens, cache

    assert host.gathers_on_host and not ours.gathers_on_host
    want = run(ours, n=64)[0]
    assert run(host, n=64)[0] == want
    early, deferred = run(host, take=20)
    monkeypatch.setattr(type(host), "gathers_on_host", False)
    assert run(host, n=64)[0] == want
    late, undeferred = run(host, take=20)
    assert early == late == want[:20]
    assert deferred.position == undeferred.position
    for a, b in zip(deferred.arrays(), undeferred.arrays(), strict=True):
        assert mx.array_equal(a, b).item()
