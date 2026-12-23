"""Speculative decoding's sampling math, on small vocabularies: no checkpoint needed."""

import weakref
from functools import partial

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map, tree_map_with_path

import breakaway.speculative as sp
from breakaway.copy_drafts import COPIED, CopyDrafts
from breakaway.models.qwen4 import Options, build
from breakaway.models.qwen4.config import Qwen4Config
from breakaway.models.qwen4.model import Qwen4
from breakaway.models.qwen4.mtp import DRAFT_VOCAB, Qwen4MTP, load_mtp
from breakaway.nn import QLinear
from breakaway.prefix_cache import PrefixCache, cache_bytes
from breakaway.runtime import Runtime, scoring_shortlist, shortlisting
from breakaway.speculative import (
    Sampling,
    _top_p,
    accept_block,
    accept_or_resample,
    accept_or_resample_candidates,
    candidates,
    draw_candidate,
    probabilities,
)
from breakaway.switches import on

from .conftest import kept_arrays
from .test_ngram import _TINY_DEFAULTS, VOCAB_SIZE


def test_accepted_or_resampled_token_is_distributed_as_p():
    """Whatever the draft distribution q, the emitted token (d if accepted, else
    the replacement) follows the main model's distribution p."""
    V, N = 6, 200_000
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(V)).astype(np.float32)
    q = rng.dirichlet(np.ones(V) * 0.3).astype(np.float32)
    P, Q = mx.broadcast_to(mx.array(p), (N, V)), mx.broadcast_to(mx.array(q), (N, V))
    d = mx.random.categorical(mx.log(Q), key=mx.random.key(1))
    accepted, replacement = accept_or_resample(P, Q, d, mx.random.key(2))
    emitted = np.array(mx.where(accepted, d, replacement))
    freq = np.bincount(emitted, minlength=V) / N
    assert np.abs(freq - p).max() < 4 * np.sqrt(p.max() / N) + 1e-3, (freq, p)
    # acceptance is sum(min(p, q)), as the method promises
    assert abs(float(np.array(accepted).mean()) - np.minimum(p, q).sum()) < 0.01


def test_equal_distributions_always_accept():
    p = mx.array([[0.1, 0.6, 0.3]] * 1000)
    d = mx.random.categorical(mx.log(p), key=mx.random.key(3))
    accepted, _ = accept_or_resample(p, p, d, mx.random.key(4))
    assert np.array(accepted).all()


@pytest.mark.parametrize("top_k,top_p,expect", [(0, 1.0, 5), (3, 1.0, 3), (0, 0.5, 2), (3, 0.5, 2)])
def test_probabilities_keep_top_k_then_top_p(top_k, top_p, expect):
    logits = mx.log(mx.array([[0.05, 0.4, 0.1, 0.3, 0.15]]))
    p = probabilities(logits, Sampling(temperature=1.0, top_k=top_k, top_p=top_p))
    assert int((np.array(p) > 0).sum()) == expect
    assert abs(float(p.sum()) - 1) < 1e-6


@pytest.mark.parametrize("V", [4096, 248320])
def test_candidates_equal_a_full_sort_bit_for_bit(V):
    """Candidates found block by block equal the top of the whole vocabulary sorted by value
    then id, bit for bit, ties included (bf16 logits tie often): the same key draws the same token."""

    def full_sort(logits, s):
        x = logits.astype(mx.float32) / s.temperature
        x = mx.where(x < mx.sort(x, axis=-1)[..., -s.top_k][..., None], -mx.inf, x)
        p = mx.softmax(x, axis=-1)
        order = mx.argsort(-p, axis=-1)
        sp = mx.take_along_axis(p, order, axis=-1)
        keep = mx.put_along_axis(
            mx.zeros(p.shape, dtype=mx.bool_), order, mx.cumsum(sp, axis=-1) - sp < s.top_p, axis=-1
        )
        p = mx.where(keep, p, 0)
        return p / p.sum(axis=-1, keepdims=True)

    mx.random.seed(0)
    ties = 0
    for top_p in (1.0, 0.95, 0.5):
        s = Sampling(temperature=1.0, top_k=20, top_p=top_p)
        x = (mx.random.normal((4, 2, V)) * 4).astype(mx.bfloat16)  # coarse values: ties at the 20th
        x32 = np.array(x.astype(mx.float32)).reshape(-1, V)
        ref = np.stack([np.lexsort((np.arange(V), -row))[:40] for row in x32]).reshape(4, 2, 40)
        kth = mx.sort(x.astype(mx.float32), axis=-1)[..., -20:-19]
        ties += int(((x.astype(mx.float32) >= kth).sum(axis=-1) > 20).sum().item())
        idx, p = candidates(x, s)
        ref_cand = mx.take_along_axis(x.astype(mx.float32), mx.array(ref), axis=-1)
        ref_p = _top_p(mx.softmax(mx.where(ref_cand < kth, -mx.inf, ref_cand), axis=-1), top_p)
        support = np.array(ref_cand >= kth)  # below the k-th value the pool's ids may differ; their p is 0
        assert np.array_equal(np.array(idx)[support], ref[support])
        assert np.array_equal(np.array(p), np.array(ref_p))
        assert mx.allclose(probabilities(x, s), full_sort(x, s), atol=1e-6)
        for key in range(8):
            k = mx.random.key(key)
            assert np.array_equal(
                np.array(draw_candidate(idx, p, k)), np.array(draw_candidate(mx.array(ref), ref_p, k))
            )
    assert ties > 0  # the case this test is for happened


def test_accept_or_resample_on_candidates_is_distributed_as_p():
    """The candidate form, with p and q on different, partly overlapping token sets in no order.
    Emitted tokens still follow p, and acceptance is sum(min(p, q))."""
    V, N = 12, 200_000
    rng = np.random.default_rng(1)
    p_ids, q_ids = np.array([7, 2, 9, 4, 11, 0]), np.array([4, 3, 7, 10, 2, 5, 8])  # overlap: 7, 2, 4
    p = rng.dirichlet(np.ones(len(p_ids))).astype(np.float32)
    q = rng.dirichlet(np.ones(len(q_ids)) * 0.5).astype(np.float32)
    bc = lambda a: mx.broadcast_to(mx.array(a), (N, len(a)))
    P_ids, P, Q_ids, Q = bc(p_ids), bc(p), bc(q_ids), bc(q)
    d = mx.take_along_axis(Q_ids, mx.random.categorical(mx.log(Q), key=mx.random.key(1))[:, None], axis=-1)[:, 0]
    accepted, replacement = accept_or_resample_candidates(P_ids, P, Q_ids, Q, d, mx.random.key(2))
    emitted = np.array(mx.where(accepted, d, replacement))
    dense_p = np.zeros(V, np.float32)
    dense_p[p_ids] = p
    dense_q = np.zeros(V, np.float32)
    dense_q[q_ids] = q
    freq = np.bincount(emitted, minlength=V) / N
    assert np.abs(freq - dense_p).max() < 4 * np.sqrt(dense_p.max() / N) + 1e-3, (freq, dense_p)
    assert abs(float(np.array(accepted).mean()) - np.minimum(dense_p, dense_q).sum()) < 0.01


@pytest.mark.parametrize("dense", [False, True])
def test_a_block_of_two_guesses_is_distributed_as_p(dense):
    """The first two tokens follow p together, whether kept, corrected or drawn in the next round, and the second
    guess is kept more often than one by one."""
    V, N = 2, 400_000
    # The first token's probabilities, then the second's by the first.
    p0, q0 = np.float32([1 / 3, 2 / 3]), np.float32([2 / 3, 1 / 3])
    p1, q1 = np.float32([[1 / 3, 2 / 3], [1 / 2, 1 / 2]]), np.float32([[2 / 3, 1 / 3], [1 / 4, 3 / 4]])
    every = lambda a: mx.broadcast_to(mx.array(a), (N, V))
    d0 = mx.random.categorical(mx.log(every(q0)), key=mx.random.key(1))
    d1 = mx.random.categorical(mx.log(mx.array(q1)[d0]), key=mx.random.key(2))
    p = mx.stack([every(p0), mx.array(p1)[d0], mx.array(p1)[d1]], axis=1)
    q = mx.stack([every(q0), mx.array(q1)[d0]], axis=1)
    d, ids = mx.stack([d0, d1], axis=1), mx.arange(V)
    if dense:
        accepted, nexts = accept_block(mx.broadcast_to(ids, p.shape), p, None, q, d, mx.random.key(4))
    else:  # p's ids in the opposite order to q's
        back = mx.broadcast_to(ids[::-1], p.shape)
        accepted, nexts = accept_block(back, p[..., ::-1], mx.broadcast_to(ids, q.shape), q, d, mx.random.key(4))
    kept = accepted.astype(mx.int32).sum(axis=1)
    first = mx.where(kept > 0, d0, nexts[:, 0])
    later = mx.random.categorical(mx.log(mx.array(p1)[first]), key=mx.random.key(5))
    second = mx.where(kept == 2, d1, mx.where(kept == 1, nexts[:, 1], later))
    seen = np.bincount(np.array(first * V + second), minlength=V * V) / N
    want = (p0[:, None] * p1).reshape(-1)
    assert np.all(np.abs(seen - want) < 4.5 * np.sqrt(want * (1 - want) / N) + 1e-5), (seen, want)
    kept = np.array(kept)
    assert abs((kept > 0).mean() - 2 / 3) < 0.005
    assert abs((kept == 2).mean() - 7 / 12) < 0.005  # one by one: 17 / 36


def test_speculative_sample_without_top_k_uses_the_dense_step(monkeypatch):
    """top_k=0: candidates are the whole vocabulary, so the round must not match ids
    pairwise (vocab x vocab). A stub model and head with a small vocabulary."""

    def refuse(*args, **kwargs):
        raise AssertionError("pairwise candidate step used without top_k")

    monkeypatch.setattr(sp, "accept_or_resample_candidates", refuse)
    monkeypatch.setattr(
        sp,
        "accept_block",
        lambda p_idx, p, q_idx, *a: refuse() if q_idx is not None else accept_block(p_idx, p, None, *a),
    )

    m, h = _Counting(), _Counting()
    tokens, stats = sp.speculative_sample(
        m, h, mx.array([[1, 2, 3]]), 6, Sampling(1.0, 0, 1.0), m.make_cache(), h.make_cache()
    )
    assert len(tokens) == 6


class _CountingCache:
    max_len = 64
    capacity = property(lambda self: self.max_len)

    def __init__(self):
        self.position, self.pending, self.restores = 0, None, []

    def arrays(self):
        return []

    def set_arrays(self, arrays):
        pass


class _Counting:
    """Each row picks its token + 1, so the head always guesses what the model picks."""

    def make_cache(self, max_len=None):
        return _CountingCache()

    def forward(self, ids, cache, keep_steps=False, with_hidden=False, inputs=(), last_logits=False):
        if keep_steps:
            cache.pending = cache.position
        cache.position += ids.shape[1]
        logits = 10 * (((ids + 1) % 11)[..., None] == mx.arange(11)).astype(mx.float32)
        if last_logits:
            logits = logits[:, -1:]
        return (logits, mx.zeros((1, ids.shape[1], 4))) if with_hidden else logits

    def keep(self, cache, n):
        cache.position, cache.pending = cache.pending + n, None


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("n, close", [(n, False) for n in range(1, 9)] + [(n, True) for n in range(1, 9)])
def test_the_head_has_a_row_for_every_kept_token_but_the_last(depth, n, close):
    """Stopped after n tokens or closed after them, the head's cache is one row behind the model's: the last row
    waits as the pending one, paired with the next token."""
    m, h = _Counting(), _Counting()
    cache, head_cache = m.make_cache(), h.make_cache()
    stream = sp.speculative_greedy_stream(
        m, h, mx.array([[1, 2, 3]]), cache, head_cache, n=None if close else n, depth=depth
    )
    tokens = [next(stream) for _ in range(n)] if close else list(stream)
    stream.close()
    assert tokens == [(4 + i) % 11 for i in range(n)]
    assert cache.position == 3 + n - 1
    assert head_cache.position == cache.position - 1


def _tiny():
    c = Qwen4Config(**{**_TINY_DEFAULTS, "layer_types": ("full_attention",) * 2, "ple_layer_ids": ()})
    m = build(c, Options(use_kernels=False))
    return m, Qwen4MTP(m)


def test_the_first_round_runs_without_copying_the_cache():
    """A rollback mark holds the cache's arrays, and MLX copies an array it writes while another reference holds
    it. The first round must not run while one is held."""
    m, h = _tiny()
    cache, head_cache = m.make_cache(65536), h.make_cache(65536)
    m.grow(cache, 65536)
    prompt = mx.random.randint(0, m.vocab_size, (1, 256))
    _, pending = sp.feed(m, h, prompt[:, :-1], cache, head_cache)
    mx.eval(pending, cache.arrays(), head_cache.arrays())
    size = sum(a.nbytes for a in cache.arrays())
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    stream = sp.speculative_greedy_stream(m, h, prompt[:, -1:], cache, head_cache, n=8, pending=pending)
    assert len(list(stream)) == 8
    assert mx.get_peak_memory() - before < size / 2


class _Table(_Counting):
    """A model whose scores depend only on the last token; as a head it can score a shortlist."""

    def __init__(self, logits, draft_ids=None):
        self.logits, self.widths = mx.array(logits), set()
        if draft_ids:
            self.draft_ids = mx.array(draft_ids, dtype=mx.uint32)
            self.shortlisted = bytes(i in draft_ids for i in range(len(logits)))

    def forward(self, ids, cache, keep_steps=False, with_hidden=False, inputs=(), last_logits=False):
        _, hidden = super().forward(ids, cache, keep_steps, True)
        logits = self.logits[ids]
        if scoring_shortlist():
            logits = logits[..., self.draft_ids]
        if with_hidden:  # a guess, not a row fed to the cache
            self.widths.add(logits.shape[-1])
        return (logits, hidden) if with_hidden else logits


def test_greedy_output_holds_while_the_shortlist_turns_on_and_off(monkeypatch):
    """Every token follows from the one before, and most stretches leave the shortlist for a while."""
    monkeypatch.setattr(sp, "MISS_WINDOW", 2)
    monkeypatch.setattr(sp, "MISS_LIMIT", 0.5)
    successor = 10.0 * np.roll(np.eye(12, dtype=np.float32), 1, axis=1)
    m, h = _Table(successor), _Table(successor, [2, 3, 4, 5, 6, 11])
    tokens, stats = sp.speculative_greedy(m, h, mx.array([[0, 1]]), 48, m.make_cache(), h.make_cache())
    assert tokens == [(2 + i) % 12 for i in range(48)]
    assert h.widths == {6, 12}
    assert 0 < stats.accepted < 2 * stats.rounds


@pytest.mark.parametrize("sampling", [None, Sampling(1.0, 4, 0.95)])
def test_every_right_guess_from_the_shortlist_is_accepted(sampling):
    """The text is all even tokens, which are the shortlist: a guess left as a shortlist index would be wrong."""
    successor = 10.0 * np.roll(np.eye(12, dtype=np.float32), 2, axis=1)
    m, h = _Table(successor), _Table(successor, [0, 2, 4, 6, 8, 10])
    run = partial(sp.speculative_sample, sampling=sampling) if sampling else sp.speculative_greedy
    tokens, stats = run(m, h, mx.array([[0, 2]]), 31, cache=m.make_cache(), head_cache=h.make_cache())
    assert tokens == [(4 + 2 * i) % 12 for i in range(31)]
    assert h.widths == {6} and stats.accepted == 2 * stats.rounds


@pytest.mark.parametrize("top_k", [6, 0])
def test_sampling_follows_the_model_when_its_tokens_are_outside_the_shortlist(monkeypatch, top_k):
    """The model puts about half its probability on tokens the head cannot guess."""
    monkeypatch.setattr(sp, "MISS_LIMIT", 2.0)
    rng = np.random.default_rng(0)
    target, guess = rng.normal(size=(2, 9, 9)).astype(np.float32)
    draft_ids, s, n = [1, 3, 4, 8], Sampling(1.0, top_k, 0.95), 12_000
    m, h = _Table(target), _Table(guess, draft_ids)
    monkeypatch.setattr(_CountingCache, "max_len", n + 8)
    tokens, stats = sp.speculative_sample(m, h, mx.array([[0, 1]]), n, s, m.make_cache(), h.make_cache())
    assert h.widths == ({4} if top_k else {9})
    p = np.array(probabilities(m.logits, s))
    seen = np.zeros((9, 9))
    np.add.at(seen, ([1, *tokens[:-1]], tokens), 1)
    assert 0.2 < seen[:, draft_ids].sum() / n < 0.8 and stats.accepted > 0
    rows = seen.sum(axis=1, keepdims=True)
    assert np.all(np.abs(seen / rows - p) < 4.5 * np.sqrt(p * (1 - p) / rows) + 1e-6)


def test_text_outside_the_shortlist_turns_it_off_early():
    head = _Table(np.zeros((4, 4), np.float32), [0, 1])
    inside, outside = sp._Shortlist(head), sp._Shortlist(head)
    inside.saw([0] * 100 + [2] + [1] * 20)
    outside.saw([0] * 10 + [2])
    assert inside.on and not outside.on
    outside.saw([0] * 200)
    assert outside.on


def test_a_shortlisted_head_gives_the_same_scores_for_the_tokens_it_keeps():
    """Full and shortlisted calls alternate on one compiled head."""
    m, h = _tiny()

    def filled(a):
        if a.dtype == mx.uint32:
            return mx.random.randint(0, 2**32 - 1, a.shape, dtype=a.dtype)
        return mx.random.normal(a.shape).astype(a.dtype) / 16

    for part in (m.lm_head, h):
        part.update(tree_map(filled, part.parameters()))
    kept = np.zeros(m.vocab_size, np.uint8)
    kept[[5, 6, 900, 70_001, m.vocab_size - 1]] = 1
    h.set_shortlist(kept)
    hidden = mx.random.normal((1, 1, 4 * 64)).astype(mx.bfloat16)

    def scores(on):
        with shortlisting(on):
            return h.forward(mx.array([[7]]), h.make_cache(64), inputs=(hidden,), with_hidden=True)[0]

    full = scores(False)
    assert len(set(full[0, 0, h.draft_ids].tolist())) > 1
    assert mx.isfinite(full).all()
    assert mx.array_equal(scores(True), full[..., h.draft_ids])
    assert mx.array_equal(scores(False), full)


def test_the_shipped_shortlist_has_every_special_and_single_byte_token():
    kept = np.unpackbits(np.load(DRAFT_VOCAB))
    assert (kept.size, kept.sum()) == (VOCAB_SIZE, 65536)
    assert kept[:256].all() and kept[248044:248077].all()


def test_building_each_prompt_chunk_while_the_last_one_runs_changes_nothing(monkeypatch):
    m = _random_tiny()
    h = Qwen4MTP(m)
    mx.random.seed(2)
    h.update(tree_map(_random_like, h.parameters()))
    prompt = mx.array([[5 + i * 7 % 50 for i in range(900)]])

    def run(*switches):
        monkeypatch.setattr("breakaway.switches._ON", set(switches))
        cache, head_cache = m.make_cache(1024), h.make_cache(1024)
        m.grow(cache, 1024)
        h.grow(head_cache, 1024)
        out = sp.feed(m, h, prompt, cache, head_cache, chunk=300)  # more rows than the indexer scores at once
        return [*out, *cache.arrays(), *head_cache.arrays()]

    want = run()
    for part in (Qwen4, Qwen4MTP):
        monkeypatch.setattr(part, "builds_ahead", True)
    assert all(mx.array_equal(a, b) for a, b in zip(want, run("prefill-ahead"), strict=True))


@pytest.mark.parametrize("bits,scored", [(4, 65536), (None, None)])
def test_only_a_head_with_its_own_lm_head_bits_loads_the_shipped_shortlist(monkeypatch, bits, scored):
    m, h = _tiny()
    monkeypatch.setattr("breakaway.models.qwen4.mtp.read_mtp_tensors", lambda path: dict(tree_flatten(h.parameters())))
    ids = load_mtp(m, "", draft_lm_head_bits=bits).draft_ids
    assert (ids if ids is None else ids.size) == scored


def test_a_draft_lm_head_of_only_the_shortlist_has_the_full_copys_rows(monkeypatch):
    m, h = _tiny()
    monkeypatch.setattr("breakaway.models.qwen4.mtp.read_mtp_tensors", lambda path: dict(tree_flatten(h.parameters())))
    m.lm_head = QLinear(m.config.hidden_size, m.vocab_size, 64, 6)
    m.lm_head.update(tree_map(_random_like, m.lm_head.parameters()))
    mx.eval(m.lm_head.parameters())
    full, short = load_mtp(m, ""), load_mtp(m, "", short_only=True)
    assert full.full_lm_head.bits == short._short_lm_head.bits == 4 and short.full_lm_head is m.lm_head
    for name in ("weight", "scales", "biases"):
        assert mx.array_equal(short._short_lm_head[name], full._short_lm_head[name]).item()
    assert mx.array_equal(short.draft_ids, full.draft_ids).item() and short.shortlisted == full.shortlisted


def _random_tiny(**options):
    """The tiny model with random weights (built ones are zeros, so every key would be too), growing 32 rows at a time."""
    from mlx.utils import tree_map

    from breakaway.models.qwen4 import Options, build
    from breakaway.models.qwen4.config import Qwen4Config

    from .test_ngram import _TINY_DEFAULTS

    model = build(Qwen4Config(**_TINY_DEFAULTS), Options(use_kernels=False, **options))
    mx.random.seed(1)
    model.update(tree_map(_random_like, model.parameters()))
    model.grow_by = 32
    return model


def _random_like(a):
    if a.dtype == mx.uint32:
        return mx.random.randint(0, 2**31, a.shape).astype(a.dtype)
    return (mx.random.normal(a.shape) * 0.05).astype(a.dtype)


def _attention_states(cache):
    from breakaway.models.qwen4.cache import AttentionState

    return [s.mixer for s in cache.states if isinstance(s.mixer, AttentionState)]


def _feed(model, cache, ids, start, after=lambda: None):
    """ids[start:] in short calls of varied lengths, many checking one token more and keeping the rest; logits of each."""
    p, out = start, []
    steps = [(3, True), (1, True), (2, False), (7, True), (4, False), (1, False), (2, True)]
    while p < len(ids):
        n, rewind = steps[p % len(steps)]
        n = min(n, len(ids) - p)
        logits = model.forward(mx.array([ids[p : p + n] + [99] * rewind]), cache, keep_steps=rewind)
        if rewind:
            model.keep(cache, n)
        out.append(logits[:, :n])
        after()
        p += n
    return out


def _keep_every_index_key(cache):
    """Room for every position's raw index key, which a ring as long as the cache holds at its own row."""
    if on("indexer-ring"):
        for st in _attention_states(cache):
            B, _, D = st.index_keys.shape
            st.index_keys = mx.zeros((B, cache.max_len, D), dtype=st.index_keys.dtype)


@pytest.mark.skipif(not on("indexer-ring"), reason="every position's raw index key is kept")
def test_the_last_raw_index_keys_make_the_same_blocks_as_all_of_them():
    """Short calls with rewinds, a snapshot inside a block restored after another continuation went round the ring, and a
    prompt piece longer than the ring: logits and block keys are the same bit for bit."""
    model = _random_tiny()
    ids = [5 + i * 7 % 90 for i in range(150)]
    runs = []
    for every in (False, True):
        cache = model.make_cache(256)
        if every:
            _keep_every_index_key(cache)
        out = [model.forward(mx.array([ids[:7]]), cache), *_feed(model, cache, ids[:70], 7)]
        snapshot = model.snapshot(cache)
        _feed(model, cache, ids[:70] + [9] * 40, 70)
        model.restore(cache, snapshot)
        out += [model.forward(mx.array([ids[70:113]]), cache), *_feed(model, cache, ids, 113)]
        (st,) = _attention_states(cache)
        assert st.index_keys.shape[1] == (256 if every else 32)
        runs.append([*out, st.block_keys[:, :37]])
    for got, want in zip(*runs, strict=True):
        assert mx.array_equal(got, want).item()


def test_block_keys_hold_one_row_per_block_however_the_prompt_is_fed():
    """A quarter of the rows, row b holding block b's key once the block is complete: the pooled, normed and rotated
    mean of its 4 index keys. Fed as one prefill, or as a prefill piece and then short calls (compiled past the
    budget) of varied lengths whose last token is often rewound, with growth past grow_by."""
    from breakaway.models.qwen4.model import Indexer

    model = _random_tiny()
    ids = [5 + i % 50 for i in range(150)]
    whole, parts = model.make_cache(256), model.make_cache(256)
    for cache in (whole, parts):
        _keep_every_index_key(cache)
    model.forward(mx.array([ids]), whole)
    model.forward(mx.array([ids[:7]]), parts)
    _feed(model, parts, ids, 7)
    (ix,) = [m for _, m in model.named_modules() if isinstance(m, Indexer)]
    for cache in (whole, parts):
        assert cache.position == 150
        (st,) = _attention_states(cache)
        assert st.block_keys.shape[1] == -(-cache.capacity // 4)
        pooled = st.index_keys[:, :148].reshape(1, 37, 4, -1).astype(mx.float32).mean(axis=2)
        want = mx.concatenate(
            [ix.rope(ix.k_layernorm(pooled[:, b : b + 1].astype(mx.bfloat16)), offset=4 * b) for b in range(37)], axis=1
        )
        assert mx.allclose(st.block_keys[:, :37].astype(mx.float32), want.astype(mx.float32), atol=2e-2, rtol=2e-2)


def test_no_call_reads_the_row_of_a_block_still_open():
    """Those rows hold a partial key or none. Set to NaN after every call, every logit stays bit for bit the same."""
    model = _random_tiny()
    ids = [5 + i % 50 for i in range(150)]
    plain, poisoned = model.make_cache(256), model.make_cache(256)
    for cache in (plain, poisoned):
        model.forward(mx.array([ids[:7]]), cache)

    def poison():
        for st in _attention_states(poisoned):
            open_rows = mx.arange(st.block_keys.shape[1])[None, :, None] >= poisoned.position // 4
            st.block_keys = mx.where(open_rows, mx.nan, st.block_keys).astype(st.block_keys.dtype)

    poison()
    for x, y in zip(_feed(model, plain, ids, 7), _feed(model, poisoned, ids, 7, poison), strict=True):
        assert mx.array_equal(x, y).item()


def test_a_restore_after_another_continuation_matches_a_straight_feed():
    """Other tokens after a snapshot write the open block's row and the next; after the restore, the real tokens give
    the logits and complete block keys of a cache that never saw the others."""
    model = _random_tiny()
    ids = [5 + i % 50 for i in range(160)]
    straight, back = model.make_cache(256), model.make_cache(256)
    for cache in (straight, back):
        model.forward(mx.array([ids[:7]]), cache)
        _feed(model, cache, ids[:141], 7)
    snapshot = model.snapshot(back)
    for other in ([70, 71, 72], [73, 74, 75, 76], [77, 78, 79], [80, 81]):
        model.forward(mx.array([other]), back)
    model.restore(back, snapshot)
    for x, y in zip(_feed(model, straight, ids, 141), _feed(model, back, ids, 141), strict=True):
        assert mx.array_equal(x, y).item()
    for a, b in zip(_attention_states(straight), _attention_states(back), strict=True):
        assert mx.array_equal(a.block_keys[:, :40], b.block_keys[:, :40]).item()
        assert mx.array_equal(a.keys[:, :, :160], b.keys[:, :, :160]).item()


def _rounded(x):
    """Rows as an 8-bit cache gives them back."""
    return mx.dequantize(*mx.quantize(x, group_size=64, bits=8), 64, 8)


def test_a_kept_8_bit_row_unpacks_to_mlx_dequantize_of_its_values():
    from breakaway.models.qwen4.config import Qwen4Config
    from breakaway.models.qwen4.model import Attention

    from .test_ngram import _TINY_DEFAULTS

    att = Attention(Qwen4Config(**_TINY_DEFAULTS), use_kernels=False, kv_bits=8)
    x = (mx.random.normal((1, 1, 5, 64)) * 3).astype(mx.bfloat16)
    rows = att._pack(x)
    assert rows.dtype == mx.uint32 and rows.shape == (1, 1, 5, 64 * 8 // 32 + 64 // 64)
    assert mx.array_equal(att._unpack(rows), _rounded(x)).item()
    with pytest.raises(ValueError, match="kv_bits 4"):
        Attention(Qwen4Config(**_TINY_DEFAULTS), use_kernels=False, kv_bits=4)


def test_a_prompt_call_attends_over_the_rows_an_8_bit_cache_keeps(monkeypatch):
    """Two prompt calls: the second gives MLX's attention all 16 rows, each the rounded row of a bfloat16 cache."""
    read, attend = [], mx.fast.scaled_dot_product_attention

    def record(q, k, v, **kwargs):
        read.append((k, v))
        return attend(q, k, v, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", record)
    for bits in (0, 8):
        model = _random_tiny(kv_bits=bits)
        cache = model.make_cache(64)
        for ids in (range(5, 12), range(12, 21)):
            model.forward(mx.array([list(ids)]), cache)
        if not bits:
            (full,) = _attention_states(cache)
    assert len(read) == 4
    for got, rows in zip(read[-1], (full.keys, full.values), strict=True):
        assert mx.array_equal(got, _rounded(rows[:, :, :16])).item()


def test_an_8_bit_cache_keeps_packed_rows_and_about_the_same_logits():
    """Prompt path, then compiled short calls with rewinds, at 8 bits against bfloat16 with the same weights. The
    model's own quality at 8 bits is measured on the real weights, not here."""
    from breakaway.models.qwen4.model import Attention

    ids = [5 + i % 50 for i in range(110)]
    logits, kept = {}, {}
    for bits in (0, 8):
        model = _random_tiny(kv_bits=bits)
        cache = model.make_cache(256)
        first = model.forward(mx.array([ids[:7]]), cache)
        logits[bits] = mx.concatenate([first, *_feed(model, cache, ids, 7)], axis=1).astype(mx.float32)
        (st,) = _attention_states(cache)
        assert (st.keys.dtype, st.keys.shape[-1]) == ((mx.uint32, 17) if bits else (mx.bfloat16, 64))
        (att,) = [m for _, m in model.named_modules() if isinstance(m, Attention)]
        kept[bits] = [att._unpack(rows[:, :, : len(ids)]) for rows in (st.keys, st.values)]
    # The only attention layer is the last layer, so both models give it the same input and keep the same rows.
    for full, packed in zip(kept[0], kept[8], strict=True):
        assert mx.array_equal(packed, _rounded(full)).item()
    flips = np.flatnonzero(np.array(logits[0].argmax(-1) != logits[8].argmax(-1)))
    # In float64: a sum of about 248,000 float32 terms has a rounding error of its own.
    full, packed = (np.array(logits[b][0]).astype(np.float64) for b in (0, 8))

    def log_softmax(x):
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))

    log_p, log_q = log_softmax(full), log_softmax(packed)
    kl = (np.exp(log_p) * (log_p - log_q)).sum(-1)
    change = np.abs(full - packed).max(-1)

    def at(i):
        second, best = np.partition(full[i], -2)[-2:]
        return f"position {i}: KL {kl[i]:.3e}, largest logit change {change[i]:.3e}, 0-bit margin {best - second:.3e}"

    seen = "\n".join([f"largest KL at {at(kl.argmax())}", f"{len(flips)} different top tokens", *map(at, flips)])
    assert kl.max() < 1e-5, seen
    assert not len(flips), seen


def test_the_draft_head_keeps_8_bit_rows_and_drafting_changes_no_greedy_token():
    """At kv_bits=8 the draft head's attention cache is packed like the model's, and speculative greedy decoding gives
    the model's own greedy tokens."""
    from mlx.utils import tree_map

    import breakaway.speculative as sp
    from breakaway.models.qwen4.mtp import Qwen4MTP

    model = _random_tiny(kv_bits=8)
    head = Qwen4MTP(model)
    mx.random.seed(2)
    head.update(tree_map(_random_like, head.parameters()))
    prompt = mx.array([[5 + i % 50 for i in range(40)]])
    want = sp.greedy(model, prompt, 12, model.make_cache(128))
    head_cache = head.make_cache(128)
    tokens, _ = sp.speculative_greedy(model, head, prompt, 12, model.make_cache(128), head_cache)
    assert tokens == want
    (st,) = _attention_states(head_cache)
    assert (st.keys.dtype, st.keys.shape[-1]) == (mx.uint32, 17)


class _OneCopy:
    """Copies for a model that counts up: one, once `at` tokens are out, off by `wrong` at position k (COPIED:
    nowhere)."""

    def __init__(self, at, k, vocab=11, wrong=1):
        self.at, self.k, self.vocab, self.wrong = at, k, vocab, wrong
        self.tokens, self.proposed, self.accepted = [], False, []

    def append(self, token):
        self.tokens.append(token)

    def propose(self):
        if self.proposed or len(self.tokens) < self.at:
            return []
        self.proposed = True
        ids = self.right()
        if self.k < COPIED:
            ids[self.k] = (ids[self.k] + self.wrong) % self.vocab
        return ids

    def right(self):
        return [(self.tokens[-1] + 1 + i) % self.vocab for i in range(COPIED)]

    def observe(self, accepted):
        self.accepted.append(accepted)


class _OneCopyOf(_OneCopy):
    """_OneCopy for a model that goes on with `text`."""

    def __init__(self, text, *args):
        super().__init__(*args)
        self.text = text

    def right(self):
        return self.text[len(self.tokens) :][:COPIED]


@pytest.mark.parametrize("close", [False, True])
@pytest.mark.parametrize("k", range(COPIED + 1))
def test_a_stream_can_stop_anywhere_in_a_copied_run(k, close):
    """By its token limit or closed, as at an end token: the tokens, both caches and the index agree. The first
    round gives tokens 2 to 4, and the copy the k + 1 after them."""
    for n in range(1, 16):
        m, h, copies, stats = _Counting(), _Counting(), _OneCopy(2, k), sp.Stats()
        cache, head_cache = m.make_cache(), h.make_cache()
        stream = sp.speculative_greedy_stream(
            m, h, mx.array([[1, 2, 3]]), cache, head_cache, stats=stats, n=None if close else n, copies=copies
        )
        tokens = [next(stream) for _ in range(n)] if close else list(stream)
        stream.close()
        assert tokens == copies.tokens == [(4 + i) % 11 for i in range(n)]
        assert cache.position == 3 + n - 1 and head_cache.position == cache.position - 1
        assert copies.accepted == ([k] if n > 4 else [])
        counts = stats.copy_rounds, stats.copy_offered, stats.copy_accepted
        assert counts == ((1, COPIED, k) if n > 4 else (0, 0, 0))
        assert stats.accepted == k * (n > 4) + 2 * (stats.rounds - stats.copy_rounds)


@pytest.mark.parametrize("capacity, rounds", [(13, 0), (14, 1)])
def test_a_copy_needs_room_in_the_rows_allocated(capacity, rounds):
    """The prompt and the first round take 6 rows, a copy 8."""
    m, h, stats = _Counting(), _Counting(), sp.Stats()
    cache = m.make_cache()
    cache.max_len = capacity
    copies = _OneCopy(2, COPIED)
    prompt = mx.array([[1, 2, 3]])
    tokens = list(sp.speculative_greedy_stream(m, h, prompt, cache, h.make_cache(), stats=stats, n=6, copies=copies))
    assert tokens == [4, 5, 6, 7, 8, 9] and stats.copy_rounds == rounds


@pytest.mark.parametrize("prompt", [40, 80], ids=["prompt_path", "compiled"])
def test_a_copy_over_8_bit_rows_changes_no_greedy_token(prompt):
    """With a copy wrong at each position in turn, or right, at kv_bits=8: the model's own greedy tokens."""
    model = _random_tiny(kv_bits=8)
    head = Qwen4MTP(model)
    mx.random.seed(2)
    head.update(tree_map(_random_like, head.parameters()))
    ids = mx.array([[5 + i % 50 for i in range(prompt)]])
    want = sp.greedy(model, ids, 12, model.make_cache(128))
    for k in range(COPIED + 1):
        cache, head_cache, copies = model.make_cache(128), head.make_cache(128), _OneCopyOf(want, 2, k, VOCAB_SIZE)
        tokens = list(sp.speculative_greedy_stream(model, head, ids, cache, head_cache, n=12, copies=copies))
        assert tokens == want, k
        assert copies.accepted == [k]


def test_tokens_of_copy_rounds_count_for_the_shortlist_too(monkeypatch):
    seen, saw = [], sp._Shortlist.saw
    monkeypatch.setattr(sp._Shortlist, "saw", lambda self, tokens: seen.extend(tokens) or saw(self, tokens))
    m, h, copies = _Counting(), _Counting(), _OneCopy(2, COPIED)
    prompt = mx.array([[1, 2, 3]])
    tokens = list(sp.speculative_greedy_stream(m, h, prompt, m.make_cache(), h.make_cache(), n=20, copies=copies))
    assert copies.accepted == [COPIED] and seen[: len(tokens)] == tokens


class _RandomCopies:
    """Every other round, tokens drawn from the table's own chain with some uniform ones among them."""

    def __init__(self, p):
        self.p, self.rng, self.turn = p, np.random.default_rng(5), 0

    def append(self, token):
        self.last = token

    def propose(self):
        self.turn += 1
        ids, t = [], self.last
        for _ in range(COPIED * (self.turn % 2)):
            t = int(self.rng.integers(9) if self.rng.random() < 0.2 else self.rng.choice(9, p=self.p[t]))
            ids.append(t)
        return ids

    def observe(self, accepted):
        pass


@pytest.mark.parametrize("top_k", [6, 0])
def test_sampling_follows_the_model_with_copied_guesses(monkeypatch, top_k):
    target, guess = np.random.default_rng(0).normal(size=(2, 9, 9)).astype(np.float32)
    s, n, stats = Sampling(1.0, top_k, 0.95), 12_000, sp.Stats()
    m, h = _Table(target), _Table(guess)
    monkeypatch.setattr(_CountingCache, "max_len", n + 16)
    p = np.array(probabilities(m.logits, s)).astype(np.float64)
    copies = _RandomCopies(p / p.sum(axis=1, keepdims=True))
    prompt = mx.array([[0, 1]])
    tokens = list(
        sp.speculative_sample_stream(m, h, prompt, s, m.make_cache(), h.make_cache(), stats=stats, n=n, copies=copies)
    )
    assert 0 < stats.copy_accepted < COPIED * stats.copy_rounds
    seen = np.zeros((9, 9))
    np.add.at(seen, ([1, *tokens[:-1]], tokens), 1)
    rows = seen.sum(axis=1, keepdims=True)
    assert np.all(np.abs(seen / rows - p) < 4.5 * np.sqrt(p * (1 - p) / rows) + 1e-6)


class _Scripted:
    """A real model or head, its caches and hidden states its own, whose scores pick each row's token + step (a number,
    or a function of the tokens)."""

    def __init__(self, part, step=1):
        self.part, self.step = part, step

    def __getattr__(self, name):
        return getattr(self.part, name)

    def forward(self, ids, cache, last_logits=False, **kw):
        out = self.part.forward(ids, cache, last_logits=last_logits, **kw)
        logits, hidden = out if kw.get("with_hidden") else (out, None)
        V = self.part.vocab_size
        ids = ids[:, -1:] if last_logits else ids
        step = self.step(ids) if callable(self.step) else self.step
        logits = mx.depends(10.0 * (((ids + step) % V)[..., None] == mx.arange(V)), logits)
        return logits if hidden is None else (logits, hidden)


@pytest.fixture(scope="module", params=[0, 8], ids=["bf16_rows", "8_bit_rows"])
def filled(request):
    """A tiny model with a linear-attention layer, n-gram embeddings and random weights, and its head."""
    small = {"vocab_size": 512, "eos_token_id": 3, "ngram_vocab_size_base": 1000, "num_experts_per_tok": 2}
    m = build(Qwen4Config(**{**_TINY_DEFAULTS, **small}), Options(use_kernels=False, kv_bits=request.param))
    h, rng = Qwen4MTP(m), np.random.default_rng(7)

    def fill(name, a):
        if a.dtype == mx.uint32:
            return mx.array(rng.integers(0, 2**32, a.shape, dtype=np.uint32))
        if name.endswith(("scales", "biases")):
            x = rng.normal(0, 0.02, a.shape)
        else:
            x = 1 + 0.1 * rng.normal(size=a.shape) if a.ndim == 1 else 0.2 * rng.normal(size=a.shape)
        return mx.array(x.astype(np.float32)).astype(a.dtype)

    for part in (m, h):
        part.update(tree_map_with_path(fill, part.parameters()))
    return m, h


def _numpy(a):
    return np.array(a.astype(mx.float32) if mx.issubdtype(a.dtype, mx.floating) else a)


def _rows(cache, n, unpack=lambda rows: rows):
    """The cache's rows for its first n tokens (of blocks, the complete ones), the keys and values through unpack."""
    rows = [
        (name, mx.take(getattr(obj, name), mx.arange(n // every), axis=axis))
        for obj, name, axis, every in cache._positional
    ]
    return [_numpy(unpack(a) if name in ("keys", "values") else a) for name, a in rows]


def _held(cache, head_cache, pending, *unpack):
    """All that later tokens read: recurrent state, the rows up to each position (of blocks, the complete ones) and
    the head's pending row."""
    rows = [a for c in (cache, head_cache) for a in _rows(c, c.position, *unpack)]
    return [*map(_numpy, [*kept_arrays(cache), *kept_arrays(head_cache)]), *rows, _numpy(pending)]


def _unpacker(filled):
    return filled[0].model.layers[1].self_attn._unpack


@pytest.mark.parametrize("head_step", [1, 2], ids=["right_head", "wrong_head"])
@pytest.mark.parametrize("prompt", [30, 80], ids=["prompt_path", "compiled"])
def test_state_after_a_copy_is_that_of_the_tokens_kept(filled, prompt, head_step):
    """Stopped at each token of a copy, at the end of one with k accepted, and rounds later: the state is that of a
    fresh run over the same tokens."""
    m, h = _Scripted(filled[0]), _Scripted(filled[1], head_step)
    ids = [5 + i * 7 % 90 for i in range(prompt)]
    first = 4 if head_step == 1 else 2  # tokens out when the copy is proposed
    stops = [(k, k + 1) for k in range(COPIED + 1)] + [(COPIED, j) for j in range(1, COPIED + 1)]
    stops += [(k, k + 6) for k in range(COPIED + 1)]
    for k, more in stops:
        cache, head_cache = m.make_cache(256), h.make_cache(256)
        stats, copies = sp.Stats(), _OneCopy(2, k, 512)
        stream = sp.speculative_greedy_stream(m, h, mx.array([ids]), cache, head_cache, stats=stats, copies=copies)
        tokens = [next(stream) for _ in range(first + more)]
        stream.close()
        assert tokens == [ids[-1] + 1 + i for i in range(first + more)] and copies.accepted == [k]
        want_cache, want_head = m.make_cache(256), h.make_cache(256)
        _, pending = sp.feed(m, h, mx.array([ids + tokens[:-1]]), want_cache, want_head)
        assert (cache.position, head_cache.position) == (want_cache.position, want_head.position)
        unpack = _unpacker(filled)
        held = _held(cache, head_cache, stats.pending, unpack), _held(want_cache, want_head, pending, unpack)
        for got, want in zip(*held, strict=True):
            off = 0.05 * np.linalg.norm(want) if want.dtype.kind == "f" else 0  # token ids are exact
            assert np.linalg.norm(got - want) <= off, (k, more, got.shape)


@pytest.mark.parametrize("head_step", [1, 2, lambda ids: 1 + ids % 2], ids=["right_head", "wrong_head", "half_right"])
def test_tokens_handed_out_late_change_neither_tokens_nor_state(filled, monkeypatch, head_step):
    """Closed after any token, with every guess accepted, none, or the first of two: what later tokens read is the
    same bit for bit."""
    m, h = _Scripted(filled[0]), _Scripted(filled[1], head_step)
    ids = [5 + i * 7 % 90 for i in range(80)]

    def run(late, n):
        monkeypatch.setattr(sp, "on", lambda name: late if name == "late-yield" else on(name))
        cache, head_cache, stats = m.make_cache(256), h.make_cache(256), sp.Stats()
        stream = sp.speculative_greedy_stream(m, h, mx.array([ids]), cache, head_cache, stats=stats)
        tokens = [next(stream) for _ in range(n)]
        stream.close()
        counts = stats.rounds, stats.accepted, cache.position, head_cache.position
        return tokens, counts, _held(cache, head_cache, stats.pending, _unpacker(filled))

    for n in range(1, 10):
        (tokens, counts, held), (want, want_counts, want_held) = run(True, n), run(False, n)
        assert tokens == want == [ids[-1] + 1 + i for i in range(n)]
        assert counts == want_counts
        for a, b in zip(held, want_held, strict=True):
            assert np.array_equal(a, b), (n, a.shape)


@pytest.mark.parametrize("prompt", [30, 80], ids=["prompt_path", "compiled"])
def test_a_wrong_copy_leaves_nothing_behind(filled, prompt):
    """Two copies with different wrong tokens at k: whatever later tokens read is the same bit for bit, right after the
    copy and rounds later, and the prompt's rows are as they were."""
    m, h = _Scripted(filled[0]), _Scripted(filled[1])
    ids = [5 + i * 7 % 90 for i in range(prompt)]

    def run(n, copies=None):
        cache, head_cache, stats = m.make_cache(256), h.make_cache(256), sp.Stats()
        stream = sp.speculative_greedy_stream(m, h, mx.array([ids]), cache, head_cache, stats=stats, copies=copies)
        tokens = [next(stream) for _ in range(n)]
        stream.close()
        return tokens, cache, head_cache, stats.pending

    before = run(1)
    for k in range(COPIED):
        for n in (4 + k + 1, 4 + k + 6):
            copies = _OneCopy(2, k, 512), _OneCopy(2, k, 512, wrong=200)
            one, other = (run(n, c) for c in copies)
            assert one[0] == other[0] and [c.accepted for c in copies] == [[k], [k]]
            for a, b in zip(_held(*one[1:]), _held(*other[1:]), strict=True):
                assert np.array_equal(a, b), (k, n, a.shape)
            for old, new in zip(before[1:3], one[1:3]):
                for a, b in zip(_rows(old, prompt - 1), _rows(new, prompt - 1), strict=True):
                    assert np.array_equal(a, b), (k, n, a.shape)


@pytest.mark.parametrize("prompt", [30, 80], ids=["prompt_path", "compiled"])
def test_each_row_of_a_copy_is_its_own_tokens(filled, prompt):
    """Of all rows of a fresh run over the same tokens, the nearest to each row since the prompt is the one at its
    position, in the model's cache and the head's."""
    m, h = _Scripted(filled[0]), _Scripted(filled[1])
    ids = [*(5 + i * 7 % 90 for i in range(prompt - 1)), 300]  # no token repeats
    for k in range(COPIED + 1):
        cache, head_cache, copies = m.make_cache(256), h.make_cache(256), _OneCopy(2, k, 512)
        stream = sp.speculative_greedy_stream(m, h, mx.array([ids]), cache, head_cache, copies=copies)
        tokens = [next(stream) for _ in range(4 + k + 1)]
        stream.close()
        assert copies.accepted == [k]
        want_cache, want_head = m.make_cache(256), h.make_cache(256)
        sp.feed(m, h, mx.array([ids + tokens[:-1]]), want_cache, want_head)
        for c, want_c in ((cache, want_cache), (head_cache, want_head)):
            for name in ("keys", "values"):
                (st,), (want_st,) = _attention_states(c), _attention_states(want_c)
                kept = getattr(st, name)
                assert (kept.dtype, kept.shape[-1]) == ((mx.uint32, 17) if m.options.kv_bits else (mx.bfloat16, 64))
                got, want = (
                    _numpy(_unpacker(filled)(getattr(s, name)))[0].swapaxes(0, 1).reshape(256, -1)[: c.position]
                    for s in (st, want_st)
                )
                for i in range(prompt - 1, c.position):
                    nearest = np.linalg.norm(want - got[i], axis=1).argmin()
                    assert nearest == i, (k, name, i, nearest)


def test_the_estimate_counts_the_steps_a_copy_records(filled):
    """One buffer a slot can still hold a view of, and one for the running round."""
    m = filled[0]
    cache = m.make_cache(64)
    m.forward(mx.array([[5] * (COPIED + 1)]), cache, keep_steps=True)
    steps = sum(a.nbytes for a in cache.pending[2])
    assert cache_bytes(m, 1, 64, 2, COPIED) - cache_bytes(m, 1, 64, 2) == 2 * steps


START, AFTER, OTHER = list(range(100, 120)), list(range(200, 207)), list(range(300, 307))


def test_a_copy_follows_the_longest_match_and_the_newest_on_ties():
    context = START + AFTER + [2] + START[6:] + OTHER
    assert CopyDrafts(context + START).propose() == AFTER
    assert CopyDrafts(context + [3] + START[6:]).propose() == OTHER
    assert CopyDrafts(context + [3] + START[8:]).propose() == OTHER  # 12 tokens
    assert CopyDrafts(context + [3] + START[9:]).propose() == []  # 11


def test_copies_have_one_length():
    assert CopyDrafts([]).propose() == CopyDrafts(START).propose() == []
    assert CopyDrafts(START + AFTER[:3] + START).propose() == AFTER[:3] + START[:4]
    assert CopyDrafts([5, 6, 7] * 10).propose() == [5, 6, 7, 5, 6, 7, 5]


def test_copies_pause_after_misses_in_a_row():
    copies = CopyDrafts([5, 6, 7] * 10)
    for accepted in (0, 0, 0, 1, 0, 0, 0):
        copies.observe(accepted)
    assert copies.propose()
    copies.observe(0)
    assert [bool(copies.propose()) for _ in range(9)] == [False] * 8 + [True]


def test_tokens_indexed_at_once_or_one_by_one_give_the_same_copies():
    rng = np.random.default_rng(0)
    phrases = rng.integers(0, 50, (4, 20))
    ids = phrases[rng.integers(0, 4, 100)].flatten().tolist()
    grown, half = CopyDrafts([]), CopyDrafts(ids[:1000])
    found = 0
    for i, t in enumerate(ids):
        grown.append(t)
        if i >= 1000:
            half.append(t)
            if i % 7 == 0:
                copy = CopyDrafts(ids[: i + 1]).propose()
                assert copy == half.propose() == grown.propose()
                found += bool(copy)
    assert found


@pytest.mark.parametrize("tight", [False, True])
def test_requests_with_copies_on_and_off_give_the_same_tokens(filled, tight):
    """The prompt repeats its start, and the model continues it up to 60. Then a prefix hit, a cut and a cancel."""
    from threading import Event

    m, h = _Scripted(filled[0]), _Scripted(filled[1], 2)
    ids, n = list(range(5, 61)) + list(range(5, 31)), 40
    max_len = len(ids) + n + 2 if tight else 512
    engines = [PrefixCache(m, h, max_len=max_len, chunk=16, slots=1, copy_drafts=on) for on in (True, False)]
    for engine in engines:
        stream, _ = engine.start(ids, n, None, 0)
        assert list(stream) == list(range(31, 31 + n))
    on, off = engines
    assert 0 < on.stats.copy_accepted <= on.stats.accepted and on.stats.rounds < off.stats.rounds
    assert off.copies is None and off.stats.copy_rounds == 0

    stream, hit = on.start(ids, n, None, 0)
    out = [next(stream) for _ in range(12)]
    stream.close()
    assert hit > 0 and on.stats.copy_rounds > 0
    fed = [out[-1], 7, 8, 9]
    stream = on.resume(len(ids) + len(out) + 3, fed, 4, None, 0)
    assert list(stream) == [10, 11, 12, 13]
    assert on.copies.ids == ids + out + fed[1:] + [10, 11, 12, 13]

    copies, cancel = on.copies, Event()
    cancel.set()
    assert on.start(ids, n, None, 0, cancel=cancel) == (None, 0) and on.copies is copies


def test_copies_from_another_text_change_the_guesses_only(filled):
    """The prompt numbers its lines of 8 tokens with a 3, so its own matches are too short."""
    m, h = _Scripted(filled[0]), _Scripted(filled[1], 2)
    engine = PrefixCache(m, h, max_len=512, chunk=16, slots=1, copy_drafts=True)
    text, turn, n = list(range(5, 61)), list(range(5, 31)), 40
    ids = [t for i in range(0, len(text), 8) for t in (3, *text[i : i + 8])] + turn
    copied = []
    for copy_from in (None, text + turn, text[:36] + [3] * 20 + turn):
        stream, _ = engine.start(ids, n, None, 0, copy_from=copy_from)
        assert list(stream) == list(range(31, 31 + n))
        copied.append((engine.stats.copy_offered, engine.stats.copy_accepted))
    (none, _), (offered, right), (_, wrong) = copied
    assert none == 0 and offered >= right > wrong > 0


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("all_accepted", [False, True])
def test_a_reply_that_grows_the_caches_never_holds_the_old_buffers(monkeypatch, all_accepted, depth):
    """Once a cache has grown, nothing in Python refers to a buffer it had before, and the reply is the one a cache
    that starts large enough gives. Zero weights accept every guess; random ones reject most. Python can't see the
    buffers an unevaluated guess reads, so the head's growth is checked by when it happens: before a round's first
    guess, while its cache is still behind the model's."""
    if all_accepted:
        model, head = _tiny()
        model.grow_by = 32
    else:
        model = _random_tiny()
        head = Qwen4MTP(model)
        mx.random.seed(2)
        head.update(tree_map(_random_like, head.parameters()))
    head.grow_by = 32
    prompt, n = mx.array([[5 + i % 50 for i in range(40)]]), 40
    large, head_large = model.make_cache(128), head.make_cache(128)
    model.grow(large, 96)
    head.grow(head_large, 96)
    want, _ = sp.speculative_greedy(model, head, prompt, n, large, head_large, depth=depth)

    grow, grown, held, behind = Runtime.grow, [], [], []

    def watched(self, growing, length):
        old = [weakref.ref(getattr(obj, name)) for obj, name, _, _ in growing._positional]
        before = growing.capacity
        if self is head:
            behind.append(growing.position < cache.position)
        grow(self, growing, length)
        grown.append((self is head, before, growing.capacity))
        held.append(sum(a() is not None for a in old))

    monkeypatch.setattr(Runtime, "grow", watched)
    cache, head_cache = model.make_cache(128), head.make_cache(128)
    tokens, stats = sp.speculative_greedy(model, head, prompt, n, cache, head_cache, depth=depth)
    assert tokens == want
    assert (cache.position, head_cache.position) == (40 + n - 1, 40 + n - 2)
    assert (stats.accepted == depth * stats.rounds) == all_accepted
    assert {(False, 64, 96), (True, 64, 96)} <= set(grown)  # both caches grew during the reply
    assert held == [0] * len(grown)
    assert all(behind)
