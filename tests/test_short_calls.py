"""Short calls that check guessed tokens (speculative decoding): with
exact_short_calls, a call of S tokens gives every token exactly what one-token
calls give, and keep(cache, n) leaves the cache exactly where n one-token calls
would. Bit for bit, so nothing hides behind rounding."""

import json
import os
from pathlib import Path

import mlx.core as mx
import pytest

from breakaway.engine import prefill

from .reference import DATA, floor_dir


@pytest.fixture(scope="module")
def exact(qwen4_with):
    """Stacked, as the served model runs (conftest.qwen4_with)."""
    model = qwen4_with(exact_short_calls=True)
    mlp = model.model.layers[0].mlp
    assert "_gate_up" in mlp.switch_mlp.__dict__ and "_shared_in" in mlp.__dict__
    return model


def test_an_instance_on_shared_weights_runs_every_stack(exact, qwen4):
    """F15: the exact-mode instance holds every stack the served model holds, attention's
    (q, k, v and the indexer's projection) included, so the tests run the served paths."""
    from .conftest import assert_same_stacks, layer_stacks

    assert_same_stacks(exact, qwen4)
    kinds = {(type(src).__name__, attr) for layer in qwen4.model.layers
             for src, attr in layer_stacks(layer) if attr in src.__dict__}
    assert ("Attention", "_in") in kinds and ("GatedDeltaNet", "_in") in kinds, kinds


@pytest.fixture(scope="module")
def ids():
    return json.loads((DATA / "eval_ids.json").read_text())


def _cache_at(model, ids, start):
    cache = model.make_cache(4096)
    mx.eval(prefill(model, mx.array(ids[:start])[None], cache))
    return cache


@pytest.mark.parametrize("start", [1500, 2100, 2400, 2401, 2402, 2403])  # below, across and past the budget; every block offset
@pytest.mark.parametrize("S", [2, 4])
def test_short_call_equals_one_token_calls(exact, ids, start, S):
    a = _cache_at(exact, ids, start)
    b = _cache_at(exact, ids, start)
    multi = exact.forward(mx.array([ids[start : start + S]]), a)
    single = mx.concatenate([exact.forward(mx.array([[t]]), b) for t in ids[start : start + S]], axis=1)
    mx.eval(multi, single)
    assert mx.array_equal(multi, single).item()
    for x, y in zip(a.arrays(), b.arrays()):
        assert mx.array_equal(x, y).item()


@pytest.mark.parametrize("start", [1500, 2400, 2403])
@pytest.mark.parametrize("S,n", [(2, 1), (4, 1), (4, 3), (4, 4)])
def test_keep_equals_one_token_calls(exact, ids, start, S, n):
    """Check S tokens, keep the first n: recurrent state, position and the next
    call's logits equal n one-token calls."""
    a = _cache_at(exact, ids, start)
    b = _cache_at(exact, ids, start)
    mx.eval(exact.forward(mx.array([ids[start : start + S]]), a, keep_steps=True))
    exact.keep(a, n)
    for t in ids[start : start + n]:
        mx.eval(exact.forward(mx.array([[t]]), b))
    assert a.position == b.position == start + n
    for x, y in zip(a.kept_arrays(), b.kept_arrays()):
        assert mx.array_equal(x, y).item()
    nxt = ids[start + n]
    x, y = exact.forward(mx.array([[nxt]]), a), exact.forward(mx.array([[nxt]]), b)
    assert mx.array_equal(x, y).item()


@pytest.fixture(scope="module")
def mtp_head(exact):
    path = os.environ.get("BREAKAWAY_QWEN4_MTP")
    if not path:
        pytest.skip("set BREAKAWAY_QWEN4_MTP to Qwen's mtp.* tensors (safetensors file or directory)")
    from breakaway.models.qwen4.mtp import load_mtp

    return load_mtp(exact, Path(path), bits=4)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("text", ["eval_ids.json", "long_eval_ids.json"])
def test_speculative_greedy_equals_greedy(exact, mtp_head, text, depth):
    """With exact short calls, speculative decoding emits plain greedy's tokens,
    whatever the head guesses: accepted rounds and rejected ones (keep), one guess
    a round or several chained (the head guessing from its own hidden state)."""
    from breakaway.speculative import greedy, speculative_greedy

    prompt = mx.array(json.loads((DATA / text).read_text())[:2116])[None]
    plain = greedy(exact, prompt, 96, exact.make_cache(8192))
    spec, stats = speculative_greedy(exact, mtp_head, prompt, 96, exact.make_cache(8192), depth=depth)
    assert stats.rounds * depth > stats.accepted > 0  # both kinds of round happened
    assert spec == plain


def test_the_head_drafts_with_a_4bit_lm_head_only_when_the_main_one_has_more_bits(exact, mtp_head):
    """load_mtp(draft_lm_head_bits=4): on a file whose lm_head has more bits, the head
    scores guesses with a 4-bit copy of the same matrix (the main one dequantized and
    quantized again, group 64), kept out of its parameters; the main model's lm_head
    is untouched.
    On a 4-bit file the head uses the main lm_head itself."""
    from mlx.utils import tree_flatten

    lm = exact.lm_head
    draft = mtp_head.__dict__.get("_draft_lm_head")
    names = {k for k, _ in tree_flatten(mtp_head.parameters())}
    assert not any("draft" in k for k in names)
    if lm.bits <= 4:
        assert draft is None
        return
    assert draft is not None and draft.bits == 4 and draft.group_size == 64
    full = mx.dequantize(lm.weight, lm.scales, lm.biases, group_size=lm.group_size, bits=lm.bits)
    for got, want in zip((draft.weight, draft.scales, draft.biases), mx.quantize(full, group_size=64, bits=4)):
        assert mx.array_equal(got, want).item()
    assert lm.bits > 4 and exact.lm_head is lm


@pytest.fixture(scope="module")
def batched_head(pair):
    path = os.environ.get("BREAKAWAY_QWEN4_MTP")
    if not path:
        pytest.skip("set BREAKAWAY_QWEN4_MTP to Qwen's mtp.* tensors (safetensors file or directory)")
    from breakaway.models.qwen4.mtp import load_mtp

    return load_mtp(pair[1], Path(path), bits=4)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("text", ["eval_ids.json", "long_eval_ids.json"])
def test_speculative_greedy_leaves_greedy_only_at_near_ties(pair, batched_head, text, qwen4_path, depth):
    """Without exact_short_calls, checking calls round differently from one-token
    calls. Speculative greedy may then leave plain greedy, but only where plain
    greedy's top two logits were within the frozen margin
    (data/guess_check_margin.json)."""
    from breakaway.speculative import greedy, speculative_greedy

    ours = pair[1]
    allowed = json.loads((floor_dir(qwen4_path) / "guess_check_margin.json").read_text())["allowed_margin"]
    prompt = mx.array(json.loads((DATA / text).read_text())[:2116])[None]
    plain = greedy(ours, prompt, 128, ours.make_cache(8192))
    spec, _ = speculative_greedy(ours, batched_head, prompt, 128, ours.make_cache(8192), depth=depth)
    i = next((i for i, (a, b) in enumerate(zip(plain, spec)) if a != b), None)
    if i is None:
        return
    # plain greedy's margin at the first token that differs
    cache = ours.make_cache(8192)
    for s in range(0, 2116, 512):
        last = ours.forward(prompt[:, s : s + 512], cache)
    for t in plain[:i]:
        last = ours.forward(mx.array([[t]]), cache)
    top2 = mx.topk(last[0, -1].astype(mx.float32), 2)
    margin = (top2.max() - top2.min()).item()
    print(f"\n{text}: first difference at token {i}, plain margin {margin:.4f} (allowed {allowed})")
    assert margin <= allowed


def test_checking_calls_flip_only_within_margin(qwen4, qwen4_path):
    """Without exact_short_calls, a two-token checking call (keep_steps, as
    speculative decoding runs it) rounds differently from one-token calls. Teacher-
    forced on the frozen positions (data/guess_check_margin.json: 1,000 from 2,116,
    1,000 from 9,000, 600 from 33,000 of the long text), wherever the checking call's
    top token differs from the one-token call's, the one-token call's top-1 minus
    top-2 logit must be within the allowed margin (2x the largest such margin of the
    reference against itself, kernels on vs off)."""
    spec = json.loads((floor_dir(qwen4_path) / "guess_check_margin.json").read_text())
    ids = json.loads((DATA / "long_eval_ids.json").read_text())
    flipped = []
    for start, n in spec["windows"]:
        a, b = qwen4.make_cache(), qwen4.make_cache()
        for c in (a, b):
            mx.eval(prefill(qwen4, mx.array(ids[:start])[None], c))
        for p in range(start, start + n, 2):
            va = qwen4.forward(mx.array([ids[p : p + 2]]), a, keep_steps=True)[0].astype(mx.float32)
            vb = mx.concatenate([qwen4.forward(mx.array([[t]]), b) for t in ids[p : p + 2]], axis=1)[0].astype(mx.float32)
            top2 = mx.topk(vb, 2, axis=-1)
            flip = mx.argmax(va, -1) != mx.argmax(vb, -1)
            margins = (top2.max(-1) - top2.min(-1)).tolist()
            flipped += [(p + i, margins[i]) for i, f in enumerate(flip.tolist()) if f]
        del a, b
        mx.clear_cache()
    worst = max(flipped, key=lambda f: f[1], default=(None, 0.0))
    print(f"\n{len(flipped)} flips; largest margin {worst[1]:.4f} at {worst[0]} (allowed {spec['allowed_margin']})")
    assert worst[1] <= spec["allowed_margin"], worst


def _sample_one_round_at_a_time(model, head, prompt, n, sampling, seed):
    """speculative_sample as a straight loop: each round built after the last one's
    result is read (no pipelining, no rollback). The reference for the pipelined
    loop: same keys per round, so the same tokens."""
    from breakaway.speculative import accept_or_resample_candidates, candidates, draw_candidate

    cache, head_cache = model.make_cache(8192), head.make_cache(8192)
    key = mx.random.key(seed)
    P = prompt.shape[1]
    for s in range(0, P, 2048):
        logits, hidden = model.forward(prompt[:, s : s + 2048], cache, with_hidden=True)
        rows = min(s + 2048, P - 1) - s
        if rows > 0:
            mx.eval(head.forward(prompt[:, s + 1 : s + 1 + rows], head_cache, inputs=(hidden[:, :rows],)))
        mx.eval(logits, hidden)
    key, k = mx.random.split(key)
    t = draw_candidate(*candidates(logits[:, -1], sampling), k)[:, None]
    pending_h, pending_ids, out = hidden[:, -1:], t, [t.item()]
    while len(out) < n:
        key, k_draft, k_check, k_bonus = mx.random.split(key, 4)
        q_idx, q = candidates(head.forward(pending_ids, head_cache, inputs=(pending_h,))[:, -1], sampling)
        d = draw_candidate(q_idx, q, k_draft)[:, None]
        logits, hidden = model.forward(mx.concatenate([t, d], axis=1), cache, keep_steps=True, with_hidden=True)
        p_idx, p = candidates(logits, sampling)
        accepted, replacement = accept_or_resample_candidates(p_idx[:, 0], p[:, 0], q_idx, q, d[:, 0], k_check)
        bonus = draw_candidate(p_idx[:, 1], p[:, 1], k_bonus)
        if accepted.item():
            out += [d.item(), bonus.item()]
            t = bonus[:, None]
            pending_h, pending_ids = hidden, mx.concatenate([d, t], axis=1)
        else:
            model.keep(cache, 1)
            out.append(replacement.item())
            t = replacement[:, None]
            pending_h, pending_ids = hidden[:, :1], t
    return out[:n]


@pytest.mark.parametrize("seed", [0, 1])
def test_pipelined_speculative_sample_draws_the_same_tokens(pair, batched_head, seed):
    """speculative_sample builds the next round before reading this one's result
    and rolls back on a reject: the same tokens as one round at a time."""
    from breakaway.speculative import Sampling, speculative_sample

    ours = pair[1]
    prompt = mx.array(json.loads((DATA / "eval_ids.json").read_text())[:2116])[None]
    want = _sample_one_round_at_a_time(ours, batched_head, prompt, 64, Sampling(), seed)
    got, stats = speculative_sample(ours, batched_head, prompt, 64, Sampling(), ours.make_cache(8192),
                                    batched_head.make_cache(8192), seed=seed)
    assert stats.rounds > stats.accepted > 0  # both kinds of round happened
    assert got == want


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8, 13])
def test_closing_a_speculative_stream_rolls_back_to_the_tokens_yielded(exact, mtp_head, k, depth):
    """Closed after k tokens, mid-round or not, speculative_greedy_stream leaves the
    cache holding the prompt and the first k - 1 tokens: queued rounds are rolled
    back. Greedy decoding from there continues plain greedy's tokens, and speculating
    from there (the head fed as the stream left it: stats.pending) does too."""
    from breakaway.speculative import Stats, greedy, greedy_stream, speculative_greedy_stream

    prompt = mx.array(json.loads((DATA / "eval_ids.json").read_text())[:2116])[None]
    plain = greedy(exact, prompt, k + 24, exact.make_cache(8192))
    cache, head_cache, stats = exact.make_cache(8192), mtp_head.make_cache(8192), Stats()
    stream = speculative_greedy_stream(exact, mtp_head, prompt, cache, head_cache, stats=stats, depth=depth)
    got = [next(stream) for _ in range(k)]
    stream.close()
    assert got == plain[:k]
    assert cache.position == prompt.shape[1] + k - 1
    if depth != 1:  # every row but the pending one (depth 1 can lose one: see PROGRESS 12-15, close after a bonus)
        assert head_cache.position == cache.position - 1
    snap = exact.snapshot(cache)
    assert list(greedy_stream(exact, mx.array([[got[-1]]]), cache, n=8)) == plain[k : k + 8]
    exact.restore(cache, snap)
    again = speculative_greedy_stream(exact, mtp_head, mx.array([[got[-1]]]), cache, head_cache, n=16,
                                      pending=stats.pending, depth=depth)
    assert list(again) == plain[k : k + 16]


def _story_ids(qwen4_path):
    from breakaway.chat import ChatFormat

    chat = ChatFormat(qwen4_path)
    return chat.encode([{"role": "user", "content": "Write a long story about a lighthouse keeper and a storm."}], enable_thinking=False)


def _greedy_after(model, ids, n):
    from breakaway.engine import prefill
    from breakaway.speculative import greedy_stream

    cache = model.make_cache(4096)
    prefill(model, mx.array(ids[:-1])[None], cache)
    return list(greedy_stream(model, mx.array(ids[-1:])[None], cache, n=n))


# Round costs, in plain steps, that make speculation lose or win for sure: the verdict
# itself (Engine._losing on round logs) is tested without a GPU in test_server.py. Measured
# on the story prompt, the gain sat at 0.97 to 1.08 against the 0.95 line, so a calibrated
# r0 made these tests flip with whatever else the suite had run (F9).
_LOSES = {"greedy": [(0, 6.0)], "sample": [(0, 6.0)]}
_WINS = {"greedy": [(0, 0.5)], "sample": [(0, 0.5)]}


def _engine(exact, mtp_head, r0):
    from breakaway.server import Engine

    engine = Engine(exact, mtp_head, max_len=4096, fallback=True)
    engine.r0_points = r0
    return engine


def test_server_falls_back_to_plain_decoding_where_guesses_miss(exact, mtp_head, qwen4_path):
    """Speculation judged losing (r0 forced): the server's stream goes plain for 256
    tokens, tries speculation again, goes plain for 512, and still gives plain greedy's
    tokens (fed with the same call boundaries)."""
    ids = _story_ids(qwen4_path)
    engine = _engine(exact, mtp_head, _LOSES)
    stream, _ = engine.start(ids, 1100, 0.0, 0, 1.0, 0)
    got = list(stream)
    at = [k for _, k in engine.stats.switches]
    assert len(at) >= 3 and at[1] - at[0] == 256 and (len(at) == 3 or at[3] - at[2] == 512), at
    assert got == _greedy_after(exact, ids, 1100)


def test_a_stall_or_an_idle_gpu_keeps_the_tokens(exact, mtp_head):
    """A 2 s stall in a run where speculation wins, and a request that starts after the
    GPU sat idle (a client's tool running): plain greedy's tokens throughout. That the
    verdict ignores a stall and a slowed clock: test_server.test_losing_reads_acceptance_and_round_times."""
    import time

    engine = _engine(exact, mtp_head, _WINS)
    ids = json.loads((DATA / "eval_ids.json").read_text())[:2116]
    stream, _ = engine.start(ids, 400, 0.0, 0, 1.0, 0)
    got = []
    for i, t in enumerate(stream):
        got.append(t)
        if i == 100:
            time.sleep(2)
    assert got == _greedy_after(exact, ids, 400)
    time.sleep(5)
    stream, _ = engine.start(ids, 300, 0.0, 0, 1.0, 0)
    assert list(stream) == got[:300]


def test_a_stall_right_after_going_back_to_speculation(exact, mtp_head):
    """Speculation made to lose at first, then to win: after 256 plain tokens it
    speculates again, a 2 s stall lands right after it does, and it keeps speculating;
    the tokens are plain greedy's throughout."""
    import time

    ids = json.loads((DATA / "eval_ids.json").read_text())[:2116]
    engine = _engine(exact, mtp_head, _LOSES)
    stream, _ = engine.start(ids, 700, 0.0, 0, 1.0, 0)
    got, stalled = [], False
    for t in stream:
        got.append(t)
        switches = engine.stats.switches
        if len(switches) == 1:
            engine.r0_points = _WINS
        if len(switches) == 2 and not stalled:
            time.sleep(2)
            stalled = True
    assert stalled and len(engine.stats.switches) == 2, engine.stats.switches
    assert got == _greedy_after(exact, ids, 700)


def test_server_path_keeps_the_head_aligned(exact, mtp_head):
    """The server feeds a prompt in pieces (all but the last token, then the last;
    after a prefix hit, the rest) and restores snapshots taken before earlier
    replies were decoded. It gives the tokens, rounds and acceptances of the stream
    functions fed the same pieces directly, so the head's pending row survives the
    pieces and the restores (a misaligned row would only lower acceptance)."""
    from breakaway.server import Engine
    from breakaway.speculative import Stats, feed, speculative_greedy_stream

    ids = json.loads((DATA / "eval_ids.json").read_text())[:40]
    x = mx.array(ids)[None]
    for first in (None, ids[:24]):
        cache, head_cache, pending = exact.make_cache(4096), mtp_head.make_cache(4096), None
        for a, b in ([(0, 23), (23, 39)] if first else [(0, 39)]):
            _, pending = feed(exact, mtp_head, x[:, a:b], cache, head_cache, pending)
        want = Stats()
        tokens = list(speculative_greedy_stream(exact, mtp_head, x[:, 39:], cache, head_cache, stats=want, n=48, pending=pending))
        engine = Engine(exact, mtp_head, max_len=4096)
        if first:
            s, _ = engine.start(first, 32, 0.0, 0, 1.0, 0)
            list(s)
        s, hit = engine.start(ids, 48, 0.0, 0, 1.0, 0)
        assert hit == (23 if first else 0)
        assert list(s) == tokens
        assert (engine.stats.rounds, engine.stats.accepted) == (want.rounds, want.accepted) and want.accepted > 0


@pytest.mark.parametrize("position", [0, 2116])
def test_short_calls_are_row_by_row(exact, ids, position):
    """With exact_short_calls, a call of 2 to 4 tokens gives each row's logits bit
    for bit as one-token calls do (a guess check is 2 tokens; a depth-2 check 3)."""
    cache = exact.make_cache(4096)
    if position:
        mx.eval(prefill(exact, mx.array(ids[:position])[None], cache))
    snap = exact.snapshot(cache)
    for S in (2, 3, 4):
        x = mx.array(ids[position : position + S])[None]
        exact.restore(cache, snap)
        together = exact.forward(x, cache)
        exact.restore(cache, snap)
        apart = mx.concatenate([exact.forward(x[:, i : i + 1], cache) for i in range(S)], axis=1)
        assert mx.array_equal(together, apart).item(), S


@pytest.mark.parametrize("depth", [2, 3])
def test_chained_speculative_sample_draws_the_same_tokens_however_it_ends(pair, batched_head, depth):
    """Chained guesses, sampled: each round's keys come from the seed in round order,
    so a stream that stops at 48 tokens (its last rounds built one at a time) draws
    the first 48 of one that goes on to 80 (rounds built ahead and rolled back), and
    closing mid-round leaves the cache at the tokens yielded."""
    from breakaway.speculative import Sampling, Stats, speculative_sample, speculative_sample_stream

    ours = pair[1]
    prompt = mx.array(json.loads((DATA / "eval_ids.json").read_text())[:2116])[None]
    long, stats = speculative_sample(ours, batched_head, prompt, 80, Sampling(), ours.make_cache(8192),
                                     batched_head.make_cache(8192), seed=3, depth=depth)
    short, _ = speculative_sample(ours, batched_head, prompt, 48, Sampling(), ours.make_cache(8192),
                                  batched_head.make_cache(8192), seed=3, depth=depth)
    assert 0 < stats.accepted < stats.rounds * depth
    assert short == long[:48]
    cache, head_cache = ours.make_cache(8192), batched_head.make_cache(8192)
    stream = speculative_sample_stream(ours, batched_head, prompt, Sampling(), cache, head_cache, seed=3,
                                       stats=Stats(), depth=depth)
    got = [next(stream) for _ in range(29)]
    stream.close()
    assert got == long[:29]
    assert cache.position == prompt.shape[1] + 28
    assert head_cache.position == cache.position - 1


def test_the_server_at_depth_2_emits_plain_greedys_tokens(exact, mtp_head):
    """Engine(depth=2): two chained guesses a round; the reply is plain greedy's."""
    from breakaway.server import Engine

    engine = Engine(exact, mtp_head, max_len=4096, depth=2)
    ids = json.loads((DATA / "eval_ids.json").read_text())[:2116]
    stream, _ = engine.start(ids, 96, 0.0, 0, 1.0, 0)
    assert list(stream) == _greedy_after(exact, ids, 96)


def test_the_server_takes_depth_1_or_2():
    from breakaway.server import Engine

    for bad in (3, "auto"):
        with pytest.raises(ValueError):
            Engine(None, None, depth=bad)
    with pytest.raises(ValueError):
        Engine(None, None, depth=2, fallback=True)
