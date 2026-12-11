"""The engine interface (breakaway.engine) on Qwen4: snapshots, memory,
cache limits. Tokens come from the frozen evaluation text."""

import json

import mlx.core as mx
import pytest

from .reference import DATA


@pytest.fixture(scope="module")
def ids():
    return mx.array(json.loads((DATA / "eval_ids.json").read_text()))[None]




def test_decode_memory_stays_bounded(qwen4, ids):
    """Every decode step's peak memory stays small, including the step that crosses
    the indexer budget. Guards against state the logits don't read (block keys below
    the budget) being left queued: each queued step held its own copy of the buffers
    (84 MB per step at this size) until the crossing step ran the whole backlog."""
    cache = qwen4.make_cache(32768)
    y = mx.argmax(qwen4.forward(ids[:, :2000], cache)[:, -1:], -1)
    mx.eval(y)
    worst = (0, 0)
    while cache.position < 2064:
        mx.synchronize()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        pos = cache.position
        y = mx.argmax(qwen4.forward(y, cache), -1)
        mx.eval(y)
        mx.synchronize()
        worst = max(worst, ((mx.get_peak_memory() - base) / 1e6, pos))
    print(f"\nworst step: {worst[0]:.0f} MB at position {worst[1]}")
    assert worst[0] < 64, worst


def test_guess_restore_then_decode(qwen4, ids):
    """Phase 4's pattern above the budget: run several guessed tokens in one call,
    restore, then decode one token at a time. Must equal never having guessed."""
    model = qwen4

    def run(guess):
        cache = model.make_cache(2560)
        model.forward(ids[:, :2100], cache)
        if guess:
            snap = model.snapshot(cache)
            model.forward(ids[:, 2300:2306], cache)  # wrong guesses
            model.restore(cache, snap)
        out = [model.forward(ids[:, t : t + 1], cache) for t in range(2100, 2110)]
        mx.eval(out)
        return out

    for a, b in zip(run(False), run(True)):
        assert mx.array_equal(a, b).item()


def test_snapshot_restore_replays_exactly(qwen4, ids):
    model = qwen4
    cache = model.make_cache(256)
    model.forward(ids[:, :50], cache)
    snap = model.snapshot(cache)
    first = [model.forward(ids[:, t : t + 1], cache) for t in range(50, 60)]
    model.forward(ids[:, 60:70], cache)  # move further, several tokens at once
    model.restore(cache, snap)
    assert cache.position == 50
    model.forward(ids[:, 100:105], cache)  # different tokens over the same positions
    model.restore(cache, snap)
    assert cache.position == 50
    again = [model.forward(ids[:, t : t + 1], cache) for t in range(50, 60)]
    for a, b in zip(first, again):
        assert mx.array_equal(a, b).item()


def test_stale_snapshot_is_refused(qwen4, ids):
    cache = qwen4.make_cache(128)
    qwen4.forward(ids[:, :30], cache)
    early = qwen4.snapshot(cache)
    qwen4.forward(ids[:, 30:50], cache)
    late = qwen4.snapshot(cache)
    qwen4.restore(cache, early)
    qwen4.forward(ids[:, 60:90], cache)  # rewrites positions 30-59
    with pytest.raises(ValueError, match="stale"):
        qwen4.restore(cache, late)
    qwen4.restore(cache, early)  # still fine


def test_cache_full_is_an_error(qwen4, ids):
    cache = qwen4.make_cache(16)
    qwen4.forward(ids[:, :16], cache)
    with pytest.raises(ValueError, match="cache full"):
        qwen4.forward(ids[:, 16:17], cache)
