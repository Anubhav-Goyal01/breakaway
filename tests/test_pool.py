"""Routed experts read from the checkpoint file (models/qwen4/pool.py), against the same checkpoint held
in memory. The checkpoint is a small one of random quantized weights, so the tests need no model."""

import json
import shutil
import threading
import time
import weakref

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from breakaway.engine import prefill
from breakaway.load import load
from breakaway.models.qwen4 import Options, build, pool
from breakaway.models.qwen4.config import Qwen4Config
from breakaway.switches import on
from breakaway.tables import safetensors_index

from .test_ngram import _TINY_DEFAULTS

VOCAB, SLOTS, CHUNK = 512, 6, 64
TINY = {
    **_TINY_DEFAULTS,
    "num_hidden_layers": 3,
    "layer_types": ("linear_attention", "full_attention", "linear_attention"),
    "vocab_size": VOCAB,
    "eos_token_id": 3,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "ngram_vocab_size_base": 1000,
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A checkpoint folder of random weights in the layout load() reads."""
    path = tmp_path_factory.mktemp("tiny")
    text = {**TINY, "rope_parameters": {"rope_theta": TINY["rope_theta"], "partial_rotary_factor": 0.25}}
    quant = {"group_size": TINY["group_size"], "bits": TINY["bits"]}
    (path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "quantization": quant, **text}))
    rng, weights = np.random.default_rng(7), {}
    for name, p in tree_flatten(build(Qwen4Config(**TINY)).parameters()):
        if p.dtype == mx.uint32:
            weights[name] = mx.array(rng.integers(0, 2**32, p.shape, dtype=np.uint32))
            continue
        if name.endswith(("scales", "biases")):
            a = rng.normal(0, 0.02, p.shape)
        elif p.ndim == 1 and name.endswith("weight"):
            a = 1 + 0.1 * rng.normal(size=p.shape)
        else:
            a = 0.2 * rng.normal(size=p.shape)
        weights[name] = mx.array(a.astype(np.float32)).astype(p.dtype)
    mx.save_safetensors(str(path / "model-00001-of-00001.safetensors"), weights)
    return path


def resident(path):
    return load(path, options=Options(compile_decode=False))


def pooled(path, slots=SLOTS):
    return load(path, options=Options(expert_slots=slots, compile_decode=False))


def tokens(n: int, seed: int = 0) -> list[int]:
    return np.random.default_rng(seed).integers(4, VOCAB, n).tolist()


def decode(model, cache, logits, n: int) -> tuple[list, list]:
    """n greedy tokens, one per call, and each call's logits."""
    out, seen = [], []
    for _ in range(n):
        out.append(int(mx.argmax(logits[0, -1]).item()))
        logits = model.forward(mx.array([[out[-1]]]), cache)
        mx.eval(logits)
        seen.append(np.array(logits.astype(mx.float32)))
    return out, seen


def test_slots_hold_the_files_rows_and_the_least_recent_goes_first(checkpoint):
    index = safetensors_index(checkpoint)
    files = {file: open(file, "rb") for file in {e["file"] for e in index.values()}}
    p = pool.LayerPool(1, index, 4, {file: f.fileno() for file, f in files.items()})
    assert p.ensure(np.array([[5, 9, 7, 1]])).tolist() == [[0, 1, 2, 3]]
    assert p.ensure(np.array([9, 5])).tolist() == [1, 0]
    assert p.ensure(np.array([12])).tolist() == [2] and p.slot_of[7] == -1  # 7 was the least recently used
    with pytest.raises(ValueError, match="5 experts in one call, 4 slots"):
        p.ensure(np.arange(5))
    for part in pool.PARTS:
        for f in pool.FIELDS:
            e = index[f"model.layers.1.mlp.switch_mlp.{part}.{f}"]
            row = p.rows[part, f][2]
            want = np.fromfile(e["file"], dtype=np.uint8, count=row.nbytes, offset=e["offset"] + 12 * row.nbytes)
            assert np.array_equal(row.view(np.uint8).reshape(-1), want), (part, f)
    for f in files.values():
        f.close()


def test_a_pass_reads_only_the_experts_the_slots_lack(checkpoint, monkeypatch):
    p, read, offsets = pooled(checkpoint)._pools[1], pool._read, []
    p.ensure(np.array([5, 9, 7, 1]))
    monkeypatch.setattr(pool, "on", lambda name: True)
    monkeypatch.setattr(pool, "_read", lambda job: (offsets.append(job[1]), read(job)))
    full = p.whole()
    for key, (_, offset, stride) in p.source.items():
        name = f"model.layers.1.mlp.switch_mlp.{key[0]}.{key[1]}"
        file = safetensors_index(checkpoint)[name]["file"]
        want = np.fromfile(file, dtype=np.uint8, count=p.E * stride, offset=offset)
        assert np.array_equal(full.rows[key].view(np.uint8).reshape(-1), want), key
        assert not {offset + e * stride for e in (5, 9, 7, 1)} & set(offsets), key
    assert len(offsets) == (p.E - 4) * len(p.source)


def test_a_pass_leaves_the_last_tokens_experts_in_the_slots(checkpoint, monkeypatch):
    model, warm, routed = pooled(checkpoint), pool.LayerPool.warm, {}

    def recording(self, full):
        routed[self.li] = np.concatenate([np.array(idx)[0] for idx in full.picks])
        warm(self, full)

    monkeypatch.setattr(pool, "on", lambda name: True)
    monkeypatch.setattr(pool.LayerPool, "warm", recording)
    prefill(model, mx.array([tokens(2 * CHUNK + 2, seed=8)]), model.make_cache(512), CHUNK)
    for p in model._pools:
        assert routed[p.li].shape == (CHUNK + 2, 4)  # the last chunk is two tokens, so the one before counts too
        latest = list(dict.fromkeys(routed[p.li][::-1].reshape(-1).tolist()))[:SLOTS]
        assert [int(p.expert_in[s]) for s in p.lru] == latest[::-1]
        full = p.whole()
        for key in p.source:
            assert all(np.array_equal(p.rows[key][p.slot_of[e]], full.rows[key][e]) for e in latest), key


def test_mlx_reads_the_slots_in_place(checkpoint):
    """A slot filled after MLX has evaluated its view must show in the view: a copy would serve stale experts."""
    model = pooled(checkpoint)
    p = model._pools[0]
    assert p.stacked
    down, both = p.arrays["down_proj", "weight"], p.arrays["both", "weight"]
    mx.eval(down, both)
    slot = int(p.ensure(np.array([11]))[0])
    assert np.array_equal(np.array(down[slot]), p.rows["down_proj", "weight"][slot])
    assert np.array_equal(np.array(both[SLOTS + slot]), p.rows["up_proj", "weight"][slot])
    assert np.any(p.rows["down_proj", "weight"][slot])


def test_one_token_calls_match_the_resident_model_bit_for_bit(checkpoint, monkeypatch):
    full, ours = resident(checkpoint), pooled(checkpoint)
    routed, ensure = [set() for _ in ours._pools], pool.LayerPool.ensure

    def recording(self, ids):
        routed[self.li].update(ids.reshape(-1).tolist())
        return ensure(self, ids)

    monkeypatch.setattr(pool.LayerPool, "ensure", recording)
    ids = tokens(40)
    caches = full.make_cache(512), ours.make_cache(512)
    for t in ids:
        a, b = (m.forward(mx.array([[t]]), c) for m, c in zip((full, ours), caches))
        mx.eval(a, b)
        assert mx.array_equal(a, b).item()
    assert mx.isfinite(a).all().item() and mx.abs(a).max().item() > 0
    (want, want_logits), (got, got_logits) = (decode(m, c, x, 48) for m, c, x in zip((full, ours), caches, (a, b)))
    assert got == want and len(set(want)) > 4
    assert all(np.array_equal(x, y) for x, y in zip(got_logits, want_logits))
    assert all(len(r) > SLOTS for r in routed), "a layer routed no more experts than it has slots: nothing was evicted"


def test_the_shared_expert_started_before_the_picks_are_read_changes_no_logits(checkpoint, monkeypatch, capsys):
    def run():
        model = pooled(checkpoint)
        cache, seen = model.make_cache(512), []
        for t in tokens(24):
            seen.append(model.forward(mx.array([[t]]), cache))
            mx.eval(seen[-1])  # the next token refills slots the last layer still reads
        return seen

    sent, send = [], pool.PooledExperts.send
    monkeypatch.setattr(pool.PooledExperts, "send", lambda self, *arrays: (sent.append(1), send(self, *arrays)))
    want = run()
    assert not sent
    for module in ("model", "pool"):
        monkeypatch.setattr(f"breakaway.models.qwen4.{module}.on", lambda name: name == "early-experts" or on(name))
    monkeypatch.setattr(pool.PickLog, "EVERY", 16)
    assert all(mx.array_equal(a, b).item() for a, b in zip(run(), want))
    assert len(sent) == 24 * TINY["num_hidden_layers"]
    assert capsys.readouterr().err.count("early-experts: 16 tokens") == 1


@pytest.mark.parametrize("start", [0, 64, 70], ids=["empty_cache", "from_a_chunk_end", "from_inside_a_chunk"])
def test_a_prompt_matches_the_resident_model_bit_for_bit(checkpoint, monkeypatch, start):
    """A layer at a time, from wherever the cache stands, in more than one pass: the logits and the
    tokens after it are the resident model's, which runs the same chunks one after another."""
    monkeypatch.setattr(pool, "PASS_ROWS", 2 * CHUNK)
    full, ours = resident(checkpoint), pooled(checkpoint)
    ids = mx.array([tokens(300, seed=1)])
    assert 300 - start > pool.PASS_ROWS and ours.config.indexer_budget < 300
    out = []
    for model in (full, ours):
        cache = model.make_cache(512)
        if start:
            prefill(model, ids[:, :start], cache, CHUNK)
        ends = [*range(CHUNK - start % CHUNK, 300 - start, CHUNK), 300 - start]
        if model is full:  # the chunks a served prompt runs in: each ends at a multiple of the chunk
            for a, b in zip([0, *ends], ends):
                logits = prefill(model, ids[:, start + a : start + b], cache, CHUNK)
        else:
            logits = prefill(model, ids[:, start:], cache, CHUNK)
        assert cache.position == 300
        out.append((np.array(logits.astype(mx.float32)), *decode(model, cache, logits, 24)))
    (want_last, want, want_logits), (got_last, got, got_logits) = out
    assert got_last.shape == (1, 1, VOCAB) and np.isfinite(want_last).all()
    assert np.array_equal(got_last, want_last)
    assert got == want and all(np.array_equal(x, y) for x, y in zip(got_logits, want_logits))


def test_a_short_stretch_goes_a_token_at_a_time(checkpoint, monkeypatch):
    monkeypatch.setattr(pool, "_pass", lambda *a: pytest.fail("read every expert for a few tokens"))
    full, ours = resident(checkpoint), pooled(checkpoint)
    ids = tokens(pool.PASS_FROM - 1, seed=2)
    cache = full.make_cache(512)
    for t in ids:
        want = full.forward(mx.array([[t]]), cache)
        mx.eval(want)
    got = prefill(ours, mx.array([ids]), ours.make_cache(512), CHUNK)
    assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_served_requests_match_the_resident_models(checkpoint, monkeypatch, sampled):
    """Through the server's engine: a first request, then one that continues it from a snapshot, then a short
    feed into the live cache, as the thinking budget's cut does. Every stretch runs as a pass here, so each
    is the call the resident model makes; a token at a time, a short stretch rounds differently."""
    from breakaway.prefix_cache import PrefixCache
    from breakaway.speculative import Sampling

    monkeypatch.setattr(pool, "PASS_FROM", 1)
    sampling = Sampling() if sampled else None
    first = tokens(200, seed=3)
    out = []
    for model in (resident(checkpoint), pooled(checkpoint)):
        engine = PrefixCache(model, None, 512, snapshots=2, chunk=CHUNK, slots=1)
        stream, hit = engine.start(first, 12, sampling, 5, pin=100)
        reply = list(stream)
        stream.close()
        second = first + reply + tokens(90, seed=4)
        stream, hit2 = engine.start(second, 12, sampling, 6, pin=100)
        reply2 = list(stream)
        stream.close()
        stream = engine.resume(len(second) + len(reply2) + 2, [reply2[-1], 7, 8], 8, sampling, 7)
        out.append((hit, reply, hit2, reply2, list(stream), sorted(len(e.ids) for e in engine.entries)))
        stream.close()
        assert hit == 0 and hit2 == 199 and len(out[-1][4]) == 8 and out[-1][5] == [64, 100, 301]
    assert out[1] == out[0]


def test_a_pass_cancelled_between_layers_leaves_a_cache_the_next_request_can_use(checkpoint, monkeypatch):
    from breakaway.prefix_cache import PrefixCache

    monkeypatch.setattr(pool, "PASS_ROWS", CHUNK)
    ids, whole, calls, cancel = tokens(300, seed=9), pool.LayerPool.whole, [], threading.Event()
    replies = []
    for model in (resident(checkpoint), pooled(checkpoint)):
        engine = PrefixCache(model, None, 512, snapshots=2, chunk=CHUNK, slots=1)
        if model.layer_major:

            def cancelling(self):
                calls.append(self.li)
                if len(calls) == 5:  # the second pass, whose first layer has then begun
                    cancel.set()
                return whole(self)

            monkeypatch.setattr(pool.LayerPool, "whole", cancelling)
            assert engine.start(ids, 12, None, 0, cancel=cancel) == (None, 0)
            assert engine.cache.position == CHUNK and [len(e.ids) for e in engine.entries] == [CHUNK]
            monkeypatch.setattr(pool.LayerPool, "whole", whole)
        stream, hit = engine.start(ids, 12, None, 0)
        assert hit == (CHUNK if model.layer_major else 0)
        replies.append(list(stream))
    assert replies[1] == replies[0]


def test_guesses_read_and_check_what_the_resident_model_gives(checkpoint, monkeypatch):
    """What the draft head reads from two stretches of a prompt, then calls of three tokens that keep one or two."""
    from breakaway.speculative import feed

    class Head:
        def __init__(self):
            self.ids, self.rows = [], []

        def forward(self, ids, cache, inputs):
            self.ids += ids[0].tolist()
            self.rows.append(np.array(inputs[0].astype(mx.float32))[0])

        arrays = staticmethod(list)

    monkeypatch.setattr(pool, "PASS_FROM", 1)
    monkeypatch.setattr(pool, "PASS_ROWS", CHUNK)
    ids, out = mx.array([tokens(230, seed=11)]), []
    for model in (
        resident(checkpoint),
        load(checkpoint, options=Options(expert_slots=12, expert_rows=3, compile_decode=False)),
    ):
        cache, head, seen = model.make_cache(512), Head(), []
        _, pending = feed(model, head, ids[:, :150], cache, head, None, CHUNK)
        logits, pending = feed(model, head, ids[:, 150:190], cache, head, pending, CHUNK)
        seen += [logits, pending]
        for i in range(10):
            logits, hidden = model.forward(ids[:, 190 + 4 * i : 193 + 4 * i], cache, keep_steps=True, with_hidden=True)
            mx.eval(logits, hidden)
            model.keep(cache, 1 + i % 2)
            seen += [logits, hidden]
        assert head.ids == ids[0, 1:190].tolist()
        out.append([np.concatenate(head.rows), *(np.array(a.astype(mx.float32)) for a in seen)])
    assert all(np.array_equal(a, b) for a, b in zip(*out, strict=True))


def test_a_pool_shrunk_between_requests_keeps_the_latest_experts_and_the_reply(checkpoint, monkeypatch):
    full, ours = resident(checkpoint), pooled(checkpoint, 8)
    ids, caches = mx.array([tokens(100, seed=12)]), (full.make_cache(512), ours.make_cache(512))
    logits = [prefill(m, ids, c, CHUNK) for m, c in zip((full, ours), caches)]
    want, got = (decode(m, c, x, 12)[1][-1] for m, c, x in zip((full, ours), caches, logits))
    old = weakref.ref(ours._pools[1].rows["down_proj", "weight"])
    latest = [int(ours._pools[1].expert_in[s]) for s in ours._pools[1].lru][-6:]
    monkeypatch.setattr(pool, "memory_is_short", lambda: False)
    assert pool.shrink(ours) == 8
    monkeypatch.setattr(pool, "memory_is_short", lambda: True)
    assert pool.shrink(ours) == 6
    p = ours._pools[1]
    assert [int(p.expert_in[s]) for s in p.lru] == latest
    mx.synchronize()
    assert old() is None, "something still holds the old slots, so macOS doesn't get them back"
    want, got = (decode(m, c, mx.array(x), 24) for m, c, x in zip((full, ours), caches, (want, got)))
    assert got[0] == want[0] and all(np.array_equal(a, b) for a, b in zip(got[1], want[1]))
    assert [pool.shrink(ours), pool.shrink(ours)] == [4, 4]  # what one token's experts need, and half of 8


def test_a_corrupted_expert_row_is_caught(checkpoint, tmp_path):
    """The comparison above must fail when one expert the run uses differs in the file."""
    full, ours = resident(checkpoint), pooled(checkpoint)
    ids, cache = mx.array([tokens(200, seed=5)]), ours.make_cache(512)
    logits = prefill(ours, ids, cache, CHUNK)
    decode(ours, cache, logits, 8)
    used = int(ours._pools[1].expert_in[0])
    shutil.copytree(checkpoint, tmp_path / "bad")
    entry = safetensors_index(tmp_path / "bad")["model.layers.1.mlp.switch_mlp.down_proj.weight"]
    row = int(np.prod(entry["shape"][1:])) * 4
    with open(entry["file"], "r+b") as f:
        f.seek(entry["offset"] + used * row)
        good = f.read(row)
        f.seek(entry["offset"] + used * row)
        f.write(bytes(b ^ 0xFF for b in good))
    bad = pooled(tmp_path / "bad")
    want = prefill(full, ids, full.make_cache(512), CHUNK)
    assert mx.array_equal(prefill(ours, ids, ours.make_cache(512), CHUNK), want).item()
    assert not mx.array_equal(prefill(bad, ids, bad.make_cache(512), CHUNK), want).item()


def test_a_truncated_file_stops_the_read(checkpoint, tmp_path):
    shutil.copytree(checkpoint, tmp_path / "short")
    ours = pooled(tmp_path / "short")
    file = next((tmp_path / "short").glob("*.safetensors"))
    entry = safetensors_index(tmp_path / "short")["model.layers.2.mlp.switch_mlp.up_proj.weight"]
    with open(file, "r+b") as f:
        f.truncate(entry["offset"] + 8)
    p = ours._pools[2]
    with pytest.raises(OSError, match="short read"):
        p.ensure(np.array([3, 4]))
    assert p.slot_of[3] == -1 and len(p.free) == SLOTS


def test_a_failed_read_waits_for_the_others(checkpoint, monkeypatch):
    p, read, ended = pooled(checkpoint)._pools[0], pool._read, []
    fails = p.source["gate_proj", "weight"][1] + 3 * p.source["gate_proj", "weight"][2]

    def slow(job):
        if job[1] == fails:
            raise OSError("no such expert")
        time.sleep(0.02)
        read(job)
        ended.append(job)

    monkeypatch.setattr(pool, "_read", slow)
    with pytest.raises(OSError, match="no such expert"):
        p.ensure(np.array([3, 4]))
    assert len(ended) == 2 * len(p.source) - 1 and len(p.free) == SLOTS


def test_the_pool_refuses_what_it_cannot_serve(checkpoint):
    with pytest.raises(ValueError, match="compile_decode off"):
        load(checkpoint, options=Options(expert_slots=SLOTS))
    for slots in (3, 16):
        with pytest.raises(ValueError, match="expert_slots: 4 to 15"):
            pooled(checkpoint, slots)
    with pytest.raises(ValueError, match="read from the file"):
        load(checkpoint, options=Options(expert_slots=SLOTS, compile_decode=False), lazy=True)
    ours = pooled(checkpoint)
    with pytest.raises(RuntimeError, match="one token per call"):
        mx.eval(ours.forward(mx.array([tokens(4)]), ours.make_cache(512)))


def test_the_server_leaves_the_draft_head_out(checkpoint, monkeypatch):
    """The head checks its guesses in calls of several tokens, which pooled experts refuse."""
    from types import SimpleNamespace

    from breakaway import prefix_cache

    monkeypatch.setattr(mx, "set_wired_limit", lambda n: 0)
    args = SimpleNamespace(
        model_dir=str(checkpoint),
        mtp=str(checkpoint / "model-mtp.safetensors"),
        expert_slots=SLOTS,
        tables="auto",
        cache_limit_gb=0.5,
        max_len=512,
        slots=1,
        slot_lens=None,
        held_cap=0,
        snapshots=2,
        depth=2,
        draft_lm_head_bits=0,
        kv_bits=0,
        copy_drafts=False,
        route_after=0,
        log_divergence=False,
    )
    engine = prefix_cache.load_engine(args)
    assert engine.head is None and engine.model.layer_major and engine.model.gathers_on_host
    stream, _ = engine.start(tokens(100, seed=6), 6, None, 0)
    assert len(list(stream)) == 6
