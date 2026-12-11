"""The n-gram hash constants must match what the original checkpoint stores.

Constants below are the tensors model.language_model.layers.1.ple.ple_embedding.
{layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets} in
Qwen/Qwen4-35B-A3B (model-00033-of-00033.safetensors), read directly from that file.
"""

import pytest

from breakaway.models.qwen4 import ngram

VOCAB_SIZE = 248320
NGRAM_SIZE = 3
SEED = 1234
VOCAB_BASE = 10_000_000
N_TABLES = 16

LAYER_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
VOCAB_SIZES = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
]
OFFSETS = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
]


def test_multipliers_match_checkpoint():
    assert ngram.multipliers(VOCAB_SIZE, NGRAM_SIZE, ngram.layer_seed(SEED, 0)) == LAYER_MULTIPLIERS


def test_table_rows_match_checkpoint():
    assert ngram.table_rows(VOCAB_BASE, N_TABLES, 0) == VOCAB_SIZES


def test_table_offsets_match_checkpoint():
    assert ngram.table_offsets(VOCAB_SIZES) == OFFSETS


def test_rows_are_prime():
    assert all(ngram.is_prime(r) for r in VOCAB_SIZES)


def _hf_cases():
    import json
    from pathlib import Path

    return json.loads((Path(__file__).parent / "data" / "ngram_rows_original.json").read_text())["cases"]


def _ngram_module():
    from breakaway.models.qwen4 import build
    from breakaway.models.qwen4.config import Qwen4Config

    c = Qwen4Config(**{**_TINY_DEFAULTS})
    return build(c).model.layers[1].ple.ple_embedding


# Only the fields the n-gram hash reads matter; the rest keep the module small.
_TINY_DEFAULTS = dict(
    hidden_size=64, num_hidden_layers=2, vocab_size=VOCAB_SIZE, rms_norm_eps=1e-6, eos_token_id=248044,
    layer_types=("linear_attention", "full_attention"), num_attention_heads=2, num_key_value_heads=1,
    head_dim=64, rope_theta=1e7, partial_rotary_factor=0.25, indexer_n_heads=1, indexer_kv_heads=1,
    indexer_head_dim=64, indexer_budget=64, indexer_compress_ratio=4, linear_num_key_heads=1,
    linear_num_value_heads=1, linear_key_head_dim=64, linear_value_head_dim=64, linear_conv_kernel_dim=4,
    output_gate_type="sigmoid", num_experts=2, num_experts_per_tok=1, moe_intermediate_size=64,
    shared_expert_intermediate_size=64, hc_count=4, hc_lowrank=64, ple_layer_ids=(2,), ple_embed_dim=1024,
    ple_conv_kernel_size=4, ngram_size=NGRAM_SIZE, heads_per_ngram=8, ngram_vocab_size_base=VOCAB_BASE,
    ngram_seed=SEED, group_size=64, bits=4,
)


@pytest.mark.parametrize("case", sorted(_hf_cases()))
def test_rows_match_original_code_one_call(case):
    import mlx.core as mx

    from breakaway.models.qwen4.cache import PLEState

    c = _hf_cases()[case]
    rows = _ngram_module().rows(mx.array([c["ids"]]), PLEState())
    assert rows[0].tolist() == c["rows"]


@pytest.mark.parametrize("case", sorted(_hf_cases()))
def test_rows_match_original_code_token_by_token(case):
    """Prompt first, then one token per call: the carried history must give the same rows."""
    import mlx.core as mx

    from breakaway.models.qwen4.cache import PLEState

    c = _hf_cases()[case]
    ids, st = c["ids"], PLEState()
    split = max(1, len(ids) // 2)
    got = _ngram_module().rows(mx.array([ids[:split]]), st)[0].tolist()
    for t in ids[split:]:
        got += _ngram_module().rows(mx.array([[t]]), st)[0].tolist()
    assert got == c["rows"]
