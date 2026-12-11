"""The n-gram hash constants must match what the original checkpoint stores.

Values below are the tensors model.language_model.layers.1.ple.ple_embedding.
{layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets} in
Qwen/Qwen4-35B-A3B (model-00033-of-00033.safetensors), read directly from that file.
"""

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
