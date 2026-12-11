"""Qwen4 (qwen4_moe, text) module tree.

Attribute names match the checkpoint's tensor names, so weights load by name
with no renaming. Layer by layer:

    h (4 streams of hidden_size)
      -> [layer 2 only] PLE: add a gated n-gram embedding
      -> attn_hyper_connection: mix the 4 streams into one input x
      -> linear_attn (Gated DeltaNet) or self_attn (QSA), on x
      -> add the result back to each stream with its own weight
      -> mlp_hyper_connection, mlp (mixture of experts), add back
    after the last layer: hyper_connection_mixer merges the 4 streams, lm_head scores the vocab.
"""

import mlx.core as mx
import mlx.nn as nn

from breakaway.nn import Norm, QEmbedding, QExperts, QLinear

from .config import Qwen4Config


class GatedDeltaNet(nn.Module):
    """Linear attention: a fixed-size state per head, updated once per token."""

    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        key_dim = c.linear_num_key_heads * c.linear_key_head_dim
        value_dim = c.linear_num_value_heads * c.linear_value_head_dim
        conv_dim = 2 * key_dim + value_dim
        self.in_proj_qkv = QLinear(c.hidden_size, conv_dim, *q)
        self.in_proj_z = QLinear(c.hidden_size, value_dim, *q)
        self.in_proj_a = QLinear(c.hidden_size, c.linear_num_value_heads, *q)
        self.in_proj_b = QLinear(c.hidden_size, c.linear_num_value_heads, *q)
        self.conv1d = nn.Module()
        self.conv1d.weight = mx.zeros((conv_dim, c.linear_conv_kernel_dim, 1), dtype=mx.bfloat16)
        self.A_log = mx.zeros((c.linear_num_value_heads,), dtype=mx.bfloat16)
        self.dt_bias = mx.zeros((c.linear_num_value_heads,), dtype=mx.bfloat16)
        self.norm = Norm(c.linear_value_head_dim, c.rms_norm_eps)
        self.out_proj = QLinear(value_dim, c.hidden_size, *q)


class Indexer(nn.Module):
    """Scores blocks of past tokens so QSA attends to the best ones only."""

    def __init__(self, c: Qwen4Config):
        super().__init__()
        out = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim
        self.index_qk_proj = QLinear(c.hidden_size, out, c.group_size, c.bits)
        self.q_layernorm = Norm(c.indexer_head_dim, c.rms_norm_eps)
        self.k_layernorm = Norm(c.indexer_head_dim, c.rms_norm_eps)


class Attention(nn.Module):
    """QSA: grouped-query attention over the positions the indexer picks."""

    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        # q_proj also carries the output gate, hence the factor 2.
        self.q_proj = QLinear(c.hidden_size, 2 * c.num_attention_heads * c.head_dim, *q)
        self.k_proj = QLinear(c.hidden_size, c.num_key_value_heads * c.head_dim, *q)
        self.v_proj = QLinear(c.hidden_size, c.num_key_value_heads * c.head_dim, *q)
        self.o_proj = QLinear(c.num_attention_heads * c.head_dim, c.hidden_size, *q)
        self.q_norm = Norm(c.head_dim, c.rms_norm_eps)
        self.k_norm = Norm(c.head_dim, c.rms_norm_eps)
        self.indexer = Indexer(c)


class SharedExpert(nn.Module):
    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        width = c.shared_expert_intermediate_size
        self.gate_proj = QLinear(c.hidden_size, width, *q)
        self.up_proj = QLinear(c.hidden_size, width, *q)
        self.down_proj = QLinear(width, c.hidden_size, *q)


class Experts(nn.Module):
    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        n, d, w = c.num_experts, c.hidden_size, c.moe_intermediate_size
        self.gate_proj = QExperts(n, d, w, *q)
        self.up_proj = QExperts(n, d, w, *q)
        self.down_proj = QExperts(n, w, d, *q)


class MoE(nn.Module):
    """Router picks experts_per_tok of num_experts; a gated shared expert always runs."""

    def __init__(self, c: Qwen4Config):
        super().__init__()
        self.gate = nn.Module()  # the router; kept in bf16, not quantized
        self.gate.weight = mx.zeros((c.num_experts, c.hidden_size), dtype=mx.bfloat16)
        self.switch_mlp = Experts(c)
        self.shared_expert = SharedExpert(c)
        self.shared_expert_gate = QLinear(c.hidden_size, 1, c.group_size, c.bits)


class NGramEmbedding(nn.Module):
    """Hashed bigram and trigram tables: (ngram_size - 1) * heads_per_ngram tables."""

    def __init__(self, c: Qwen4Config, table_rows: list[int]):
        super().__init__()
        n_tables = (c.ngram_size - 1) * c.heads_per_ngram
        dims = c.ple_embed_dim // n_tables
        assert len(table_rows) == n_tables
        self.ngram_embedding = [QEmbedding(rows, dims, c.group_size, c.bits) for rows in table_rows]


class PLE(nn.Module):
    """Per-layer n-gram embedding, gated against the current hidden streams."""

    def __init__(self, c: Qwen4Config, table_rows: list[int]):
        super().__init__()
        hc_dim = c.hc_count * c.hidden_size
        q = (c.group_size, c.bits)
        self.ple_embedding = NGramEmbedding(c, table_rows)
        self.key_proj = QLinear(c.ple_embed_dim, hc_dim, *q)
        self.value_proj = QLinear(c.ple_embed_dim, c.hidden_size, *q)
        self.norm_key = Norm(hc_dim, c.rms_norm_eps)
        self.norm_query = Norm(hc_dim, c.rms_norm_eps)
        self.norm_conv = Norm(hc_dim, c.rms_norm_eps)
        self.conv1d = nn.Module()
        self.conv1d.weight = mx.zeros((hc_dim, c.ple_conv_kernel_size, 1), dtype=mx.bfloat16)


class GatedResidual(nn.Module):
    """Reads the 4 streams into one input; with `inject`, also gives per-stream write weights."""

    def __init__(self, c: Qwen4Config, inject: bool = True):
        super().__init__()
        hc_dim = c.hc_count * c.hidden_size
        down = c.hc_lowrank + (c.hc_count if inject else 0)
        self.hc_norm = Norm(hc_dim, c.rms_norm_eps)
        self.input_mix_weight_down = QLinear(hc_dim, down, c.group_size, c.bits)
        self.input_mix_weight_up = QLinear(c.hc_lowrank, hc_dim, c.group_size, c.bits)


class DecoderLayer(nn.Module):
    def __init__(self, c: Qwen4Config, index: int, table_rows: list[int] | None):
        super().__init__()
        self.kind = c.layer_types[index]
        if self.kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = Attention(c)
        self.mlp = MoE(c)
        if table_rows is not None:
            self.ple = PLE(c, table_rows)
        self.attn_hyper_connection = GatedResidual(c)
        self.mlp_hyper_connection = GatedResidual(c)


class Body(nn.Module):
    def __init__(self, c: Qwen4Config, ple_table_rows: dict[int, list[int]]):
        super().__init__()
        self.embed_tokens = QEmbedding(c.vocab_size, c.hidden_size, c.group_size, c.bits)
        self.layers = [
            DecoderLayer(c, i, ple_table_rows.get(i)) for i in range(c.num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(c, inject=False)


class Qwen4(nn.Module):
    def __init__(self, c: Qwen4Config, ple_table_rows: dict[int, list[int]]):
        super().__init__()
        self.config = c
        self.model = Body(c, ple_table_rows)
        self.lm_head = QLinear(c.hidden_size, c.vocab_size, c.group_size, c.bits)
