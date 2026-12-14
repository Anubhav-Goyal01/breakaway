"""Qwen4 (qwen4_moe) configuration, read from a checkpoint's config.json."""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Qwen4Config:
    # Sizes
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    rms_norm_eps: float
    eos_token_id: int

    # Layer layout: "linear_attention" (Gated DeltaNet) or "full_attention" (QSA)
    layer_types: tuple

    # Full attention (QSA)
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float

    # QSA indexer
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int

    # Gated DeltaNet
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str

    # Mixture of experts
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int

    # Hyper-connections (gated residual streams)
    hc_count: int
    hc_lowrank: int

    # Per-layer n-gram embedding (PLE)
    ple_layer_ids: tuple  # counted from 1
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ngram_seed: int

    # Weight quantization: the default, and per layer where the file says otherwise
    # (module path, (group_size, bits)), or None for a layer stored unquantized
    group_size: int
    bits: int
    quantization: tuple = ()

    max_position_embeddings: int = 262144

    @classmethod
    def from_file(cls, path: str | Path) -> "Qwen4Config":
        raw = json.loads(Path(path).read_text())
        text = raw.get("text_config", raw)
        rope = text["rope_parameters"]
        eos = text["eos_token_id"]
        quant = raw.get("quantization") or {}
        values = {
            **{f.name: text[f.name] for f in fields(cls) if f.name in text},
            "eos_token_id": eos[0] if isinstance(eos, list) else eos,
            "layer_types": tuple(text["layer_types"]),
            "ple_layer_ids": tuple(text["ple_layer_ids"]),
            "rope_theta": float(rope["rope_theta"]),
            "partial_rotary_factor": float(rope.get("partial_rotary_factor", 1.0)),
            "output_gate_type": text.get("output_gate_type") or text.get("hidden_act", "silu"),
            "ple_conv_kernel_size": text.get("ple_conv_kernel_size", 4),
            # config.json carries no hash seed; 1234 is the reference value.
            "ngram_seed": text.get("seed", 1234),
            "group_size": quant.get("group_size", 64),
            "bits": quant.get("bits", 4),
            "quantization": _per_layer(quant),
        }
        return cls(**values)


def _per_layer(quant: dict) -> tuple:
    """config.json's per-layer quantization ({path: {group_size, bits, mode}} or
    {path: false}, as mlx-lm writes mixed-precision files), sorted by path."""
    out = []
    for path, q in quant.items():
        if isinstance(q, dict):
            if q.get("mode", "affine") != "affine":
                raise ValueError(f"{path}: quantization mode {q.get('mode')} is not supported (affine only)")
            out.append((path, (int(q.get("group_size", quant.get("group_size", 64))), int(q["bits"]))))
        elif q is False:
            out.append((path, None))
    return tuple(sorted(out))
