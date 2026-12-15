"""Qwen4's multi-token prediction (MTP) head: one extra decoder layer that guesses
the token after next from the main model's state, for speculative decoding.

Forward, as in Qwen's own implementations (SGLang models/qwen4_exp_mtp.py, vLLM
Qwen4ExpMTP; transformers and mlx-lm drop the mtp.* tensors):

    e = fc_embedding(pre_fc_norm_embedding(embed(t_{p+1})))
    x = fc_hidden(pre_fc_norm_hidden(h_p) per stream) + e        (4 streams)
    x = one full-attention decoder layer (its own KV cache, no PLE)
    logits = lm_head(hyper_connection_mixer(x))

h_p is the main model's 4-stream state at position p before its final mixer
(Runtime.forward(..., with_hidden=True)); pre_fc_norm_hidden is one RMS norm over
all 4 streams. Row p of the head's cache pairs h_p with t_{p+1}, and its logits
guess t_{p+2}. Embedding and lm_head are the main model's.

The head is a Runtime of its own: its cache grows per band and its one- and
two-row calls are compiled like the main model's.

Weights: the mtp.* tensors of Qwen's bf16 checkpoint (Qwen/Qwen4-35B-A3B), quantized
here at load (group 64, 4 or 8 bits), or the already quantized mtp.* tensors a
mixed-precision MLX file ships beside its model (model-mtp.safetensors).
"""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from breakaway.nn import Norm, QLinear, set_quantization
from breakaway.runtime import Runtime, last_logits_only, returning_hidden

from .cache import AttentionState, LayerState
from .model import DecoderLayer, GatedResidual, Qwen4

# Norms stored as w for a (1 + w) scale in Qwen's checkpoint (the MLX conversion of
# the main model holds 1 + w; this package expects that).
_OFFSET_NORMS = ("q_norm", "k_norm", "q_layernorm", "k_layernorm", "hc_norm", "pre_fc_norm_")


class Qwen4MTP(Runtime, nn.Module):
    def __init__(self, main: Qwen4, bits: int = 4):
        super().__init__()
        c = main.config
        self.config, self.options = c, main.options
        d, hc = c.hidden_size, c.hc_count
        q = (c.group_size, bits)
        self.pre_fc_norm_embedding = Norm(d, c.rms_norm_eps)
        self.pre_fc_norm_hidden = Norm(hc * d, c.rms_norm_eps)
        self.fc_embedding = QLinear(d, d, *q)
        self.fc_hidden = QLinear(d, d, *q)
        layer_config = _with_bits(c, bits)
        self.layers = [DecoderLayer(layer_config, c.layer_types.index("full_attention"), None, main.options)]
        self.hyper_connection_mixer = GatedResidual(c, inject=False)
        self.hc, self.d, self.bits = hc, d, bits
        object.__setattr__(self, "_main", main)  # shared embedding and lm_head, not our parameters

    max_context = property(lambda self: self._main.max_context)
    default_context = property(lambda self: self._main.default_context)
    vocab_size = property(lambda self: self._main.vocab_size)
    decode_variant = Qwen4.decode_variant
    compiles = Qwen4.compiles

    def new_states(self, capacity: int) -> list[LayerState]:
        st = AttentionState()
        self.layers[0].self_attn.allocate(st, capacity, 1, mx.bfloat16)
        return [LayerState(st)]

    def __call__(self, ids: mx.array, states: list[LayerState], pos, n_blocks: int | None = None, inputs=()):
        """ids (B, R): t_{p+1} for rows p..; inputs[0] (B, R, hc * d): h_p."""
        (hidden,) = inputs
        main = self._main
        e = self.fc_embedding(self.pre_fc_norm_embedding(main.model.embed_tokens(ids)))
        n = self.pre_fc_norm_hidden(hidden)
        x = self.fc_hidden(n.reshape(*n.shape[:-1], self.hc, self.d)) + e[..., None, :]
        x = self.layers[0](x.reshape(*n.shape), ids, states[0], pos, n_blocks or 0)
        hidden = x  # the head's own state before its mixer: what a chained guess reads as h_p
        if last_logits_only():  # rows fed only to fill the head's cache: their scores are never read
            x = x[:, -1:]
        logits = self.__dict__.get("_draft_lm_head", main.lm_head)(self.hyper_connection_mixer(x))
        return (logits, hidden) if returning_hidden() else logits


def _with_bits(c, bits):
    from dataclasses import replace

    return replace(c, bits=bits)


def _module(root, path: str):
    m = root
    for part in path.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def read_mtp_tensors(path: str | Path) -> dict[str, mx.array]:
    """The mtp.* tensors (prefix removed) from a safetensors file or a directory of them."""
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    out = {}
    for f in files:
        out.update({k[len("mtp."):]: v for k, v in mx.load(str(f)).items() if k.startswith("mtp.")})
    if not out:
        raise ValueError(f"no mtp.* tensors in {path}")
    return out


def load_mtp(main: Qwen4, path: str | Path, bits: int = 4, draft_lm_head_bits: int | None = 4) -> Qwen4MTP:
    """The MTP head for `main`, from mtp.* tensors at `path`: Qwen's bf16 ones,
    quantized here to `bits` (4 or 8, group 64), or ones stored quantized (a
    mixed-precision file's model-mtp.safetensors), kept as they are with the bits
    the main config.json gives its "mtp." layers. Strict: every head parameter
    must be found.

    draft_lm_head_bits: when the main lm_head is stored with more bits than this,
    the head scores its guesses with a copy requantized to these bits (group 64),
    kept outside its parameters; the main model keeps its own for every token it
    emits, so speculation still emits exactly what the main model would. Only how
    often a guess is accepted moves. Measured on the unsloth file (8-bit lm_head):
    a round 0.9 ms shorter after an accepted guess and 1.6 ms after a rejected one
    at 32K; expected acceptance, teacher-forced over 1,023 positions, sampled 0.837
    -> 0.834 at 32K and 0.848 -> 0.842 at 3K, greedy 0.854 -> 0.846 and 0.838 ->
    0.833 (runs/2026-12-15 expected-accept.log). None: always the main lm_head."""
    head = Qwen4MTP(main, bits)
    quant = {p: q for p, q in main.config.quantization if p.startswith("mtp.")}
    # block_inject is merged into input_mix_weight_down below: it must share its bits.
    for p in [p for p in quant if p.endswith(".block_inject_weight")]:
        down = p[: -len("block_inject_weight")] + "input_mix_weight_down"
        if quant.get(down, quant[p]) != quant[p]:
            raise ValueError(f"{p} and {down} differ in quantization; they are merged into one layer")
        del quant[p]
    set_quantization(head, quant, prefix="mtp.")
    w = {}
    for k, v in read_mtp_tensors(path).items():
        # Experts come stacked: gate_up_proj holds gate, then up.
        if k.endswith("mlp.experts.gate_up_proj"):
            base, mid = k[: -len("experts.gate_up_proj")], v.shape[-2] // 2
            w[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            w[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if k.endswith("mlp.experts.down_proj"):
            w[k[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"] = v
            continue
        if any(n in k for n in _OFFSET_NORMS):
            v = (1.0 + v.astype(mx.float32)).astype(mx.bfloat16)
        w[k] = v
    # The block-inject projection is merged into the mix-down, after its rows (as
    # the main model's conversion does).
    # Stored quantized: scales and biases go along, rows for rows (same bits, same groups).
    for k in [k for k in w if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        for name in ("weight", "scales", "biases"):
            if p + "block_inject_weight." + name in w:
                down = p + "input_mix_weight_down." + name
                w[down] = mx.concatenate([w[down], w.pop(p + "block_inject_weight." + name)])
    params = dict(tree_flatten(head.parameters()))
    out = {}
    for k, v in w.items():
        base = k[: -len(".weight")]
        if k.endswith(".weight") and base + ".scales" in params and base + ".scales" not in w:
            m = _module(head, base)
            out[k], out[base + ".scales"], out[base + ".biases"] = mx.quantize(v, group_size=m.group_size, bits=m.bits)
        elif k in params:
            out[k] = v.astype(params[k].dtype)
        else:
            out[k] = v
    if missing := params.keys() - out.keys():
        raise ValueError(f"MTP weights missing {len(missing)} tensors: {sorted(missing)[:5]}")
    if extra := out.keys() - params.keys():
        raise ValueError(f"MTP weights have {len(extra)} unknown tensors: {sorted(extra)[:5]}")
    head.load_weights(list(out.items()), strict=True)
    mx.eval(head.parameters())
    lm = main.lm_head
    if draft_lm_head_bits is not None and lm.bits > draft_lm_head_bits:
        w = mx.dequantize(lm.weight, lm.scales, lm.biases, group_size=lm.group_size, bits=lm.bits)
        draft = QLinear(w.shape[1], w.shape[0], 64, draft_lm_head_bits)
        draft.weight, draft.scales, draft.biases = mx.quantize(w, group_size=64, bits=draft_lm_head_bits)
        mx.eval(draft.weight, draft.scales, draft.biases)
        del w
        mx.clear_cache()
        object.__setattr__(head, "_draft_lm_head", draft)  # not a parameter: the strict load above is unchanged
    return head
